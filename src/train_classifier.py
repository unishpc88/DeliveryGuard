"""Delay-risk classification for DeliveryGuard."""

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import PROJECT_ROOT
from src.preprocessing import RANDOM_STATE, build_preprocessor

DELAY_QUANTILE = 0.75  # "delayed" = slower than 75% of training deliveries
DECISION_CUTOFF = 0.4  # chosen on validation (best F1); 0.5 scored within 0.004 F1
RISK_LOW_CUT = 0.20   # Low risk: estimated delay probability below 20%
RISK_HIGH_CUT = 0.70  # High risk: 70% or above; Medium in between
MODELS_DIR = PROJECT_ROOT / "models"
DELAY_MODEL_PATH = MODELS_DIR / "delay_risk_lightgbm.joblib"


def get_delay_threshold(y_train, quantile=DELAY_QUANTILE):
    """Delay threshold in minutes, computed from training rows only."""
    return float(y_train.quantile(quantile))


def make_delay_labels(y, threshold):
    """1 = delayed (strictly slower than the threshold), 0 = not delayed."""
    return (y > threshold).astype(int)


def build_lightgbm_classifier():
    """An unfitted pipeline: preprocessing + LightGBM classifier (untuned starting settings)."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("model", LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=31,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
        )),
    ])


def get_classifiers():
    """Two classifiers on the same preprocessing as the regression model.

    Logistic Regression is the simple reference. It gets a scaler because it
    converges poorly on unscaled columns; tree models do not need one.
    """
    logistic = Pipeline([
        ("prep", build_preprocessor()),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])
    return {"Logistic Regression": logistic, "LightGBM Classifier": build_lightgbm_classifier()}


def label_metrics(y_true, pred):
    """Precision, recall, F1 and confusion-matrix counts for 0/1 predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "precision": round(precision_score(y_true, pred, zero_division=0), 3),
        "recall": round(recall_score(y_true, pred, zero_division=0), 3),
        "F1": round(f1_score(y_true, pred, zero_division=0), 3),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def score_at_threshold(y_true, proba, threshold=0.5):
    """Label an order 'delayed' when its probability is at least `threshold`."""
    return label_metrics(y_true, (proba >= threshold).astype(int))


def best_f1_threshold(y_true, proba):
    """The probability cut-off that gives the best F1 score (use validation rows only)."""
    candidates = np.arange(0.05, 0.96, 0.01)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in candidates]
    best = int(np.argmax(scores))
    return round(float(candidates[best]), 2), round(float(scores[best]), 3)


def choose_risk_cuts(y_true, proba, max_low_rate=0.05, min_high_rate=0.90, min_orders=50):
    """Pick the Low/High probability cut-offs from validation rows.

    Low:  the largest cut-off where the delayed rate below it is <= max_low_rate.
    High: the smallest cut-off where the delayed rate at or above it is >= min_high_rate.
    Each tier must hold at least `min_orders` orders, so a tiny tier cannot win by luck.
    Raises an error instead of guessing when no cut-off satisfies the rules.
    """
    y, p = np.asarray(y_true), np.asarray(proba)
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)

    low_ok = [c for c in grid if (p < c).sum() >= min_orders and y[p < c].mean() <= max_low_rate]
    high_ok = [c for c in grid if (p >= c).sum() >= min_orders and y[p >= c].mean() >= min_high_rate]
    if not low_ok or not high_ok:
        raise ValueError("No cut-offs satisfy the rules. Relax max_low_rate or min_high_rate.")

    low_cut, high_cut = max(low_ok), min(high_ok)
    if low_cut >= high_cut:
        raise ValueError(f"Low cut {low_cut} is not below high cut {high_cut}.")
    return float(low_cut), float(high_cut)


def assign_risk_tier(proba, low_cut, high_cut):
    """Turn delay probabilities into 'Low' / 'Medium' / 'High' labels."""
    proba = np.asarray(proba)
    return np.select([proba < low_cut, proba >= high_cut], ["Low", "High"], default="Medium")


def tier_table(y_true, tiers):
    """Actual delay rate, size and share of all delays for each risk tier."""
    d = pd.DataFrame({"tier": tiers, "delayed": np.asarray(y_true)})
    out = d.groupby("tier")["delayed"].agg(orders="size", delayed_orders="sum", delayed_rate="mean")
    out["share_of_all_orders"] = out["orders"] / len(d)
    out["share_of_all_delays"] = out["delayed_orders"] / d["delayed"].sum()
    return out.reindex(["Low", "Medium", "High"]).round(3)


def calibration_table(y_true, proba, n_bins=10):
    """Does a predicted 70% delay probability mean about 70% of such orders were delayed?"""
    d = pd.DataFrame({"p": np.asarray(proba), "y": np.asarray(y_true)})
    d["bin"] = pd.cut(d["p"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    return d.groupby("bin", observed=True).agg(
        orders=("y", "size"), mean_predicted=("p", "mean"), actual_rate=("y", "mean")
    ).round(3)


def save_classifier(pipeline, delay_threshold, low_cut, high_cut, path=DELAY_MODEL_PATH):
    """Save the fitted pipeline together with the numbers the dashboard needs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "delay_threshold_min": float(delay_threshold),
        "low_cut": float(low_cut),
        "high_cut": float(high_cut),
    }, path)
    return path


def load_classifier(path=DELAY_MODEL_PATH):
    """Load the saved classifier bundle (a dictionary)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run notebooks/06_delay_risk.ipynb first.")
    return joblib.load(path)