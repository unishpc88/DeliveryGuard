"""Model definitions, fit-and-score helper and the final model for DeliveryGuard."""

import time

import joblib
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.data_loader import PROJECT_ROOT
from src.preprocessing import RANDOM_STATE, build_preprocessor, evaluate
from src.tuning import LIGHTGBM_FIXED

MODELS_DIR = PROJECT_ROOT / "models"
FINAL_MODEL_PATH = MODELS_DIR / "delivery_time_lightgbm.joblib"

# Chosen on the validation set (notebook 05, tuning rounds 1 and 2) by a rule
# that was written down before any test-set score was computed.
FINAL_LIGHTGBM_PARAMS = dict(
    n_estimators=200, learning_rate=0.03, num_leaves=127, min_child_samples=20,
)


def get_models():
    """All models we compare. Settings are starting points, not tuned values."""
    return {
        "Baseline (always predict the mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
        ),
    }


def fit_and_score(models, X_train, y_train, X_val, y_val):
    """Fit every model inside a preprocessing pipeline and score train and validation.

    Returns a results table and a dictionary of the fitted pipelines.
    Each pipeline is preprocessing + model, so .predict() accepts raw feature rows.
    """
    rows, fitted = [], {}
    for name, model in models.items():
        start = time.time()
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        seconds = round(time.time() - start, 1)
        fitted[name] = pipe

        for split_name, X, y in [("train", X_train, y_train), ("validation", X_val, y_val)]:
            rows.append({"model": name, "split": split_name,
                         **evaluate(pipe, X, y), "fit_seconds": seconds})
        print(f"Finished {name} in {seconds}s")
    return pd.DataFrame(rows), fitted


def build_final_pipeline():
    """An unfitted pipeline: preprocessing + the tuned LightGBM model."""
    model = LGBMRegressor(**FINAL_LIGHTGBM_PARAMS, **LIGHTGBM_FIXED)
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def save_model(pipeline, path=FINAL_MODEL_PATH):
    """Save a fitted pipeline to models/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_model(path=FINAL_MODEL_PATH):
    """Load a saved pipeline."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run notebooks/05_regression_models.ipynb first.")
    return joblib.load(path)