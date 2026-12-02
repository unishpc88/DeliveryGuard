"""Run the whole DeliveryGuard pipeline, from the raw CSV to the saved models.

Usage, from the project folder with the venv active:
    python -m src.run_pipeline --out-dir pipeline_check    # safe test run
    python -m src.run_pipeline                             # overwrite models/ and reports/

--out-dir only moves the models and result tables. The cleaned and model-ready
data go to data/processed/, and the input summary (used by the dashboard's
warnings) always goes to reports/input_stats.json.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.cleaning import clean_data, save_cleaned_data
from src.data_loader import PROJECT_ROOT, load_raw_data
from src.eda_helpers import load_clean_data
from src.features import build_model_data, save_model_data
from src.input_stats import save_input_stats
from src.preprocessing import build_preprocessor, evaluate, load_model_data, split_data
from src.train_classifier import (
    DECISION_CUTOFF, DELAY_MODEL_PATH, RISK_HIGH_CUT, RISK_LOW_CUT,
    assign_risk_tier, build_lightgbm_classifier, get_delay_threshold,
    label_metrics, make_delay_labels, save_classifier, tier_table,
)
from src.train_regression import FINAL_MODEL_PATH, build_final_pipeline, save_model


def prepare_data():
    """Raw CSV -> cleaned CSV -> model-ready CSV -> input summary, then load the model-ready data."""
    clean = clean_data(load_raw_data())
    print("  cleaned data:", save_cleaned_data(clean), clean.shape)
    model_df = build_model_data(load_clean_data())
    print("  model data:  ", save_model_data(model_df), model_df.shape)
    df = load_model_data()
    print("  input stats: ", save_input_stats(df))
    return df


def train_regression(splits, models_dir, reports_dir):
    """Fit the final delivery-time model on train + validation, score it once on test."""
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    X_tv, y_tv = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])

    final = build_final_pipeline().fit(X_tv, y_tv)
    rows = [{"model": "LightGBM (final, tuned)", **evaluate(final, X_test, y_test)}]
    for name, model in [("Linear Regression", LinearRegression()),
                        ("Baseline (always predict the mean)", DummyRegressor(strategy="mean"))]:
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)]).fit(X_tv, y_tv)
        rows.append({"model": name, **evaluate(pipe, X_test, y_test)})

    results = pd.DataFrame(rows)
    results.to_csv(reports_dir / "final_test_results.csv", index=False)
    print("  saved model:", save_model(final, models_dir / FINAL_MODEL_PATH.name))
    return results


def train_classifier(splits, models_dir, reports_dir):
    """Fit the delay classifier on train + validation, score it once on test."""
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    threshold = get_delay_threshold(y_train)          # from training rows only
    y_tv_delayed = make_delay_labels(pd.concat([y_train, y_val]), threshold)
    y_test_delayed = make_delay_labels(y_test, threshold)

    clf = build_lightgbm_classifier().fit(pd.concat([X_train, X_val]), y_tv_delayed)
    proba = clf.predict_proba(X_test)[:, 1]
    pred = (proba >= DECISION_CUTOFF).astype(int)

    summary = {
        "delay_threshold_min": threshold,
        "decision_cutoff": DECISION_CUTOFF,
        "delayed_share_test": round(float(y_test_delayed.mean()), 3),
        "ROC_AUC": round(roc_auc_score(y_test_delayed, proba), 3),
        "PR_AUC": round(average_precision_score(y_test_delayed, proba), 3),
        **label_metrics(y_test_delayed, pred),
    }
    tiers = tier_table(y_test_delayed, assign_risk_tier(proba, RISK_LOW_CUT, RISK_HIGH_CUT))

    pd.DataFrame([summary]).to_csv(reports_dir / "delay_test_results.csv", index=False)
    tiers.to_csv(reports_dir / "delay_tier_test_results.csv")
    print("  saved model:", save_classifier(clf, threshold, RISK_LOW_CUT, RISK_HIGH_CUT,
                                            models_dir / DELAY_MODEL_PATH.name))
    return summary, tiers


def check_numbers(reg, clf, tiers):
    """Compare this run with the numbers our notebooks produced (README values)."""
    lgbm = reg[reg["model"] == "LightGBM (final, tuned)"].iloc[0]
    lin = reg[reg["model"] == "Linear Regression"].iloc[0]
    checks = [  # (name, value from this run, value from the notebooks, allowed difference)
        ("LightGBM test MAE", lgbm["MAE"], 3.086, 0.006),
        ("LightGBM test RMSE", lgbm["RMSE"], 3.875, 0.006),
        ("LightGBM test R2", lgbm["R2"], 0.836, 0.006),
        ("Linear Regression test MAE", lin["MAE"], 4.707, 0.006),
        ("Delay threshold (min)", clf["delay_threshold_min"], 32.0, 0.001),
        ("Delayed share, test", clf["delayed_share_test"], 0.254, 0.006),
        ("Classifier ROC-AUC", clf["ROC_AUC"], 0.976, 0.006),
        ("Classifier PR-AUC", clf["PR_AUC"], 0.935, 0.006),
        ("Classifier precision", clf["precision"], 0.841, 0.006),
        ("Classifier recall", clf["recall"], 0.868, 0.006),
        ("Classifier F1", clf["F1"], 0.854, 0.006),
        ("Low tier orders", tiers.loc["Low", "orders"], 4631, 5),
        ("Medium tier orders", tiers.loc["Medium", "orders"], 725, 5),
        ("High tier orders", tiers.loc["High", "orders"], 1448, 5),
        ("Low tier delayed rate", tiers.loc["Low", "delayed_rate"], 0.022, 0.006),
        ("Medium tier delayed rate", tiers.loc["Medium", "delayed_rate"], 0.444, 0.011),
        ("High tier delayed rate", tiers.loc["High", "delayed_rate"], 0.900, 0.011),
    ]
    different = 0
    for name, got, expected, tolerance in checks:
        ok = abs(float(got) - expected) <= tolerance
        different += not ok
        print(f"  {'ok       ' if ok else 'DIFFERENT'}  {name}: this run {float(got):g}, notebooks {expected:g}")
    print(f"\n{len(checks) - different} of {len(checks)} numbers match the notebooks.")
    return different


def main():
    parser = argparse.ArgumentParser(description="Run the DeliveryGuard pipeline.")
    parser.add_argument("--out-dir", default=None,
                        help="Folder for models/ and reports/ (default: the project folder).")
    args = parser.parse_args()

    out = Path(args.out_dir) if args.out_dir else PROJECT_ROOT
    out = out if out.is_absolute() else PROJECT_ROOT / out
    models_dir, reports_dir = out / "models", out / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    print(f"Models and tables go to: {out}\n")

    start = time.time()
    print("1/3 Preparing data")
    df = prepare_data()
    splits = split_data(df)

    print("\n2/3 Training the delivery-time model")
    reg = train_regression(splits, models_dir, reports_dir)
    print(reg.to_string(index=False))

    print("\n3/3 Training the delay-risk classifier")
    clf, tiers = train_classifier(splits, models_dir, reports_dir)
    print(tiers)

    print("\nComparison with the notebooks:")
    different = check_numbers(reg, clf, tiers)
    print(f"Finished in {time.time() - start:.0f} seconds.")
    raise SystemExit(1 if different else 0)


if __name__ == "__main__":
    main()