"""Data loading, splitting, preprocessing and evaluation for DeliveryGuard models."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.data_loader import PROJECT_ROOT
from src.features import (
    CATEGORICAL_FEATURES, MODEL_DATA_PATH, NUMERIC_FEATURES, TARGET,
)

RANDOM_STATE = 42  # a fixed seed, so every run gives the same split
RESULTS_PATH = PROJECT_ROOT / "reports" / "model_results.csv"

# Stage 4 findings decide how each numeric column is filled:
MEDIAN_FEATURES = ["Delivery_person_Age", "Delivery_person_Ratings", "distance_km", "order_hour"]
ZERO_FILL_FEATURES = ["multiple_deliveries"]  # missing rows averaged like the "0 deliveries" group

assert set(MEDIAN_FEATURES + ZERO_FILL_FEATURES) == set(NUMERIC_FEATURES)


def load_model_data(path=MODEL_DATA_PATH):
    """Load the model-ready CSV created in Stage 4."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run notebooks/04_feature_engineering.ipynb first.")
    return pd.read_csv(path)


def prepare_categoricals(X):
    """Turn every categorical column into text and mark missing values as 'Unknown'.

    'Unknown' is a fixed label, not learned from the data, so doing this before
    the split cannot leak information. Vehicle_condition is stored as a number
    (0-3), but it is a category, so it is converted to text too.
    """
    X = X.copy()
    for col in CATEGORICAL_FEATURES:
        values = X[col].astype(object)
        X[col] = values.where(X[col].notna(), "Unknown").astype(str)
    return X


def split_data(df):
    """Split into train (70%), validation (15%) and test (15%)."""
    X = prepare_categoricals(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    y = df[TARGET]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor():
    """Fill missing values and one-hot encode categories.

    This object learns its medians and category lists only when .fit() is called,
    and we only ever fit it on training rows (inside the pipeline).
    add_indicator=True adds a 0/1 column telling the model which values were missing.
    """
    preprocessor = ColumnTransformer([
        ("median_num", SimpleImputer(strategy="median", add_indicator=True), MEDIAN_FEATURES),
        ("zero_num", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True), ZERO_FILL_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])
    preprocessor.set_output(transform="pandas")  # keeps readable column names for SHAP later
    return preprocessor


def evaluate(model, X, y):
    """Return MAE, RMSE and R2 for a fitted model on one data split."""
    pred = model.predict(X)
    return {
        "MAE": round(mean_absolute_error(y, pred), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y, pred))), 3),
        "R2": round(r2_score(y, pred), 3),
    }


def save_results(results_df, path=RESULTS_PATH):
    """Save the model comparison table to reports/model_results.csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(path, index=False)
    return path