"""Feature engineering for DeliveryGuard.

Every function takes a DataFrame and returns a new one.
No function uses the target column to build a feature, so nothing leaks.
"""

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT

MODEL_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "model_data.csv"

TARGET = "Time_taken_min"

NUMERIC_FEATURES = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "distance_km",
    "multiple_deliveries",
    "order_hour",
]

CATEGORICAL_FEATURES = [
    "Weather_conditions",
    "Road_traffic_density",
    "Vehicle_condition",
    "Type_of_vehicle",
    "Festival",
    "City",
    "time_of_day",
    "weekday",
    "distance_band",
]

# Columns we deliberately do NOT give to the model (reasons are in the notebook).
EXCLUDED_COLUMNS = [
    "ID", "Delivery_person_ID", "Pickup_time_min", "Type_of_order",
    "Restaurant_latitude", "Restaurant_longitude",
    "Delivery_location_latitude", "Delivery_location_longitude",
    "coords_missing", "Order_Date", "Order_time_min",
]


def drop_missing_festival(df):
    """Drop the rows with no Festival value.

    The dashboard always asks for a festival answer, so these rows can never
    occur at prediction time. In EDA they were also unusual: all of them
    had delivery times between 10 and 14 minutes.
    """
    out = df[df["Festival"].notna()].copy()
    print(f"Dropped {len(df) - len(out)} rows with missing Festival: {len(df)} -> {len(out)}")
    return out


def add_time_features(df):
    """Create order_hour, time_of_day and weekday. Missing order times stay missing."""
    df = df.copy()
    df["order_hour"] = df["Order_time_min"] // 60   # minutes since midnight -> hour 0-23

    hour = df["order_hour"]
    conditions = [hour.between(5, 11), hour.between(12, 16), hour.between(17, 21)]
    labels = ["morning", "afternoon", "evening"]
    # Anything else (22, 23, 0-4) is "night"; np.select needs a default for that.
    df["time_of_day"] = np.select(conditions, labels, default="night")
    df.loc[hour.isna(), "time_of_day"] = np.nan   # unknown hour -> unknown group

    df["weekday"] = df["Order_Date"].dt.day_name()
    return df


def add_distance_band(df):
    """Group distance into the three tiers seen in EDA."""
    df = df.copy()
    band = pd.cut(df["distance_km"], bins=[0, 4, 10, 25],
                  labels=["short", "medium", "long"])
    if band.isna().any():
        raise ValueError("Some distances fall outside 0-25 km. Check distance_km.")
    df["distance_band"] = band.astype(str)
    return df


def build_model_data(df):
    """Run all feature steps and keep only the model inputs plus the target."""
    df = drop_missing_festival(df)
    df = add_time_features(df)
    df = add_distance_band(df)

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    # Safety checks: leakage and missing columns must stop the code, not pass quietly.
    if TARGET in features:
        raise ValueError("The target must not be one of the features.")
    clash = set(features) & set(EXCLUDED_COLUMNS)
    if clash:
        raise ValueError(f"Excluded columns found in the feature list: {clash}")
    missing_cols = [c for c in features + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    if df[TARGET].isna().any():
        raise ValueError("The target has missing values.")

    return df[features + [TARGET]]


def save_model_data(df, path=MODEL_DATA_PATH):
    """Save the model-ready data to data/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path