"""Cleaning functions for DeliveryGuard.

Every function takes a DataFrame and returns a new one.
The input is never modified, so we can always compare before and after.
"""

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT

PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"

TEXT_COLS = [
    "ID", "Delivery_person_ID", "Order_Date", "Time_Orderd", "Time_Order_picked",
    "Weather_conditions", "Road_traffic_density", "Type_of_order",
    "Type_of_vehicle", "Festival", "City",
]

KM_PER_DEGREE = 111.0  # roughly how many km one degree of latitude covers


def rename_target(df):
    """'Time_taken (min)' has a space and brackets, which are awkward in code."""
    return df.rename(columns={"Time_taken (min)": "Time_taken_min"})


def strip_text_columns(df):
    """Remove stray spaces around text values, e.g. 'Low ' becomes 'Low'."""
    df = df.copy()
    for col in TEXT_COLS:
        df[col] = df[col].str.strip()
    return df


def fix_city_typo(df):
    """The source data spells 'Metropolitan' as 'Metropolitian'."""
    df = df.copy()
    df["City"] = df["City"].replace({"Metropolitian": "Metropolitan"})
    return df


def fix_coordinates(df):
    """Flag rows with a zeroed restaurant location and fix negative signs.

    Stage 1 findings:
    - 3,640 rows have restaurant lat/lon = 0. We keep them and flag them.
    - Some restaurant coordinates are negative (sign errors). abs() fixes them.
    """
    df = df.copy()
    zeroed = df["Restaurant_latitude"].abs() < 1

    # Safety check: the flagged rows must also have a zeroed restaurant longitude.
    if not (df.loc[zeroed, "Restaurant_longitude"].abs() < 1).all():
        raise ValueError("Some flagged rows have a real restaurant longitude. Check the data.")

    df["coords_missing"] = zeroed.astype(int)
    for col in ["Restaurant_latitude", "Restaurant_longitude"]:
        df[col] = df[col].abs()
    return df


def add_distance(df):
    """Approximate distance in km from the gap between the two coordinates.

    For zeroed rows the restaurant is (0, 0), so the gap equals the delivery
    value itself, which Stage 1 showed is a valid offset. Using the same
    formula for every row keeps the feature consistent. We ignore the
    longitude shrinkage with latitude, so this is an approximation, not
    exact haversine distance.
    """
    df = df.copy()
    lat_gap = (df["Delivery_location_latitude"] - df["Restaurant_latitude"]).abs()
    lon_gap = (df["Delivery_location_longitude"] - df["Restaurant_longitude"]).abs()
    df["distance_km"] = np.sqrt(lat_gap**2 + lon_gap**2) * KM_PER_DEGREE
    return df


def mark_invalid_as_missing(df):
    """Turn impossible values into NaN. They are filled later, inside the model pipeline."""
    df = df.copy()
    df.loc[df["Delivery_person_Ratings"] > 5, "Delivery_person_Ratings"] = np.nan
    df.loc[df["Delivery_person_Age"] < 18, "Delivery_person_Age"] = np.nan
    return df


def _time_to_minutes(series, name):
    """Convert mixed time formats to minutes since midnight (0-1439).

    The raw columns mix three formats:
    - "21:55"        clock time (HH:MM)
    - "24:05:00"     clock time with seconds; hour 24 means just after midnight
    - "0.833333333"  a fraction of a day (0.8333 = 20:00, 1 = 24:00)
    """
    s = series.str.strip()
    is_clock = s.str.contains(":", na=False)

    minutes = pd.Series(np.nan, index=s.index)

    # Clock style: split "HH:MM[:SS]" and turn hours and minutes into minutes
    parts = s[is_clock].str.split(":", expand=True)
    hours = pd.to_numeric(parts[0], errors="coerce")
    mins = pd.to_numeric(parts[1], errors="coerce")
    minutes.loc[is_clock] = hours * 60 + mins

    # Fraction style: multiply by 1440 minutes per day, round away float noise
    fraction = pd.to_numeric(s[~is_clock], errors="coerce")
    minutes.loc[~is_clock] = (fraction * 1440).round()

    # Nothing may fail silently: every value that was present must have parsed
    n_failed = minutes.isna().sum() - s.isna().sum()
    if n_failed != 0:
        raise ValueError(f"{name}: {n_failed} values could not be parsed.")
    if ((minutes < 0) | (minutes >= 25 * 60)).any():
        raise ValueError(f"{name}: values outside the 00:00-24:59 range.")

    # 24:00 and 24:05 wrap around to 00:00 and 00:05
    return minutes % 1440


def parse_dates(df):
    """Parse the date, and turn both time columns into minutes since midnight."""
    df = df.copy()
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], format="%d-%m-%Y")
    df["Order_time_min"] = _time_to_minutes(df["Time_Orderd"], "Time_Orderd")
    df["Pickup_time_min"] = _time_to_minutes(df["Time_Order_picked"], "Time_Order_picked")
    return df.drop(columns=["Time_Orderd", "Time_Order_picked"])


def clean_data(df):
    """Run every cleaning step in order and return the cleaned DataFrame."""
    df = rename_target(df)
    df = strip_text_columns(df)
    df = fix_city_typo(df)
    df = fix_coordinates(df)
    df = add_distance(df)
    df = mark_invalid_as_missing(df)
    df = parse_dates(df)
    return df


def save_cleaned_data(df, path=PROCESSED_DATA_PATH):
    """Save the cleaned data to data/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path