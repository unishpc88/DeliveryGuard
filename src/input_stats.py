"""Summary counts used by the dashboard's rare-input warnings.

Only aggregate counts are stored, never order-level rows, so the file is
small and can be committed even though the data itself cannot.
"""

import json

from src.data_loader import PROJECT_ROOT
from src.preprocessing import load_model_data

STATS_PATH = PROJECT_ROOT / "reports" / "input_stats.json"

COUNTED = ["Festival", "City", "Type_of_vehicle", "multiple_deliveries", "Weather_conditions",
           "Road_traffic_density", "Vehicle_condition", "order_hour", "distance_band"]
WHOLE_NUMBER = {"multiple_deliveries", "order_hour", "Vehicle_condition"}
RANGE_COLS = ["Delivery_person_Age", "Delivery_person_Ratings", "distance_km"]


def stat_key(col, value):
    """The text key used for a value in the JSON file ('1.0' and 1 both become '1')."""
    return str(int(float(value))) if col in WHOLE_NUMBER else str(value)


def compute_input_stats(df):
    """Count how often each value, and each hour/traffic and distance/traffic pair, occurs."""
    stats = {"counts": {}, "totals": {}, "ranges": {}, "hour_traffic": {}, "band_traffic": {}}
    for col in COUNTED:
        values = df[col].dropna()
        stats["totals"][col] = int(len(values))
        stats["counts"][col] = {stat_key(col, v): int(n) for v, n in values.value_counts().items()}
    for col in RANGE_COLS:   # the range holding 98% of the training orders
        stats["ranges"][col] = [float(df[col].quantile(0.01)), float(df[col].quantile(0.99))]
    for (hour, traffic), n in df.groupby(["order_hour", "Road_traffic_density"]).size().items():
        stats["hour_traffic"][f"{int(hour)}|{traffic}"] = int(n)
    for (band, traffic), n in df.groupby(["distance_band", "Road_traffic_density"]).size().items():
        stats["band_traffic"][f"{band}|{traffic}"] = int(n)
    return stats


def save_input_stats(df, path=STATS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(compute_input_stats(df), indent=1), encoding="utf-8")
    return path


def load_input_stats(path=STATS_PATH):
    """Load the committed summary; if it is missing, rebuild it from model_data.csv."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return compute_input_stats(load_model_data())