from pathlib import Path
import pandas as pd

# Project root = the folder that contains "src". Works no matter where you run from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Zomato Dataset.csv"


def load_raw_data(path=RAW_DATA_PATH):
    """Load the raw CSV exactly as it is. No cleaning happens here."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Put the CSV in data/raw/ first."
        )
    return pd.read_csv(path)