"""Small helpers shared by the EDA notebook."""

import pandas as pd

from src.data_loader import PROJECT_ROOT
from src.cleaning import PROCESSED_DATA_PATH

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def load_clean_data(path=PROCESSED_DATA_PATH):
    """Load the cleaned CSV. parse_dates turns Order_Date back into a real date."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run notebooks/02_data_cleaning.ipynb first."
        )
    return pd.read_csv(path, parse_dates=["Order_Date"])


def save_figure(fig, name):
    """Save a matplotlib figure to reports/figures/<name>.png and return the path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path