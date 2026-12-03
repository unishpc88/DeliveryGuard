"""Tests for the data audit.

Run from the project folder with the venv active:
    python -m pytest
"""

import re

import matplotlib
matplotlib.use("Agg")           # draw without opening windows

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src import audit
from src.cleaning import PROCESSED_DATA_PATH
from src.eda_helpers import load_clean_data


# ---------------------------------------------------------------- small made-up tables
def test_hour_purity_is_perfect_when_each_hour_has_one_value():
    df = pd.DataFrame({
        "Order_time_min": [8 * 60, 8 * 60 + 10, 17 * 60, 17 * 60 + 5, None],
        "Road_traffic_density": ["Low", "Low", "Jam", "Jam", "Medium"],   # last row has no hour
    })
    _, achieved, baseline, top_share = audit.hour_purity(df, "Road_traffic_density")
    assert achieved == 1.0
    assert baseline == 0.5
    assert top_share.tolist() == [1.0, 1.0]


def test_hour_purity_with_mixed_hours():
    df = pd.DataFrame({
        "Order_time_min": [8 * 60] * 4 + [17 * 60] * 4,
        "Road_traffic_density": ["Low", "Low", "Low", "Jam"] + ["Jam"] * 4,
    })
    _, achieved, baseline, top_share = audit.hour_purity(df, "Road_traffic_density")
    assert achieved == pytest.approx(7 / 8)
    assert baseline == pytest.approx(5 / 8)
    assert top_share.tolist() == pytest.approx([0.75, 1.0])


def test_offset_equality():
    df = pd.DataFrame({
        "Restaurant_latitude": [10.0, 10.0], "Restaurant_longitude": [70.0, 70.0],
        "Delivery_location_latitude": [10.03, 10.03], "Delivery_location_longitude": [70.03, 70.04],
    })
    assert audit.offset_equality(df) == 0.5


def test_pickup_gaps_wrap_past_midnight():
    df = pd.DataFrame({"Order_time_min": [100.0, 1430.0, 600.0, None],
                       "Pickup_time_min": [105.0, 5.0, 615.0, 20.0]})
    assert audit.pickup_gaps(df).to_dict() == {5.0: 1, 15.0: 2}


def test_rider_variation():
    df = pd.DataFrame({
        "Delivery_person_ID": ["A", "A", "B", "B"],
        "Delivery_person_Age": [20.0, 30.0, 25.0, 25.0],
        "Delivery_person_Ratings": [4.0, 4.0, 3.5, 4.5],
    })
    stats, distinct = audit.rider_variation(df)
    assert stats["riders"] == 2
    assert stats["share_one_age"] == 0.5 and stats["share_one_rating"] == 0.5
    assert stats["median_age_spread"] == 5.0 and stats["median_rating_spread"] == 0.5
    assert distinct["age"].to_dict() == {"A": 2, "B": 1}


def test_category_balance():
    low, high, n = audit.category_balance(pd.DataFrame({"c": ["a", "a", "b", "b", None]}), "c")
    assert (low, high, n) == (0.5, 0.5, 2)


# ---------------------------------------------------------------- the real cleaned data
needs_clean_data = pytest.mark.skipif(
    not PROCESSED_DATA_PATH.exists(),
    reason="needs data/processed/cleaned_data.csv (run src.run_pipeline first)",
)

EXPECTED_IDS = ["clock_traffic", "clock_distance", "distance_levels", "rider_variation",
                "pickup_gap", "balance", "steps", "festival", "missing_festival"]


@pytest.fixture(scope="module")
def clean():
    return load_clean_data()


@needs_clean_data
def test_findings_cover_every_pattern(clean):
    findings = audit.build_findings(clean)
    assert [f["id"] for f in findings] == EXPECTED_IDS
    for f in findings:
        assert f["title"] and f["evidence"] and f["reading"]
        assert not re.search(r"\bnan\b", f["evidence"], re.IGNORECASE)   # no broken numbers


@needs_clean_data
def test_findings_survive_saving_and_loading(clean, tmp_path):
    findings = audit.build_findings(clean)
    path = audit.save_audit(findings, tmp_path / "audit.json")
    assert audit.load_audit(path) == findings
    assert audit.load_audit(tmp_path / "missing.json") == []


@needs_clean_data
def test_dataset_facts_the_audit_relies_on(clean):
    assert clean["distance_km"].round(1).nunique() == 12
    assert len(audit.pickup_gaps(clean)) == 3
    assert audit.offset_equality(clean) >= 0.999
    facts = audit.festival_facts(clean)
    assert facts["festival_slower"] >= 0.999
    assert facts["missing_n"] == 228
    _, achieved, baseline, _ = audit.hour_purity(clean, "Road_traffic_density")
    assert achieved > 0.95 and baseline < 0.40


@needs_clean_data
def test_step_evidence_shows_both_jumps(clean):
    s = audit.step_evidence(clean)
    assert s["age_from_30"] - s["age_below_30"] > 5
    assert s["age_30"] - s["age_29"] > 5
    assert s["rating_below_45"] - s["rating_from_45"] > 5


@needs_clean_data
@pytest.mark.parametrize("plot", [audit.plot_clock, audit.plot_levels,
                                  audit.plot_riders, audit.plot_steps])
def test_audit_figures_draw(clean, plot):
    fig = plot(clean)
    try:
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)