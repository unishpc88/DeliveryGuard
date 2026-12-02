"""Tests for the riskiest parts of DeliveryGuard.

Run from the project folder with the venv active:
    python -m pytest
"""

import numpy as np
import pandas as pd
import pytest

from src import cleaning, features
from src.explain import group_shap, original_feature
from src.features import (CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, MODEL_DATA_PATH,
                          NUMERIC_FEATURES, TARGET)
from src.predict import (ALLOWED_VALUES, DEFAULT_INPUTS, DeliveryGuardPredictor,
                         build_input_row, distance_band_from_km,
                         time_of_day_from_hour, validate_inputs)
from src.preprocessing import build_preprocessor, prepare_categoricals, split_data
from src.train_classifier import (DELAY_MODEL_PATH, assign_risk_tier, choose_risk_cuts,
                                  get_delay_threshold, label_metrics,
                                  make_delay_labels, tier_table)
from src.train_regression import FINAL_MODEL_PATH


# ---------------------------------------------------------------- cleaning
def test_time_parsing_handles_all_three_formats():
    raw = pd.Series(["21:55", "24:05:00", "0.833333333", "1", "0.5", None])
    minutes = cleaning._time_to_minutes(raw, "test")
    assert minutes.iloc[:5].tolist() == [1315.0, 5.0, 1200.0, 0.0, 720.0]
    assert np.isnan(minutes.iloc[5])          # a missing time stays missing


def test_time_parsing_stops_on_values_it_cannot_read():
    with pytest.raises(ValueError):
        cleaning._time_to_minutes(pd.Series(["21:55", "banana"]), "test")
    with pytest.raises(ValueError):
        cleaning._time_to_minutes(pd.Series(["21:55", "26:00"]), "test")


def coords_frame(rows):
    return pd.DataFrame(rows, columns=["Restaurant_latitude", "Restaurant_longitude",
                                       "Delivery_location_latitude", "Delivery_location_longitude"])


def test_coordinates_fix_signs_and_flag_zeroed_rows():
    df = coords_frame([[12.90, 77.60, 12.93, 77.64],
                       [-12.90, -77.60, 12.93, 77.64],
                       [0.0, 0.0, 0.03, 0.04]])
    out = cleaning.fix_coordinates(df)
    assert out["coords_missing"].tolist() == [0, 0, 1]
    assert out["Restaurant_latitude"].tolist() == [12.90, 12.90, 0.0]
    assert out["Restaurant_longitude"].tolist() == [77.60, 77.60, 0.0]
    assert df["Restaurant_latitude"].iloc[1] < 0       # the input was not modified


def test_coordinates_stop_when_only_the_latitude_is_zero():
    with pytest.raises(ValueError):
        cleaning.fix_coordinates(coords_frame([[0.0, 77.60, 0.03, 77.64]]))


def test_distance_uses_the_same_formula_for_normal_and_zeroed_rows():
    df = coords_frame([[10.0, 70.0, 10.03, 70.04], [0.0, 0.0, 0.03, 0.04]])
    assert cleaning.add_distance(df)["distance_km"].tolist() == pytest.approx([5.55, 5.55])


def test_invalid_ratings_and_ages_become_missing():
    df = pd.DataFrame({"Delivery_person_Ratings": [4.5, 6.0, 5.0],
                       "Delivery_person_Age": [17.0, 18.0, 30.0]})
    out = cleaning.mark_invalid_as_missing(df)
    assert out["Delivery_person_Ratings"].isna().tolist() == [False, True, False]
    assert out["Delivery_person_Age"].isna().tolist() == [True, False, False]


def test_city_typo_and_target_rename():
    df = pd.DataFrame({"City": ["Metropolitian", "Urban"], "Time_taken (min)": [20, 30]})
    out = cleaning.rename_target(cleaning.fix_city_typo(df))
    assert out["City"].tolist() == ["Metropolitan", "Urban"]
    assert "Time_taken_min" in out.columns


# ---------------------------------------------------------------- features
def test_missing_festival_rows_are_dropped():
    assert len(features.drop_missing_festival(pd.DataFrame({"Festival": ["No", "Yes", None]}))) == 2


def test_time_features():
    df = pd.DataFrame({
        "Order_time_min": [0, 8 * 60, 12 * 60, 17 * 60 + 30, 22 * 60, np.nan],
        "Order_Date": pd.to_datetime(["2022-02-11"] * 6),          # a Friday
    })
    out = features.add_time_features(df)
    assert out["order_hour"].iloc[:5].tolist() == [0, 8, 12, 17, 22]
    assert out["time_of_day"].iloc[:5].tolist() == ["night", "morning", "afternoon", "evening", "night"]
    assert pd.isna(out["order_hour"].iloc[5]) and pd.isna(out["time_of_day"].iloc[5])
    assert set(out["weekday"]) == {"Friday"}


def test_distance_bands_follow_the_stage_4_tiers():
    out = features.add_distance_band(pd.DataFrame({"distance_km": [1.6, 4.0, 4.1, 10.0, 10.1, 22.0]}))
    assert out["distance_band"].tolist() == ["short", "short", "medium", "medium", "long", "long"]


def test_distance_band_rejects_impossible_distances():
    with pytest.raises(ValueError):
        features.add_distance_band(pd.DataFrame({"distance_km": [0.0, 5.0]}))


def test_feature_lists_have_no_leakage():
    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert TARGET not in all_features
    assert not set(all_features) & set(EXCLUDED_COLUMNS)
    assert len(all_features) == len(set(all_features))
    assert "Pickup_time_min" in EXCLUDED_COLUMNS


# ---------------------------------------------------------------- prediction inputs
@pytest.mark.parametrize("hour, expected", [
    (0, "night"), (4, "night"), (5, "morning"), (11, "morning"), (12, "afternoon"),
    (16, "afternoon"), (17, "evening"), (21, "evening"), (22, "night"), (23, "night"),
])
def test_time_of_day_groups(hour, expected):
    assert time_of_day_from_hour(hour) == expected


@pytest.mark.parametrize("km, expected", [
    (1, "short"), (4, "short"), (4.5, "medium"), (10, "medium"), (10.5, "long"), (25, "long"),
])
def test_distance_band_from_km(km, expected):
    assert distance_band_from_km(km) == expected


@pytest.mark.parametrize("km", [0, -1, 25.5])
def test_distance_band_from_km_rejects_impossible_values(km):
    with pytest.raises(ValueError):
        distance_band_from_km(km)


def test_default_inputs_are_valid():
    validate_inputs(DEFAULT_INPUTS)


@pytest.mark.parametrize("change, message", [
    ({"Road_traffic_density": "Gridlock"}, "Gridlock"),
    ({"order_hour": 25}, "order_hour"),
    ({"order_hour": 12.5}, "whole number"),
    ({"Delivery_person_Ratings": 6.0}, "Delivery_person_Ratings"),
    ({"Delivery_person_Age": 10}, "Delivery_person_Age"),
    ({"distance_km": 0}, "distance_km"),
    ({"Festival": None}, "Festival is required"),
    ({"Festival": "Maybe"}, "Festival"),
    ({"extra_field": 1}, "Unknown input fields"),
])
def test_bad_inputs_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        validate_inputs({**DEFAULT_INPUTS, **change})


def test_missing_field_is_rejected():
    inputs = {k: v for k, v in DEFAULT_INPUTS.items() if k != "weekday"}
    with pytest.raises(ValueError, match="weekday is required"):
        validate_inputs(inputs)


def test_all_problems_are_reported_together():
    with pytest.raises(ValueError) as error:
        validate_inputs({**DEFAULT_INPUTS, "order_hour": 25, "Festival": "Maybe"})
    assert "order_hour" in str(error.value) and "Festival" in str(error.value)


def test_input_row_has_the_columns_the_models_expect():
    X = build_input_row(DEFAULT_INPUTS)
    assert list(X.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert len(X) == 1
    assert all(X[c].dtype == "float64" for c in NUMERIC_FEATURES)
    assert X["time_of_day"].iloc[0] == "evening"       # hour 18
    assert X["distance_band"].iloc[0] == "long"        # 12 km
    assert X["Vehicle_condition"].iloc[0] == "1"       # a category, stored as text


# ---------------------------------------------------------------- preprocessing and splits
def test_missing_categories_become_unknown():
    X = build_input_row(DEFAULT_INPUTS)
    X["Vehicle_condition"] = 1            # as stored in the model data file
    X["City"] = np.nan
    out = prepare_categoricals(X)
    assert out["City"].iloc[0] == "Unknown"
    assert out["Vehicle_condition"].iloc[0] == "1"


def test_split_has_the_expected_sizes_and_no_overlap():
    df = pd.concat([build_input_row(DEFAULT_INPUTS)] * 1000, ignore_index=True)
    df[TARGET] = np.arange(1000) % 40 + 10
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    assert (len(X_train), len(X_val), len(X_test)) == (700, 150, 150)
    train, val, test = (set(X.index) for X in (X_train, X_val, X_test))
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(train | val | test) == 1000
    assert list(X_train.index) == list(y_train.index)


def make_varied_inputs(n=60, seed=0):
    """Random but valid orders, with a few missing values added afterwards."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        inputs = dict(DEFAULT_INPUTS)
        for field, options in ALLOWED_VALUES.items():
            inputs[field] = options[int(rng.integers(len(options)))]
        inputs["Delivery_person_Age"] = int(rng.integers(20, 40))
        inputs["Delivery_person_Ratings"] = float(rng.uniform(3.5, 5.0))
        inputs["distance_km"] = float(rng.uniform(1, 22))
        inputs["order_hour"] = int(rng.integers(0, 24))
        rows.append(build_input_row(inputs))
    X = pd.concat(rows, ignore_index=True)
    X.loc[0, "Delivery_person_Age"] = np.nan
    X.loc[1, "Delivery_person_Ratings"] = np.nan
    X.loc[2, "order_hour"] = np.nan
    X.loc[3, "multiple_deliveries"] = np.nan
    return X


def test_every_preprocessed_column_belongs_to_a_known_feature():
    prepared = build_preprocessor().fit_transform(make_varied_inputs())
    assert int(prepared.isna().sum().sum()) == 0               # nothing left to fill
    grouped = group_shap(np.zeros((len(prepared), prepared.shape[1])), list(prepared.columns))
    assert set(grouped.columns) == set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)


@pytest.mark.parametrize("column, feature", [
    ("cat__Weather_conditions_Sunny", "Weather_conditions"),
    ("cat__Road_traffic_density_Jam", "Road_traffic_density"),
    ("cat__Type_of_vehicle_electric_scooter", "Type_of_vehicle"),
    ("cat__time_of_day_evening", "time_of_day"),
    ("cat__distance_band_long", "distance_band"),
    ("cat__Vehicle_condition_0", "Vehicle_condition"),
    ("median_num__distance_km", "distance_km"),
    ("median_num__missingindicator_Delivery_person_Age", "Delivery_person_Age"),
    ("zero_num__multiple_deliveries", "multiple_deliveries"),
    ("zero_num__missingindicator_multiple_deliveries", "multiple_deliveries"),
])
def test_column_names_map_back_to_their_feature(column, feature):
    assert original_feature(column) == feature


def test_unknown_column_is_rejected():
    with pytest.raises(ValueError):
        original_feature("cat__Mystery_column_x")


# ---------------------------------------------------------------- delay label and tiers
def test_delay_label_is_strictly_slower_than_the_threshold():
    y = pd.Series([10, 20, 32, 33, 54])
    assert make_delay_labels(y, 32.0).tolist() == [0, 0, 0, 1, 1]    # exactly 32 min is on time


def test_delay_threshold_is_the_75th_percentile():
    assert get_delay_threshold(pd.Series(range(1, 101))) == pytest.approx(75.25)


def test_risk_tier_boundaries():
    tiers = assign_risk_tier([0.0, 0.19, 0.20, 0.69, 0.70, 1.0], 0.20, 0.70)
    assert list(tiers) == ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_tier_table_counts_and_rates():
    table = tier_table([0, 0, 1, 1, 1], ["Low", "Low", "Medium", "High", "High"])
    assert table["orders"].tolist() == [2, 1, 2]
    assert table["delayed_rate"].tolist() == [0.0, 1.0, 1.0]
    assert table["share_of_all_delays"].tolist() == [0.0, 0.333, 0.667]


def test_label_metrics():
    m = label_metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert (m["TP"], m["FN"], m["TN"], m["FP"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["F1"] == 0.5


def test_risk_cuts_refuse_to_guess_when_the_rules_cannot_be_met():
    with pytest.raises(ValueError):
        choose_risk_cuts(np.ones(1000), np.linspace(0, 1, 1000))


# ---------------------------------------------------------------- end to end (needs the saved files)
needs_files = pytest.mark.skipif(
    not (MODEL_DATA_PATH.exists() and FINAL_MODEL_PATH.exists() and DELAY_MODEL_PATH.exists()),
    reason="needs the saved models and data/processed/model_data.csv (run src.run_pipeline first)",
)


@pytest.fixture(scope="module")
def predictor():
    return DeliveryGuardPredictor()


@needs_files
def test_default_prediction_is_sensible_and_adds_up(predictor):
    r = predictor.predict(DEFAULT_INPUTS)
    assert 15 < r["predicted_minutes"] < 40
    assert 0.0 <= r["delay_probability"] <= 1.0
    assert r["risk_tier"] in {"Low", "Medium", "High"}
    shown = (r["average_prediction_min"] + sum(f["minutes"] for f in r["time_factors"])
             + r["other_factors_min"])
    assert shown == pytest.approx(r["predicted_minutes"], abs=1e-6)
    assert r["warnings"] == []


@needs_files
def test_unusual_orders_get_warnings(predictor):
    jam_at_9am = {**DEFAULT_INPUTS, "order_hour": 9, "Road_traffic_density": "Jam"}
    assert predictor.predict(jam_at_9am)["warnings"]


@needs_files
def test_festival_and_extra_deliveries_raise_the_prediction(predictor):
    base = predictor.predict(DEFAULT_INPUTS)["predicted_minutes"]
    assert predictor.predict({**DEFAULT_INPUTS, "Festival": "Yes"})["predicted_minutes"] > base
    assert predictor.predict({**DEFAULT_INPUTS, "multiple_deliveries": 3})["predicted_minutes"] > base


@needs_files
def test_predictor_rejects_invalid_input(predictor):
    with pytest.raises(ValueError):
        predictor.predict({**DEFAULT_INPUTS, "Road_traffic_density": "Gridlock"})