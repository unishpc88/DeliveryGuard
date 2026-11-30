"""Prediction core for DeliveryGuard: from user inputs to a full result."""

import warnings

import numpy as np
import pandas as pd
import shap

from src.explain import explain_order, get_shap_values, group_shap
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.preprocessing import load_model_data, prepare_categoricals
from src.train_classifier import assign_risk_tier, load_classifier
from src.train_regression import load_model

# SHAP prints this notice for LightGBM classifiers; the values are handled in get_shap_values.
warnings.filterwarnings(
    "ignore", message="LightGBM binary classifier with TreeExplainer shap values output has changed"
)

# The 12 things a user enters. time_of_day and distance_band are derived from them.
INPUT_FIELDS = [
    "Delivery_person_Age", "Delivery_person_Ratings", "distance_km", "multiple_deliveries",
    "order_hour", "Weather_conditions", "Road_traffic_density", "Vehicle_condition",
    "Type_of_vehicle", "Festival", "City", "weekday",
]

ALLOWED_VALUES = {
    "Weather_conditions": ["Sunny", "Cloudy", "Fog", "Windy", "Stormy", "Sandstorms"],
    "Road_traffic_density": ["Low", "Medium", "High", "Jam"],
    "Vehicle_condition": [0, 1, 2, 3],
    "Type_of_vehicle": ["motorcycle", "scooter", "electric_scooter", "bicycle"],
    "Festival": ["No", "Yes"],
    "City": ["Metropolitan", "Urban", "Semi-Urban"],
    "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "multiple_deliveries": [0, 1, 2, 3],
}
NUMERIC_RANGES = {  # hard limits; anything outside is rejected
    "Delivery_person_Age": (18, 65),
    "Delivery_person_Ratings": (1.0, 5.0),
    "distance_km": (0.5, 25.0),
    "order_hour": (0, 23),
}

LABELS = {
    "Road_traffic_density": "Traffic", "Weather_conditions": "Weather",
    "multiple_deliveries": "Other deliveries carried", "distance_km": "Distance",
    "Delivery_person_Age": "Rider age", "Delivery_person_Ratings": "Rider rating",
    "Vehicle_condition": "Vehicle condition code", "Festival": "Festival",
    "City": "City type", "order_hour": "Order hour", "time_of_day": "Time of day",
    "Type_of_vehicle": "Vehicle type", "weekday": "Weekday", "distance_band": "Distance band",
}

RARE_CATEGORY_SHARE = 0.01   # warn if fewer than 1% of training orders have this value
RARE_HOUR_SHARE = 0.005      # warn if fewer than 0.5% of training orders were placed at this hour
RARE_COMBO_COUNT = 30        # warn if fewer than 30 training orders have this combination

# A realistic order: hour 18 is Medium traffic in the data.
# A neutral starting order: Medium traffic at hour 18 (as in the data), middle-of-the-road values elsewhere.
DEFAULT_INPUTS = {
    "Delivery_person_Age": 32, "Delivery_person_Ratings": 4.7, "distance_km": 12.0,
    "multiple_deliveries": 1, "order_hour": 18, "Weather_conditions": "Windy",
    "Road_traffic_density": "Medium", "Vehicle_condition": 1, "Type_of_vehicle": "motorcycle",
    "Festival": "No", "City": "Metropolitan", "weekday": "Wednesday",
}


def time_of_day_from_hour(hour):
    """Same groups as Stage 4: morning 5-11, afternoon 12-16, evening 17-21, night otherwise."""
    if 5 <= hour <= 11:
        return "morning"
    if 12 <= hour <= 16:
        return "afternoon"
    if 17 <= hour <= 21:
        return "evening"
    return "night"


def distance_band_from_km(km):
    """Same tiers as Stage 4: short up to 4 km, medium up to 10 km, long up to 25 km."""
    if km <= 0 or km > 25:
        raise ValueError(f"distance_km must be between 0 and 25, got {km}.")
    if km <= 4:
        return "short"
    if km <= 10:
        return "medium"
    return "long"


def validate_inputs(inputs):
    """Raise one ValueError listing every problem, instead of failing on the first."""
    problems = []
    for field in INPUT_FIELDS:
        value = inputs.get(field)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            problems.append(f"{field} is required.")
            continue
        if field in ALLOWED_VALUES:
            if value not in ALLOWED_VALUES[field]:
                problems.append(f"{field} = {value!r} is not allowed. Choose from {ALLOWED_VALUES[field]}.")
        else:
            low, high = NUMERIC_RANGES[field]
            try:
                number = float(value)
            except (TypeError, ValueError):
                problems.append(f"{field} = {value!r} is not a number.")
                continue
            if not low <= number <= high:
                problems.append(f"{field} = {value} is outside the allowed range {low} to {high}.")
            elif field == "order_hour" and number != int(number):
                problems.append(f"order_hour = {value} must be a whole number.")
    extra = set(inputs) - set(INPUT_FIELDS)
    if extra:
        problems.append(f"Unknown input fields: {sorted(extra)}.")
    if problems:
        raise ValueError("Invalid inputs:\n- " + "\n- ".join(problems))


def build_input_row(inputs):
    """Turn the user's 12 inputs into the one-row table the saved models expect."""
    validate_inputs(inputs)
    row = {f: inputs[f] for f in INPUT_FIELDS}
    row["Vehicle_condition"] = str(int(row["Vehicle_condition"]))   # a category, stored as text
    row["time_of_day"] = time_of_day_from_hour(int(row["order_hour"]))
    row["distance_band"] = distance_band_from_km(float(row["distance_km"]))

    X = pd.DataFrame([row])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].astype(float)
    return prepare_categoricals(X)


def _display_value(feature, value):
    if feature == "distance_km":
        return f"{value} km"
    if feature == "order_hour":
        return f"{value}:00"
    return str(value)


def _strength(log_odds):
    size = abs(log_odds)
    if size < 0.1:
        return "negligible"
    if size < 0.5:
        return "slight"
    if size < 1.5:
        return "moderate"
    return "strong"


class DeliveryGuardPredictor:
    """Loads both saved models once, then answers any number of prediction requests."""

    def __init__(self):
        self.reg = load_model()
        bundle = load_classifier()
        self.clf = bundle["pipeline"]
        self.delay_threshold = bundle["delay_threshold_min"]
        self.low_cut = bundle["low_cut"]
        self.high_cut = bundle["high_cut"]

        self._reg_explainer = shap.TreeExplainer(self.reg.named_steps["model"])
        self._clf_explainer = shap.TreeExplainer(self.clf.named_steps["model"])

        # Training data, used only to warn about rare inputs (never to change a prediction).
        self._ref = load_model_data()
        self._ranges = {c: (self._ref[c].quantile(0.01), self._ref[c].quantile(0.99))
                        for c in ["Delivery_person_Age", "Delivery_person_Ratings", "distance_km"]}

    # ---- warnings about inputs the model has rarely or never seen ----
    def _share(self, col, value):
        series = self._ref[col].dropna()
        if col in ("multiple_deliveries", "order_hour"):
            match = (series == float(value)).sum()
        elif col == "Vehicle_condition":
            match = (series.astype(int) == int(value)).sum()
        else:
            match = (series.astype(str) == str(value)).sum()
        return match / len(series), int(match)

    def _combo(self, col, value, traffic):
        ref = self._ref
        cond = (ref[col] == float(value)) if col == "order_hour" else (ref[col] == value)
        return int((cond & (ref["Road_traffic_density"] == traffic)).sum()), int(cond.sum())

    def _warnings(self, inputs):
        out = []
        for col, (lo, hi) in self._ranges.items():
            value = float(inputs[col])
            if value < lo or value > hi:
                out.append(f"{LABELS[col]} = {value:g} is outside the range of 98% of the training orders "
                           f"({lo:g} to {hi:g}). Treat this prediction with caution.")

        for col in ["Festival", "City", "Type_of_vehicle", "multiple_deliveries",
                    "Weather_conditions", "Road_traffic_density", "Vehicle_condition"]:
            share, n = self._share(col, inputs[col])
            if share < RARE_CATEGORY_SHARE:
                out.append(f"Only {n} training orders ({share:.1%}) have {LABELS[col].lower()} = {inputs[col]}. "
                           "The model has few examples, so this prediction is less reliable.")

        hour, traffic = int(inputs["order_hour"]), inputs["Road_traffic_density"]
        share, n = self._share("order_hour", hour)
        if share < RARE_HOUR_SHARE:
            out.append(f"Only {n} training orders ({share:.2%}) were placed at {hour}:00. "
                       "The model has very little experience with this hour.")
        else:
            count, total = self._combo("order_hour", hour, traffic)
            if count < RARE_COMBO_COUNT:
                out.append(f"Only {count} of {total} training orders placed at {hour}:00 had {traffic} traffic. "
                           "In this dataset traffic follows the clock, so the model has little experience with this combination.")

        band = distance_band_from_km(float(inputs["distance_km"]))
        count, total = self._combo("distance_band", band, traffic)
        if count < RARE_COMBO_COUNT:
            out.append(f"Only {count} of {total} training orders with a {band} trip had {traffic} traffic. "
                       "The model has little experience with this combination.")
        return out

    # ---- the main function ----
    def predict(self, inputs, top=6):
        X = build_input_row(inputs)                      # validates first; raises ValueError if invalid
        minutes = float(self.reg.predict(X)[0])
        proba = float(self.clf.predict_proba(X)[0, 1])
        tier = str(assign_risk_tier([proba], self.low_cut, self.high_cut)[0])

        # Why this delivery time? Contributions in minutes, relative to the average prediction.
        X_t, v_reg, base_reg = get_shap_values(self.reg, X, self._reg_explainer)
        g_reg = group_shap(v_reg, list(X_t.columns))
        top_reg, total_reg = explain_order(g_reg, X, base_reg, 0, top=top)
        time_factors = []
        for feat, row in top_reg.iterrows():
            c, shown = float(row["contribution"]), _display_value(feat, row["value"])
            verb = "no noticeable effect" if abs(c) < 0.05 else f"{'adds' if c > 0 else 'saves'} about {abs(c):.1f} min"
            time_factors.append({"feature": feat, "label": LABELS[feat], "value": shown,
                                 "minutes": c, "text": f"{LABELS[feat]} = {shown}: {verb}"})
        other = float(total_reg - base_reg - top_reg["contribution"].sum())

        # Why this delay chance? Direction and strength only (log-odds contributions).
        X_tc, v_clf, base_clf = get_shap_values(self.clf, X, self._clf_explainer)
        g_clf = group_shap(v_clf, list(X_tc.columns))
        top_clf, _ = explain_order(g_clf, X, base_clf, 0, top=top)
        risk_factors = []
        for feat, row in top_clf.iterrows():
            c, shown = float(row["contribution"]), _display_value(feat, row["value"])
            strength = _strength(c)
            text = (f"{LABELS[feat]} = {shown}: no meaningful effect on delay risk" if strength == "negligible"
                    else f"{LABELS[feat]} = {shown}: {'raises' if c > 0 else 'lowers'} delay risk ({strength})")
            risk_factors.append({"feature": feat, "label": LABELS[feat], "value": shown,
                                 "log_odds": c, "odds_multiplier": float(np.exp(c)),
                                 "strength": strength, "text": text})

        warns = self._warnings(inputs)
        if (minutes < self.delay_threshold - 5 and proba >= 0.5) or \
           (minutes > self.delay_threshold + 5 and proba < 0.2):
            warns.append(
                f"The two models disagree: the predicted time is {minutes:.0f} min, but the chance of taking "
                f"longer than {self.delay_threshold:.0f} min is {proba:.0%}. This input combination looks unlike "
                "most training orders, so treat both numbers with caution."
            )

        return {
            "predicted_minutes": minutes,
            "delay_probability": proba,
            "risk_tier": tier,
            "delay_threshold_min": self.delay_threshold,
            "average_prediction_min": base_reg,
            "time_factors": time_factors,
            "other_factors_min": other,
            "risk_factors": risk_factors,
            "warnings": warns,
        }
        