"""DeliveryGuard dashboard.

Run from the project folder, with the venv active:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))   # lets this file import from src/

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.audit import load_audit
from src.predict import ALLOWED_VALUES, DEFAULT_INPUTS, DeliveryGuardPredictor

FIGURES = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
REPO_URL = "https://github.com/unishpc88/DeliveryGuard"

st.set_page_config(page_title="DeliveryGuard", page_icon="🚚", layout="wide")
st.markdown("<style>.block-container {padding-top: 2.5rem;}</style>", unsafe_allow_html=True)

# Example orders. Each stays inside combinations the data contains (traffic matches the hour).
PRESETS = {
    "Default order": dict(DEFAULT_INPUTS),
    "Quiet morning": {
        "Delivery_person_Age": 26, "Delivery_person_Ratings": 4.8, "distance_km": 3.0,
        "multiple_deliveries": 0, "order_hour": 9, "Weather_conditions": "Sunny",
        "Road_traffic_density": "Low", "Vehicle_condition": 1, "Type_of_vehicle": "scooter",
        "Festival": "No", "City": "Urban", "weekday": "Tuesday"},
    "Evening rush": {
        "Delivery_person_Age": 34, "Delivery_person_Ratings": 4.2, "distance_km": 14.0,
        "multiple_deliveries": 1, "order_hour": 20, "Weather_conditions": "Cloudy",
        "Road_traffic_density": "Jam", "Vehicle_condition": 0, "Type_of_vehicle": "motorcycle",
        "Festival": "No", "City": "Metropolitan", "weekday": "Friday"},
    "Festival evening": {
        "Delivery_person_Age": 31, "Delivery_person_Ratings": 4.5, "distance_km": 14.0,
        "multiple_deliveries": 2, "order_hour": 20, "Weather_conditions": "Fog",
        "Road_traffic_density": "Jam", "Vehicle_condition": 0, "Type_of_vehicle": "motorcycle",
        "Festival": "Yes", "City": "Metropolitan", "weekday": "Saturday"},
}
TIER_ICON = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}


# ---------- helpers ----------
@st.cache_resource
def get_predictor():
    """Load both models once; Streamlit keeps them in memory between clicks."""
    return DeliveryGuardPredictor()


def show_figure(name, caption=None):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.warning(f"Figure {name} is missing. Re-run the notebook that creates it.")


def read_report(name):
    path = REPORTS / name
    return pd.read_csv(path) if path.exists() else None


def format_chance(p):
    if p < 0.01:
        return "under 1%"
    if p > 0.99:
        return "over 99%"
    return f"{p:.0%}"


def tier_banner(result):
    tier = result["risk_tier"]
    message = (f"{TIER_ICON[tier]} {tier} delay risk: estimated {format_chance(result['delay_probability'])} "
               f"chance of taking longer than {result['delay_threshold_min']:.0f} min")
    if result["warnings"]:
        message += " (unusual input: read the warnings before relying on this)"
    {"Low": st.success, "Medium": st.warning, "High": st.error}[tier](message)


def order_summary(o):
    return (f"{o['order_hour']:02d}:00, {o['Road_traffic_density']} traffic, {o['Weather_conditions']} weather, "
            f"{o['distance_km']:g} km, {o['multiple_deliveries']} other deliveries, festival {o['Festival']}, "
            f"rider aged {o['Delivery_person_Age']} rated {o['Delivery_person_Ratings']:g}")


def apply_preset(values):
    """Button callback: fill the form, then predict. Runs before the page redraws."""
    for field, value in values.items():
        st.session_state[f"in_{field}"] = value
    st.session_state["inputs"] = dict(values)
    st.session_state["result"] = get_predictor().predict(values)


def factor_chart(result):
    """Horizontal bars: red adds minutes, green saves minutes. The biggest effect is on top."""
    rows = [(f"{f['label']} = {f['value']}", f["minutes"]) for f in result["time_factors"]]
    rows.append(("All other factors", result["other_factors_min"]))
    rows.sort(key=lambda r: abs(r[1]))
    labels, values = [r[0] for r in rows], [r[1] for r in rows]
    colors = ["#c44e52" if v > 0 else "#55a868" for v in values]
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(rows) + 0.9))
    ax.barh(labels, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Minutes added (red) or saved (green)")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def input_form():
    """Draw the order form. Widget values live in st.session_state under 'in_<field>'."""
    with st.form("order_form"):
        a, b = st.columns(2)
        with a:
            st.markdown("**Order and conditions**")
            hour = st.selectbox("Order hour", list(range(24)), key="in_order_hour",
                                format_func=lambda h: f"{h:02d}:00")
            weekday = st.selectbox("Weekday", ALLOWED_VALUES["weekday"], key="in_weekday")
            distance = st.slider("Distance (km)", min_value=1.0, max_value=25.0, step=0.5,
                                 key="in_distance_km")
            multi = st.selectbox("Other deliveries the rider is carrying",
                                 ALLOWED_VALUES["multiple_deliveries"], key="in_multiple_deliveries")
            traffic = st.selectbox("Road traffic", ALLOWED_VALUES["Road_traffic_density"],
                                   key="in_Road_traffic_density")
            weather = st.selectbox("Weather", ALLOWED_VALUES["Weather_conditions"],
                                   key="in_Weather_conditions")
        with b:
            st.markdown("**Rider, vehicle and area**")
            festival = st.selectbox("Festival", ALLOWED_VALUES["Festival"], key="in_Festival")
            city = st.selectbox("City type", ALLOWED_VALUES["City"], key="in_City")
            age = st.number_input("Rider age", min_value=18, max_value=65, step=1,
                                  key="in_Delivery_person_Age")
            rating = st.slider("Rider rating", min_value=1.0, max_value=5.0, step=0.1,
                               key="in_Delivery_person_Ratings")
            vehicle = st.selectbox("Vehicle type", ALLOWED_VALUES["Type_of_vehicle"],
                                   key="in_Type_of_vehicle")
            condition = st.selectbox("Vehicle condition code (0-3)", ALLOWED_VALUES["Vehicle_condition"],
                                     key="in_Vehicle_condition")
        submitted = st.form_submit_button("Predict", type="primary")

    inputs = {
        "Delivery_person_Age": age, "Delivery_person_Ratings": rating, "distance_km": distance,
        "multiple_deliveries": multi, "order_hour": hour, "Weather_conditions": weather,
        "Road_traffic_density": traffic, "Vehicle_condition": condition, "Type_of_vehicle": vehicle,
        "Festival": festival, "City": city, "weekday": weekday,
    }
    return submitted, inputs


def show_result(result):
    for w in result["warnings"]:
        st.warning(w)
    avg = result["average_prediction_min"]
    diff = round(result["predicted_minutes"] - avg)
    c1, c2 = st.columns(2)
    c1.metric("Predicted delivery time", f"{result['predicted_minutes']:.0f} min",
              delta=(f"{diff:+d} min vs the {avg:.0f} min average" if diff
                     else f"same as the {avg:.0f} min average"),
              delta_color="inverse" if diff else "off")
    c2.metric(f"Chance of taking longer than {result['delay_threshold_min']:.0f} min",
              format_chance(result["delay_probability"]))
    st.progress(min(max(result["delay_probability"], 0.0), 1.0))
    tier_banner(result)

    st.markdown("**What drives this predicted time**")
    st.caption(f"Measured against the average prediction of {avg:.1f} min. These describe how the model "
               "behaves on this dataset, not real-world cause and effect.")
    factor_chart(result)
    with st.expander("The same, in words"):
        for f in result["time_factors"]:
            st.markdown(f"- {f['text']}")
        st.markdown(f"- All other factors together: {result['other_factors_min']:+.1f} min")
        st.caption("Rider age has a step at 30 and rider rating a step at 4.5, so a small change in "
                   "either can move the prediction by several minutes.")


# ---------- start-up ----------
try:
    with st.spinner("Loading models..."):
        predictor = get_predictor()
except FileNotFoundError as error:
    st.error(f"{error}\n\nRun the notebooks that create the saved models and data first.")
    st.stop()

for field, value in DEFAULT_INPUTS.items():
    st.session_state.setdefault(f"in_{field}", value)
if "result" not in st.session_state:                 # something to show before the first click
    st.session_state["inputs"] = dict(DEFAULT_INPUTS)
    st.session_state["result"] = predictor.predict(DEFAULT_INPUTS)

st.title("🚚 DeliveryGuard")
st.caption("Delivery time and delay-risk prediction, explained with SHAP. Results describe this dataset, "
           "which shows signs of being partly generated: see the Data audit and About tabs.")

tabs = st.tabs(["📦 Predict", "⚠️ Delay risk", "🔍 Feature importance", "🧪 Data audit",
                "📊 Dataset insights", "📈 Model performance", "ℹ️ About"])

# ---------- Predict ----------
with tabs[0]:
    st.subheader("Predict a delivery")
    st.caption("Pick an example or enter your own order. All inputs are required: orders with a missing hour, "
               "traffic or weather had about twice the error in testing, so there is no \"unknown\" option.")
    st.markdown("**Try an example**")
    for col, (name, values) in zip(st.columns(len(PRESETS)), PRESETS.items()):
        col.button(name, key=f"preset_{name}", on_click=apply_preset, args=(values,))

    left, right = st.columns([1.15, 1])
    with left:
        submitted, inputs = input_form()
    if submitted:
        try:
            st.session_state["result"] = predictor.predict(inputs)
            st.session_state["inputs"] = inputs
        except ValueError as error:
            left.error(str(error))
    with right:
        st.caption("Result for: " + order_summary(st.session_state["inputs"]))
        show_result(st.session_state["result"])

# ---------- Delay risk ----------
with tabs[1]:
    st.header("Delay risk analysis")
    st.write("An order counts as delayed if it takes longer than 32 minutes (the 75th percentile of training "
             "deliveries). The tier comes from the classifier's estimated chance: **Low** under 20%, "
             "**Medium** 20% to under 70%, **High** 70% or more.")
    result = st.session_state["result"]
    tier_table = read_report("delay_tier_test_results.csv")
    if tier_table is not None:
        # The first column holds the tier names; make sure it is called "tier".
        tier_table = tier_table.rename(columns={tier_table.columns[0]: "tier"})
    st.caption("Order shown: " + order_summary(st.session_state["inputs"]))
    tier_banner(result)
    if result["warnings"]:
        st.caption("This order triggered warnings. See the Predict tab.")
    if tier_table is not None:
        row = tier_table[tier_table["tier"] == result["risk_tier"]]
        if len(row):
            st.info(f"In the test data, {row['delayed_rate'].iloc[0]:.0%} of orders in the "
                    f"{result['risk_tier']} tier were actually delayed.")
    st.subheader("What raises or lowers this order's delay risk")
    for f in result["risk_factors"]:
        st.markdown(f"- {f['text']}")
    st.caption("Strength is a rough label for how far a factor moves the risk. "
               "The classifier tells orders apart well, but festival orders and orders with 2 or more other "
               "deliveries were almost always delayed in the training data, so those cases are easy for it.")
    if tier_table is not None:
        st.subheader("Do the tiers mean what they say? (test data)")
        shown = pd.DataFrame({
            "Risk tier": tier_table["tier"],
            "Orders": tier_table["orders"],
            "Actually delayed": (tier_table["delayed_rate"] * 100).round(1).astype(str) + "%",
            "Share of all delays": (tier_table["share_of_all_delays"] * 100).round(1).astype(str) + "%",
        })
        st.dataframe(shown, hide_index=True)
    show_figure("15_risk_tiers_validation.png", "Actual delay rate per tier (validation data)")

# ---------- Feature importance ----------
with tabs[2]:
    st.header("Feature importance")
    st.write("SHAP splits each prediction into one contribution per feature. The bars show the average size "
             "of that contribution. One-hot columns (for example the seven weather values) are added back "
             "together, so each feature is ranked as a whole.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Delivery time (minutes)")
        show_figure("16_shap_importance.png")
    with c2:
        st.subheader("Delay risk (log-odds)")
        show_figure("20_shap_importance_delay.png")
    st.info("Both models rank the features almost identically (rank correlation 0.97): traffic first, then "
            "rider age, rider rating, weather and vehicle condition.")
    st.markdown(
        "- **Rare conditions rank low but matter a lot when present.** Festival orders add about 5.6 min on "
        "their own and orders with 3 other deliveries about 9.9 min, but they are rare.\n"
        "- **Traffic, distance and order hour overlap in this data.** The model leans on traffic and "
        "barely on the hour.\n"
        "- **Rider age and rating are important in both models.** Without age the validation error rose from "
        "3.05 to 3.79 min, and without both to 4.32 min."
    )
    show_figure("17_shap_beeswarm.png", "Each dot is one order. Right means the value raises the predicted time.")
    show_figure("19_shap_steps.png", "The model learned the steps found in the data.")

# ---------- Data audit ----------
with tabs[3]:
    st.header("Data audit")
    st.write("Before trusting any model, I checked whether the data behaves like recorded deliveries. "
             "Each finding separates what was **measured** from what I **read into it**. "
             "The readings are interpretation, not proof.")
    findings = load_audit()
    if not findings:
        st.warning("reports/audit_findings.json is missing. Run notebooks/09_data_audit.ipynb to create it.")
    else:
        for f in findings:
            with st.expander(f["title"], expanded=(f["id"] == "clock_traffic")):
                st.markdown(f"**Measured:** {f['evidence']}")
                st.markdown(f"**Reading:** {f['reading']}")
                if f.get("figure"):
                    show_figure(f["figure"])
        st.subheader("What this means for the models")
        st.markdown(
            "- **Scores describe this dataset**, not real delivery operations.\n"
            "- **Traffic, distance and order hour overlap**, so inputs such as Jam traffic at 9am are outside "
            "what the models have seen. The Predict tab warns about them.\n"
            "- **Rider age and rating drive the predictions here** (validation error rose from 3.05 to 3.79 min "
            "without age), but they are not stable properties of riders in this data. They should not be read "
            "as statements about riders.\n"
            "- **The festival effect is tangled with other slow conditions.**\n"
            "- **228 orders with no festival value were left out** of the models."
        )

# ---------- Dataset insights ----------
with tabs[4]:
    st.header("Dataset insights")
    INSIGHTS = {
        "Delivery time distribution": ("01_delivery_time_distribution.png",
            "Mean 26.3 min, median 26, range 10 to 54 min, mild right skew (0.49)."),
        "Weather": ("02_weather_vs_time.png",
            "Sunny averages 21.9 min, Cloudy and Fog about 28.9, Windy, Sandstorms and Stormy about 26. "
            "Stormy and Sandstorms are not slower than average, unlike real storms."),
        "Traffic": ("03_traffic_vs_time.png",
            "Average time rises from 21.3 min (Low) to 26.7 (Medium), 27.2 (High) and 31.2 (Jam)."),
        "Distance": ("04_distance_vs_time.png",
            "Steps, not a smooth trend: about 21 min up to 3 km, 24 to 26 for 4.7 to 9.4 km, "
            "about 30 from 11 km, flat beyond."),
        "Other deliveries": ("05_multiple_deliveries_vs_time.png",
            "Average time is 22.9, 26.9, 40.5 and 47.8 min for 0, 1, 2 and 3 other deliveries. "
            "Only 1,985 and 361 orders have 2 and 3."),
        "Peak hours": ("06_peak_hours.png",
            "The evening (17:00 to 23:00) is busiest with about 4,300 to 4,700 orders an hour. "
            "There are no orders in hours 1 to 7."),
        "Correlations": ("07_correlation_heatmap.png",
            "Strongest straight-line links with delivery time: other deliveries 0.39, rider rating -0.34, "
            "distance 0.32, rider age 0.30. Correlation misses step patterns like these."),
        "Rider age and rating": ("08_age_rating_vs_time.png",
            "Steps at age 30 (about 23 min below, 29.5 above) and at rating 4.5 (about 35 below, 24 above)."),
        "Festival, city, vehicle, order type": ("09_other_categoricals_vs_time.png",
            "Festival orders average 45.5 min against 26.0. Semi-Urban averages 49.7 min but has only "
            "164 orders. Order type has no effect."),
    }
    choice = st.selectbox("Choose a chart", list(INSIGHTS))
    fig_name, caption = INSIGHTS[choice]
    show_figure(fig_name)
    st.info(caption)
    with st.expander("How the data was cleaned"):
        st.markdown(
            "- 3,640 orders had the restaurant location zeroed out. They were kept, and distance came from "
            "the delivery offset.\n"
            "- 431 and 162 restaurant coordinates were negative (sign errors) and were fixed.\n"
            "- 53 ratings of 6.0 and 38 ages under 18 were set to missing.\n"
            "- Order times came in three formats and were converted to minutes since midnight.\n"
            "- 228 orders with no festival value were dropped from modeling (all took 10 to 14 minutes, and "
            "the dashboard always asks for a festival value).\n"
            "- Missing values are filled inside the model pipeline, using training data only."
        )

# ---------- Model performance ----------
with tabs[5]:
    st.header("Model performance")
    final = read_report("final_test_results.csv")
    results = read_report("model_results.csv")
    clf = read_report("delay_test_results.csv")
    st.subheader("Delivery time: final scores on the held-out test set")
    if final is not None:
        st.dataframe(final, hide_index=True)
    st.caption("The test set was scored once, after the model and its settings were chosen on validation data. "
               "On validation, 56% of orders were predicted within 3 min and 83% within 5 min.")
    if results is not None:
        st.subheader("All models on the validation set")
        val = results[results["split"] == "validation"][["model", "MAE", "RMSE", "R2"]].sort_values("MAE")
        st.dataframe(val, hide_index=True)
    show_figure("11_model_comparison_mae.png")
    show_figure("13_residuals_validation.png", "Errors are centered on zero. Very slow deliveries are underpredicted.")

    st.subheader("Delay risk: classifier scores on the test set")
    if clf is not None:
        r = clf.iloc[0]
        a, b, c, d = st.columns(4)
        a.metric("ROC-AUC", f"{r['ROC_AUC']:.3f}")
        b.metric("Precision", f"{r['precision']:.2f}")
        c.metric("Recall", f"{r['recall']:.2f}")
        d.metric("F1", f"{r['F1']:.2f}")
    st.caption("Without the festival orders and the orders with 2 or more other deliveries (almost always "
               "delayed), validation F1 was 0.805 instead of 0.851. Detecting delays by thresholding the "
               "regression prediction at 32 min worked about as well as the classifier.")
    show_figure("14_delay_roc_confusion.png")

    st.subheader("Limits of these numbers")
    st.markdown(
        "- A random split across about 8 weeks scored almost the same as training on the early weeks and "
        "testing on the last two (LightGBM validation MAE 3.105 vs 3.117), so the scores are not just a "
        "side effect of mixing dates.\n"
        "- Scores describe this dataset only. Other cities, months or a real delivery platform could behave "
        "very differently.\n"
        "- The risk tiers were changed once after the first test scoring, based on validation data, and the "
        "test tier table was recomputed."
    )

# ---------- About ----------
with tabs[6]:
    st.header("About DeliveryGuard")
    st.write(
        "DeliveryGuard predicts how long a food delivery will take, estimates the chance that it will be "
        "slow, and shows which factors the models relied on. Two LightGBM models do the work: a regression "
        "model for the delivery time in minutes, and a classifier for the chance of a slow delivery."
    )
    st.markdown(
        "**Data:** the *Zomato Delivery Operations Analytics Dataset* on Kaggle (author `saurabhbadole`), "
        "about 45,000 orders from 11 February to 6 April 2022. Check the dataset page for its license.\n\n"
        f"[Source code on GitHub]({REPO_URL}) · [Model card]({REPO_URL}/blob/main/docs/MODEL_CARD.md)"
    )
    final = read_report("final_test_results.csv")
    clf = read_report("delay_test_results.csv")
    if final is not None and clf is not None:
        a, b, c, d = st.columns(4)
        a.metric("Typical time error (test MAE)", f"{final.iloc[0]['MAE']:.1f} min")
        b.metric("Variation explained (R²)", f"{final.iloc[0]['R2']:.2f}")
        c.metric("Delay ranking (ROC-AUC)", f"{clf.iloc[0]['ROC_AUC']:.3f}")
        d.metric("Delay F1 score", f"{clf.iloc[0]['F1']:.2f}")

    st.subheader("Read this before trusting any number")
    st.warning(
        "- **The data looks partly generated.** Distance takes only about 12 values, traffic follows the clock "
        "(Jam only in the evening, Low at night), and a rider's age and rating change from order to order. "
        "Results describe *this dataset*, not real delivery operations. The measurements are in the Data audit tab.\n"
        "- **\"Delayed\" is relative.** The dataset has no promised delivery time, so an order counts as "
        "delayed if it takes longer than 32 minutes, which is the 75th percentile of the training data.\n"
        "- **Rider age and rating drive the predictions here.** Dropping age raised the validation error by "
        "0.74 min. This is a pattern in the data, and a real system should not treat riders differently by age.\n"
        "- **Festival effects are tangled with other slow conditions.** Festival orders also cluster in Jam "
        "traffic, Cloudy or Fog weather and one vehicle condition code.\n"
        "- **One input's effect depends on the rest of the order.** Explanations describe how the model "
        "behaves, not cause and effect.\n"
        "- **Unusual input combinations are less reliable.** The Predict tab warns when the data contains few "
        "similar orders."
    )