"""Data audit for DeliveryGuard.

Measures, from the cleaned data, the patterns that suggest the dataset was generated
rather than recorded. Each finding stores the numbers it is based on, so the
dashboard and the README can show them without any figure typed by hand.

Evidence lines are measured. Reading lines are interpretation, not proof.
Only matplotlib is used for plots, imported inside the plot functions.
"""

import json

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT
from src.features import add_distance_band

AUDIT_PATH = PROJECT_ROOT / "reports" / "audit_findings.json"
DELAY_MINUTES = 32.0   # the delay threshold used throughout the project


# ---------------------------------------------------------------- measurements
def _hour(df):
    d = df.dropna(subset=["Order_time_min"]).copy()
    d["order_hour"] = (d["Order_time_min"] // 60).astype(int)
    return d


def hour_purity(df, col):
    """How well does the order hour alone fix `col`?

    achieved: share of orders whose value equals the most common value for their hour.
    baseline: share one guess for all orders would get (the most common value overall).
    """
    d = _hour(df).dropna(subset=[col])
    table = pd.crosstab(d["order_hour"], d[col])
    total = table.values.sum()
    achieved = table.max(axis=1).sum() / total
    baseline = table.sum().max() / total
    top_share = table.max(axis=1) / table.sum(axis=1)
    return table, float(achieved), float(baseline), top_share


def offset_equality(df):
    """Share of orders where the latitude and longitude gaps to the delivery point are equal."""
    lat = (df["Delivery_location_latitude"] - df["Restaurant_latitude"]).abs().round(3)
    lon = (df["Delivery_location_longitude"] - df["Restaurant_longitude"]).abs().round(3)
    return float((lat == lon).mean())


def rider_variation(df):
    """How much does one rider's age and rating change between their orders?"""
    g = df.groupby("Delivery_person_ID")
    out, distinct_counts = {"riders": int(g.ngroups)}, {}
    for col, name in [("Delivery_person_Age", "age"), ("Delivery_person_Ratings", "rating")]:
        distinct = g[col].nunique()
        spread = (g[col].max() - g[col].min()).dropna()
        out[f"share_one_{name}"] = float((distinct <= 1).mean())
        out[f"median_{name}_spread"] = float(spread.median())
        distinct_counts[name] = distinct
    return out, distinct_counts


def pickup_gaps(df):
    """Counts of the minutes between ordering and pickup."""
    gap = ((df["Pickup_time_min"] - df["Order_time_min"]) % 1440).dropna()
    return gap.value_counts().sort_index()


def category_balance(df, col):
    share = df[col].dropna().value_counts(normalize=True)
    return float(share.min()), float(share.max()), int(len(share))


def _mean_by(df, col, decimals):
    d = df.dropna(subset=[col])
    return d.groupby(d[col].round(decimals))["Time_taken_min"].agg(["size", "mean"])


def step_evidence(df):
    """Average delivery time on either side of the age-30 and rating-4.5 steps."""
    ages, ratings = _mean_by(df, "Delivery_person_Age", 0), _mean_by(df, "Delivery_person_Ratings", 1)
    da, dr = df.dropna(subset=["Delivery_person_Age"]), df.dropna(subset=["Delivery_person_Ratings"])
    get = lambda s, k: float(s["mean"].get(k, np.nan))
    return {
        "age_below_30": float(da.loc[da["Delivery_person_Age"] < 30, "Time_taken_min"].mean()),
        "age_from_30": float(da.loc[da["Delivery_person_Age"] >= 30, "Time_taken_min"].mean()),
        "age_29": get(ages, 29.0), "age_30": get(ages, 30.0),
        "rating_below_45": float(dr.loc[dr["Delivery_person_Ratings"] < 4.5, "Time_taken_min"].mean()),
        "rating_from_45": float(dr.loc[dr["Delivery_person_Ratings"] >= 4.5, "Time_taken_min"].mean()),
        "rating_44": get(ratings, 4.4), "rating_45": get(ratings, 4.5),
    }


def festival_facts(df):
    fest, other = df[df["Festival"] == "Yes"], df[df["Festival"] == "No"]
    missing = df.loc[df["Festival"].isna(), "Time_taken_min"]
    return {
        "festival_orders": int(len(fest)),
        "festival_slower": float((fest["Time_taken_min"] > DELAY_MINUTES).mean()),
        "other_slower": float((other["Time_taken_min"] > DELAY_MINUTES).mean()),
        "festival_jam": float((fest["Road_traffic_density"] == "Jam").mean()),
        "other_jam": float((other["Road_traffic_density"] == "Jam").mean()),
        "missing_n": int(len(missing)), "missing_min": float(missing.min()),
        "missing_max": float(missing.max()), "missing_mean": float(missing.mean()),
        "overall_mean": float(df["Time_taken_min"].mean()),
    }


# ---------------------------------------------------------------- findings
def build_findings(df):
    """The list of findings: id, title, evidence (measured), reading (interpretation), figure."""
    findings = []

    table, ach, base, top = hour_purity(df, "Road_traffic_density")
    pure = int((top >= 0.99).sum())
    findings.append({
        "id": "clock_traffic", "figure": "22_audit_clock.png",
        "title": "Traffic follows the clock",
        "evidence": (f"For {pure} of {len(top)} order hours, one traffic level covers at least 99% of orders. "
                     f"Guessing each hour's most common traffic level gets {ach:.0%} of orders right, "
                     f"against {base:.0%} for one guess made without the hour."),
        "reading": ("Real traffic varies from day to day at the same hour, so an hour that almost fixes it "
                    "suggests a rule built into the data. The model cannot separate traffic from time of day, "
                    "and inputs such as Jam traffic at 9am are outside what it has seen."),
    })

    _, ach_d, base_d, top_d = hour_purity(add_distance_band(df), "distance_band")
    pure_d = int((top_d >= 0.99).sum())
    findings.append({
        "id": "clock_distance", "figure": "22_audit_clock.png",
        "title": "Delivery distance follows the clock too",
        "evidence": (f"For {pure_d} of {len(top_d)} order hours, one distance band (short, medium or long) covers "
                     f"at least 99% of orders. The hour fixes the band for {ach_d:.0%} of orders, "
                     f"against {base_d:.0%} for one guess without it."),
        "reading": ("A trip does not get longer because of the hour it was ordered. This suggests distance, "
                    "traffic and hour were generated together."),
    })

    levels = df["distance_km"].round(1).value_counts().sort_index()
    findings.append({
        "id": "distance_levels", "figure": "23_audit_levels.png",
        "title": "Distance takes about a dozen values",
        "evidence": (f"Distance takes only {len(levels)} distinct values when rounded to 0.1 km, from "
                     f"{levels.index.min():.1f} to {levels.index.max():.1f} km, with between {int(levels.min()):,} "
                     f"and {int(levels.max()):,} orders per value. The latitude and longitude gaps between the "
                     f"restaurant and the delivery point are equal in {offset_equality(df):.1%} of orders."),
        "reading": ("Real trips form a continuous range. A few fixed values with equal latitude and longitude "
                    "gaps suggest the delivery point was created by adding a fixed offset to the restaurant."),
    })

    riders, _ = rider_variation(df)
    findings.append({
        "id": "rider_variation", "figure": "24_audit_riders.png",
        "title": "A rider's age and rating change between orders",
        "evidence": (f"Across {riders['riders']:,} riders, {riders['share_one_age']:.0%} have a single recorded "
                     f"age and {riders['share_one_rating']:.0%} a single rating (missing values ignored). "
                     f"The typical rider's age varies by {riders['median_age_spread']:g} years and their "
                     f"rating by {riders['median_rating_spread']:.1f} points between orders."),
        "reading": ("In real data a rider's age is fixed and a rating changes slowly. Here both behave like "
                    "per-order attributes, so what the model learned about age and rating should not be read "
                    "as a statement about riders."),
    })

    gaps = pickup_gaps(df)
    shares = ", ".join(f"{g:g} min {n / gaps.sum():.0%}" for g, n in gaps.items())
    findings.append({
        "id": "pickup_gap", "figure": "23_audit_levels.png",
        "title": "Pickup follows the order by fixed amounts",
        "evidence": (f"Among {int(gaps.sum()):,} orders with both times, the gap between ordering and pickup "
                     f"takes {len(gaps)} distinct values: {shares}."),
        "reading": ("Real preparation times vary continuously. A handful of fixed gaps suggests the pickup "
                    "time was generated from the order time."),
    })

    wmin, wmax, wn = category_balance(df, "Weather_conditions")
    omin, omax, on = category_balance(df, "Type_of_order")
    findings.append({
        "id": "balance", "figure": None,
        "title": "Categories are split almost evenly",
        "evidence": (f"The {wn} weather types each hold {wmin:.1%} to {wmax:.1%} of orders (an equal split would be "
                     f"{1 / wn:.1%}). The {on} order types each hold {omin:.1%} to {omax:.1%} (equal split "
                     f"{1 / on:.1%})."),
        "reading": "Real orders are rarely this evenly spread, which suggests the categories were drawn at random.",
    })

    s = step_evidence(df)
    findings.append({
        "id": "steps", "figure": "25_audit_steps.png",
        "title": "Delivery time jumps at age 30 and rating 4.5",
        "evidence": (f"Average delivery time is {s['age_below_30']:.1f} min below age 30 and "
                     f"{s['age_from_30']:.1f} min from age 30. Riders aged 29 average {s['age_29']:.1f} min and "
                     f"aged 30 {s['age_30']:.1f}. Ratings below 4.5 average {s['rating_below_45']:.1f} min and "
                     f"ratings from 4.5 {s['rating_from_45']:.1f}; ratings of 4.4 average {s['rating_44']:.1f} "
                     f"and of 4.5 {s['rating_45']:.1f}."),
        "reading": ("A one-year or one-tenth-of-a-point change moving the average by several minutes looks like a "
                    "rule, not a gradual effect. The models learned these steps and rely on age and rating heavily."),
    })

    f = festival_facts(df)
    findings.append({
        "id": "festival", "figure": None,
        "title": "Festival orders are always slow and sit in slow conditions",
        "evidence": (f"{f['festival_slower']:.0%} of the {f['festival_orders']:,} festival orders took longer than "
                     f"{DELAY_MINUTES:g} min, against {f['other_slower']:.0%} of other orders. "
                     f"{f['festival_jam']:.0%} of festival orders are in Jam traffic, against {f['other_jam']:.0%} "
                     f"of other orders."),
        "reading": ("The festival effect cannot be separated from the conditions it comes with, so the festival "
                    "flag alone explains only part of the extra time."),
    })

    findings.append({
        "id": "missing_festival", "figure": None,
        "title": "Orders with no festival value are unusually fast",
        "evidence": (f"The {f['missing_n']} orders with no festival value all took between {f['missing_min']:g} and "
                     f"{f['missing_max']:g} min (average {f['missing_mean']:.1f}), against an overall average of "
                     f"{f['overall_mean']:.1f} min."),
        "reading": ("Ordinary missing values do not usually select a narrow band of delivery times. These rows "
                    "were left out of modeling."),
    })
    return findings


def save_audit(findings, path=AUDIT_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(findings, indent=1), encoding="utf-8")
    return path


def load_audit(path=AUDIT_PATH):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


# ---------------------------------------------------------------- figures
def plot_clock(df):
    """Traffic level and distance band by order hour."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    with_band = add_distance_band(df)
    for ax, data, col, title in [(axes[0], df, "Road_traffic_density", "Traffic level by order hour"),
                                 (axes[1], with_band, "distance_band", "Distance band by order hour")]:
        d = _hour(data).dropna(subset=[col])
        pd.crosstab(d["order_hour"], d[col], normalize="index").plot.bar(stacked=True, ax=ax, width=0.9)
        ax.set_title(title)
        ax.set_xlabel("Order hour (no orders from 1 to 7)")
        ax.set_ylabel("Share of orders")
        ax.legend(title="", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    return fig


def plot_levels(df):
    """Orders per distance value, and orders per pickup gap."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    levels = df["distance_km"].round(1).value_counts().sort_index()
    axes[0].bar([f"{v:.1f}" for v in levels.index], levels.values, color="#4c72b0")
    axes[0].set_title(f"Orders per distance value ({len(levels)} distinct values)")
    axes[0].set_xlabel("Distance (km, rounded)")
    axes[0].set_ylabel("Orders")
    axes[0].tick_params(axis="x", rotation=45)
    gaps = pickup_gaps(df)
    axes[1].bar([f"{g:g}" for g in gaps.index], gaps.values, color="#55a868")
    axes[1].set_title(f"Orders per pickup gap ({len(gaps)} distinct values)")
    axes[1].set_xlabel("Minutes between ordering and pickup")
    axes[1].set_ylabel("Orders")
    fig.tight_layout()
    return fig


def plot_riders(df, min_orders=30):
    """How much does one rider's age and rating change between orders? (busy riders only)"""
    import matplotlib.pyplot as plt
    counts = df.groupby("Delivery_person_ID").size()
    busy = df[df["Delivery_person_ID"].isin(counts[counts >= min_orders].index)]
    g = busy.groupby("Delivery_person_ID")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, name, color in [(axes[0], "Delivery_person_Age", "age", "#4c72b0"),
                                 (axes[1], "Delivery_person_Ratings", "rating", "#c44e52")]:
        spread = (g[col].max() - g[col].min()).dropna()
        ax.hist(spread, bins=20, color=color)
        ax.set_title(f"Change in one rider's {name} between orders\n"
                     f"(riders with {min_orders}+ orders, n={len(spread)})")
        ax.set_xlabel(f"Highest minus lowest {name} for one rider")
        ax.set_ylabel("Riders")
    fig.tight_layout()
    return fig

def plot_steps(df, min_orders=30):
    """Average delivery time by rider age and by rider rating."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, col, decimals, step, label in [(axes[0], "Delivery_person_Age", 0, 29.5, "Rider age"),
                                           (axes[1], "Delivery_person_Ratings", 1, 4.45, "Rider rating")]:
        t = _mean_by(df, col, decimals)
        t = t[t["size"] >= min_orders]
        ax.plot(t.index, t["mean"], marker="o", linestyle="none", color="#4c72b0")
        ax.axvline(step, color="red", linestyle="--", linewidth=1)
        ax.set_title(f"Average delivery time by {label.lower()}")
        ax.set_xlabel(label)
        ax.set_ylabel("Average delivery time (min)")
    fig.tight_layout()
    return fig