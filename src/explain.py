"""SHAP helpers for DeliveryGuard."""

import numpy as np
import pandas as pd
import shap

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def clean_column_name(col):
    """'cat__Weather_conditions_Sunny' -> 'Weather_conditions_Sunny'."""
    name = col.split("__", 1)[1]
    return name.replace("missingindicator_", "MISSING_")


def original_feature(col):
    """Map a preprocessed column back to the feature it came from.

    Missing-value flags count towards their feature, because 'this value was
    missing' is part of what that feature tells the model.
    """
    name = col.split("__", 1)[1].replace("missingindicator_", "")
    if name in NUMERIC_FEATURES:
        return name
    # Longest names first, so a feature that is a prefix of another cannot steal its columns.
    for feat in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        if name.startswith(feat + "_"):
            return feat
    raise ValueError(f"Cannot map column '{col}' back to an original feature.")


def get_shap_values(pipeline, X, explainer=None):
    """Return the preprocessed rows, their SHAP values and the base value.

    SHAP values are in the model's output units: minutes for the regression model,
    log-odds for the classifier. base_value is the model's average output, and
    base_value + the sum of one row's SHAP values equals that row's prediction.
    Pass a ready-made `explainer` to avoid rebuilding it on every call.
    """
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    X_t = prep.transform(X)
    if explainer is None:
        explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_t)
    if isinstance(values, list):           # some versions return one array per class
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:                   # (rows, features, classes) -> keep the last class
        values = values[:, :, -1]
    base = float(np.ravel(explainer.expected_value)[-1])
    return X_t, values, base

def group_shap(values, columns):
    """Add up the SHAP values of columns that came from the same original feature."""
    groups = [original_feature(c) for c in columns]
    return pd.DataFrame(values, columns=columns).T.groupby(groups).sum().T


def importance_table(grouped):
    """Average absolute SHAP per feature: how far, on average, a feature moves a prediction."""
    imp = grouped.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({
        "mean_abs_shap": imp.round(3),
        "share_of_total_%": (100 * imp / imp.sum()).round(1),
    })


def category_effect(grouped, X_raw, feature):
    """Average SHAP contribution of one feature, split by that feature's values."""
    d = pd.DataFrame({"value": X_raw[feature].values, "shap": grouped[feature].values})
    return (d.groupby("value", dropna=False)["shap"]
            .agg(orders="size", mean_shap="mean").round(2))


def sigmoid(x):
    """Turn log-odds into a probability between 0 and 1."""
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def _format_value(v):
    """Show numbers with at most 2 decimals ('10.99', '4.7', '1'); leave text as it is."""
    try:
        return f"{float(v):.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(v)


def explain_order(grouped, X_raw, base, i, top=8):
    """Break one order's prediction into per-feature contributions.

    Returns the `top` largest contributions and base + the sum of ALL contributions
    (minutes for the regression model, log-odds for the classifier).
    """
    row = grouped.iloc[i]
    out = pd.DataFrame({
        "value": [_format_value(v) for v in X_raw.iloc[i].reindex(row.index)],
        "contribution": row.values,
    }, index=row.index)
    out = out.reindex(out["contribution"].abs().sort_values(ascending=False).index)
    return out.head(top), base + row.sum()


def plot_order(ax, contrib, title, xlabel="Contribution to predicted time (min)"):
    """Horizontal bars: red pushes the prediction up, green pushes it down."""
    labels = [f"{f} = {v}" for f, v in zip(contrib.index, contrib["value"])]
    colors = ["#c44e52" if c > 0 else "#55a868" for c in contrib["contribution"]]
    ax.barh(labels[::-1], contrib["contribution"].values[::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)