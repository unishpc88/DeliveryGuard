# 🚚 DeliveryGuard: Delivery Time and Delay-Risk Prediction

**Live demo:** [deliveryguard-app.streamlit.app](https://deliveryguard-app.streamlit.app)

*The app is hosted on Streamlit Community Cloud. If it has been idle, the first load may take a moment.*

DeliveryGuard predicts how long a food delivery will take, estimates the chance that it will be slow, and explains which factors drove each prediction. It is an end-to-end machine learning project: data cleaning, exploratory analysis, feature engineering, model comparison, SHAP explanations and a Streamlit dashboard.

![Dashboard: delivery time prediction](docs/screenshots/prediction.png)

> **Read this first.** The dataset shows strong signs of being partly generated (see [Limitations](#limitations-and-honest-caveats)). The results describe *this dataset*, not real delivery operations, and the headline scores should be read with that in mind.

## What it does

- **Predicts delivery time** in minutes from order, traffic, weather, rider and vehicle details.
- **Estimates delay risk** as a probability and a **Low / Medium / High** tier.
- **Explains each prediction** with SHAP, in plain language ("Sunny weather saves about 3.9 min").
- **Warns about unreliable inputs**, such as combinations the training data rarely or never contains (for example Jam traffic at 9am).

## Results at a glance

All figures below come from rows the models never saw during training or tuning. The test set was scored once, after the models and their settings were chosen on validation data.

### Delivery time (regression, test set)

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| **LightGBM (final, tuned)** | **3.086** | **3.875** | **0.836** |
| Linear Regression | 4.707 | 5.896 | 0.621 |
| Baseline (always predict the average) | 7.750 | 9.582 | 0.000 |

On the validation set, 56% of orders were predicted within 3 minutes and 83% within 5 minutes. The average delivery in the data takes 26.3 minutes.

### Model comparison (validation set, untuned starting settings except where noted)

| Model | MAE (min) | R² |
|---|---|---|
| LightGBM | 3.105 | 0.822 |
| Random Forest | 3.105 | 0.821 |
| XGBoost | 3.203 | 0.811 |
| Decision Tree | 3.756 | 0.732 |
| Linear Regression | 4.618 | 0.615 |
| Baseline | 7.513 | 0.000 |

After a small tuning search (validation data only), LightGBM reached a validation MAE of 3.054. LightGBM and Random Forest tied on accuracy. LightGBM was chosen because it overfits less (train/validation MAE gap of 0.15 vs 0.74 for the forest) and is smaller and faster.

Tree models beat Linear Regression by about a third because the data contains step-like effects (for example a jump in delivery time at rider age 30) that a straight line cannot follow.

### Delay risk (classification, test set)

"Delayed" means slower than **32 minutes**, the 75th percentile of training delivery times (about 25% of orders). The dataset has no promised delivery time, so this is a *relative* definition.

| Metric | Value |
|---|---|
| ROC-AUC | 0.976 |
| PR-AUC | 0.935 |
| Precision | 0.841 |
| Recall | 0.868 |
| F1 | 0.854 |

**A fairer number:** festival orders and orders with 2 or more other deliveries were almost always delayed in the data, which makes them easy to classify. Without them, validation F1 was **0.805** (ROC-AUC 0.968), compared with 0.851 on all orders. Report the lower figure when comparing against other work.

### Risk tiers (test set)

| Tier | Estimated delay chance | Orders | Actually delayed | Share of all delays |
|---|---|---|---|---|
| Low | under 20% | 4,631 | 2.2% | 5.8% |
| Medium | 20% to under 70% | 725 | 44.4% | 18.7% |
| High | 70% or more | 1,448 | 90.0% | 75.5% |

The first version of the tiers used average rates and hid orders with a 40% delay chance inside "Low risk". They were redefined by probability, after looking at validation data only. The test tier table was recomputed afterwards, so it is a second look at the test set and not a fully clean first one.

### Other checks

- **Date-based split:** training on 11 Feb to 23 Mar and scoring on 24 Mar to 6 Apr changed the error by at most 0.05 min (LightGBM: 3.117 vs 3.105 on the random split). The scores are not just an effect of mixing dates.
- **Delay detection by thresholding:** flagging an order when the *regression* prediction exceeds 32 minutes detected delays about as well as the classifier (ROC-AUC 0.972 vs 0.975 on validation). The classifier's main extra value is a probability, which the risk tiers need.

## What drives the predictions

SHAP splits each prediction into one contribution per feature. On average, the largest are:

| Feature | Share of total effect (delivery time model) |
|---|---|
| Road traffic | 17.7% |
| Rider age | 16.1% |
| Rider rating | 14.2% |
| Vehicle condition code | 12.3% |
| Weather | 12.1% |
| Distance | 11.4% |

The delay-risk model ranks the features almost identically (rank correlation 0.97).

![SHAP feature importance](reports/figures/16_shap_importance.png)

Rare conditions matter a lot when present but rank low on average. Orders with 3 other deliveries add about 9.9 minutes, and festival orders about 5.6 minutes on top of the other slow conditions they tend to come with.

## Dashboard

The Streamlit app has six tabs: overview and limitations, dataset insights, delivery time prediction (an input form), delay risk analysis, feature importance, and model performance.

| Prediction | Delay risk |
|---|---|
| ![Prediction tab](docs/screenshots/prediction.png) | ![Delay risk tab](docs/screenshots/delay_risk.png) |

## Project structure

```
DeliveryGuard/
├── app/
│   └── streamlit_app.py            # dashboard: 7 tabs, input form, warnings, data audit
├── data/
│   ├── raw/                        # original Kaggle CSV (not in Git)
│   └── processed/                  # cleaned_data.csv, model_data.csv (not in Git)
├── docs/
│   ├── MODEL_CARD.md               # intended use, limits, known failure cases
│   └── screenshots/                # dashboard screenshots used in the README
├── models/
│   ├── delivery_time_lightgbm.joblib   # final regression pipeline
│   └── delay_risk_lightgbm.joblib      # delay classifier plus tier cut-offs
├── notebooks/
│   ├── 01_dataset_understanding.ipynb  # shape, types, missing values, anomalies
│   ├── 02_data_cleaning.ipynb          # runs src/cleaning.py, checks the results
│   ├── 03_eda.ipynb                    # target, weather, traffic, distance, hours
│   ├── 04_feature_engineering.ipynb    # features and the excluded columns
│   ├── 05_regression_models.ipynb      # six models, tuning, residuals, test score
│   ├── 06_delay_risk.ipynb             # delay label, classifier, risk tiers
│   ├── 07_explainability.ipynb         # SHAP for both models
│   ├── 08_prediction_tests.ipynb       # checks of the prediction core
│   └── 09_data_audit.ipynb             # evidence the data looks generated
├── reports/
│   ├── final_test_results.csv          # regression test scores
│   ├── model_results.csv               # all models on validation data
│   ├── delay_test_results.csv          # classifier test scores
│   ├── delay_tier_test_results.csv     # risk tier table
│   ├── tuning_lightgbm.csv             # hyperparameter search results
│   ├── tuning_xgboost.csv
│   ├── input_stats.json                # counts behind the rare-input warnings
│   ├── audit_findings.json             # findings shown in the Data audit tab
│   └── figures/                        # 25 charts (01 to 25), used by the README and dashboard
├── src/
│   ├── data_loader.py                  # load the raw CSV
│   ├── cleaning.py                     # cleaning functions
│   ├── eda_helpers.py                  # load cleaned data, save figures
│   ├── features.py                     # feature engineering and feature lists
│   ├── preprocessing.py                # split, imputation, encoding, evaluation
│   ├── train_regression.py             # regression models and the final model
│   ├── tuning.py                       # hyperparameter search
│   ├── train_classifier.py             # delay label, classifier, risk tiers
│   ├── explain.py                      # SHAP helpers
│   ├── audit.py                        # data audit measurements and figures
│   ├── input_stats.py                  # counts used by the dashboard warnings
│   ├── predict.py                      # prediction core used by the dashboard
│   └── run_pipeline.py                 # raw CSV to saved models in one command
├── tests/
│   ├── test_deliveryguard.py           # 68 tests: parsing, validation, features, tiers, predictions
│   └── test_audit.py                   # 14 tests: the data audit
├── .gitignore
├── pytest.ini
├── requirements.txt                    # runtime libraries (used by the live app)
├── requirements-dev.txt                # adds notebook and test tools
└── README.md
```

Reusable logic lives in `src/`, and the notebooks call it and show the results.

## How to run it

Tested with Python 3.12 on Windows.

**1. Clone and install**

```bash
git clone https://github.com/unishpc88/DeliveryGuard.git
cd DeliveryGuard
python -m venv venv
venv\Scripts\activate          # on Mac/Linux: source venv/bin/activate
python -m pip install -r requirements.txt       # enough for the pipeline and the dashboard
python -m pip install -r requirements-dev.txt   # also installs what the notebooks and tests need
```

**2. Get the data.** Download the *Zomato Delivery Operations Analytics Dataset* from Kaggle (author `saurabhbadole`) and save the CSV as `data/raw/Zomato Dataset.csv`. The data is not stored in this repository.

**3. Build the data and the models with one command**

```bash
python -m src.run_pipeline
```

This cleans the data, builds the features, retrains the final delivery-time model and the delay classifier, scores them once on the test set, and saves the models and result tables. It finishes in seconds. It also compares its numbers with the ones in this README and reports any difference. It overwrites the files in `models/` and the test-result tables in `reports/`. To try it without touching them, run `python -m src.run_pipeline --out-dir pipeline_check`.

The pipeline does not repeat the model comparison, the tuning search, the date-based check or the SHAP figures. Those are in the notebooks, and the figures are already in the repository.

**4. Start the dashboard**

```bash
streamlit run app/streamlit_app.py
```

**5. Run the tests**

```bash
python -m pytest
```

82 tests cover the time parsing, coordinate fixes, input validation, feature lists, delay labels, risk tiers, the prediction core and the data audit. The last four need the saved models and `data/processed/model_data.csv`, so run step 3 first. They are skipped if those files are missing.

To explore or reproduce the analysis step by step, run the notebooks in numerical order using the `venv` kernel. The saved models load only with compatible library versions, so use the versions in `requirements.txt`.

## Data

- **Source:** *Zomato Delivery Operations Analytics Dataset*, Kaggle, author `saurabhbadole`. Check the dataset page for its license before reusing the data.
- **Size:** 45,584 orders with 20 columns, from 11 February to 6 April 2022, delivered by 1,320 riders.
- **Target:** delivery time in minutes (10 to 54, mean 26.3).

### Cleaning decisions

| Problem found | What was done |
|---|---|
| 3,640 orders (8%) with the restaurant location set to (0, 0) | Kept. Distance was computed from the delivery offset, and the offsets in those rows matched the normal set exactly. |
| 431 and 162 negative restaurant coordinates | Sign errors, fixed with the absolute value (the resulting offsets matched the normal range). |
| 53 ratings of 6.0 and 38 ages under 18 | Set to missing. |
| Order times in three formats (`21:55`, `24:05:00`, and day fractions like `0.833`) | Converted to minutes since midnight, with checks that stop the code if any value fails to parse. |
| 228 orders with no festival value | Dropped (all took 10 to 14 minutes, and the dashboard always asks for a festival answer). |
| Missing weather, traffic, age, rating, city and other-deliveries values | Filled inside the model pipeline using training data only. Missing "other deliveries" is filled with 0 because those orders matched the 0 group. |

### Features left out of the models, and why

- **Rider ID and order ID:** identifiers. The same rider appears many times.
- **Pickup time:** only known after the order is placed, so using it would leak the answer.
- **Order type:** no effect on delivery time (26.2 to 26.4 min for every type).
- **Raw coordinates:** replaced by distance.
## Data audit

Before trusting any model, I checked whether the data behaves like recorded deliveries. In several measurable ways it does not. Each row shows what was **measured** on the cleaned data (reproducible with `notebooks/09_data_audit.ipynb`) and what it **suggests**. The suggestions are interpretation, not proof.

| Pattern | Measured | What it suggests |
|---|---|---|
| Traffic follows the clock | For 13 of 17 order hours, one traffic level covers at least 99% of orders. Guessing each hour's most common level gets 97% right, against 34% without the hour. | Traffic was generated from the hour, so the models cannot separate the two. |
| Distance follows the clock | For 8 of 17 hours, one distance band covers at least 99% of orders. The hour fixes the band for 72% of orders, against 46% without it. | Distance, traffic and hour were generated together. |
| Distance takes 12 values | 12 distinct values (1.6 to 22.0 km). Latitude and longitude gaps are equal in 100.0% of orders. | The delivery point was created by adding a fixed offset to the restaurant. |
| Riders have no stable age or rating | Across 1,320 riders, none has a single recorded age or rating. The typical rider's age varies by 19 years and their rating by 1.2 points between orders. | Age and rating behave like per-order attributes, not properties of a person. |
| Fixed pickup gaps | The gap between ordering and pickup is 5, 10 or 15 minutes (34%, 33%, 33%). | Pickup times were generated from order times. |
| Even splits | The 6 weather types hold 16.2% to 17.0% of orders each, and the 4 order types 24.7% to 25.3%. | Categories were drawn at random. |
| Step effects | Average delivery time is 23.0 min below age 30 and 29.5 from 30. It is 35.0 min for ratings below 4.5 and 24.3 from 4.5. | These look like rules, not gradual effects. |
| Festival orders | All 896 festival orders took longer than 32 min (23% of other orders did). 70% are in Jam traffic (30% of other orders). | The festival effect cannot be separated from the conditions it comes with. |
| Missing festival values | The 228 orders with no festival value all took 10 to 14 min (average 11.2, against 26.3 overall). | Not ordinary missing values. These rows were left out of the models. |

![Traffic and distance by order hour](reports/figures/22_audit_clock.png)

![Rider age and rating step effects](reports/figures/25_audit_steps.png)

**What this means for the models:** the scores describe this dataset and not real deliveries, inputs such as Jam traffic at 9am are outside what the models have seen (the dashboard warns about them), and rider age and rating drive the predictions here without being stable properties of riders. They should not be read as statements about riders.

## Limitations and honest caveats

1. **The data looks partly generated.** Distance takes only about 12 distinct values (1.6 to 22 km). Traffic follows the clock almost exactly (Low at night, High around midday, Jam in the evening). Delivery distance, traffic and time of day are tied together. A rider's age and rating change from order to order, and several effects are clean steps (rider age 30, rider rating 4.5, distance about 10 km). Conclusions apply to this dataset, not to real operations. See the [data audit](#data-audit) for the measurements.
2. **"Delayed" is a relative label.** It means slower than 75% of the training deliveries, not a missed promise to a customer.
3. **Rider age and rating drive the predictions here.** Removing age raised the validation error from 3.05 to 3.79 min, and removing both to 4.32 min. This is a pattern in the data. A real delivery system should not penalise riders because of their age.
4. **Festival effects are tangled with other slow conditions.** All 896 festival orders took longer than 32 minutes, and they cluster in Jam traffic (70% vs 30% for other orders), Cloudy or Fog weather and one vehicle condition code. The festival flag alone adds only part of the extra time.
5. **One input's effect depends on the rest of the order.** SHAP describes how the model behaves, not cause and effect.
6. **Unusual input combinations are less reliable.** Jam traffic at 9am, a 2 km trip in Jam traffic, or hours with no orders at all (1am to 7am) never occur in the data. The dashboard shows a warning for these.
7. **Small groups.** Semi-Urban (164 orders), bicycles (68), and orders with 3 other deliveries (361) have little training data.
8. **The model is weakest on the slowest deliveries.** Orders that took 46 to 54 minutes were underpredicted by about 5 minutes on average. Orders with missing weather, traffic or hour had about twice the typical error, which is why the dashboard requires those inputs.
9. **Vehicle condition code (0 to 3):** its meaning is not documented in the sources I could access, so the dashboard calls it a "condition code".
10. **Scope:** about 8 weeks of data, one period, no real-time data. Other cities, months or platforms may behave very differently.

## Technologies

Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, SHAP, Matplotlib, Seaborn, Streamlit, Jupyter, Git.

## Author

Built by [@unishpc88](https://github.com/unishpc88) as a portfolio project.
