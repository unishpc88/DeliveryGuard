# Model card: DeliveryGuard

This card describes the two models behind the DeliveryGuard dashboard: what they are for, how they were built and checked, where they fail, and what they must not be used for. Every number comes from the notebooks, the saved result tables in `reports/`, or `python -m src.run_pipeline`, which reproduces the headline figures.

## Summary

- **Purpose:** a portfolio and learning project that predicts food delivery time and the chance of a slow delivery, and explains each prediction.
- **Not for operations.** The data shows strong signs of being partly generated (see the [data audit](../README.md#data-audit)), so the models describe this dataset and not real deliveries.
- **Two models:** a LightGBM regressor for delivery time in minutes, and a LightGBM classifier for the probability that an order takes longer than 32 minutes.

## Models

| | Delivery-time model | Delay-risk model |
|---|---|---|
| Algorithm | LightGBM regressor | LightGBM classifier |
| Output | Predicted minutes | Probability of taking longer than 32 min, plus a Low / Medium / High tier |
| Settings | 200 trees, learning rate 0.03, 127 leaves, minimum 20 orders per leaf (tuned on validation data) | 200 trees, learning rate 0.05, 31 leaves (starting settings, not tuned) |
| Shared settings | 80% row and column sampling, random seed 42 | the same |
| Training rows | 38,552 (train + validation) | 38,552 (train + validation) |
| Saved as | `models/delivery_time_lightgbm.joblib` | `models/delay_risk_lightgbm.joblib` |

Both are scikit-learn pipelines. Missing values are filled and categories encoded inside the pipeline, using training data only.

**Inputs (12):** order hour, weekday, distance, number of other deliveries, traffic, weather, festival, city type, rider age, rider rating, vehicle type and vehicle condition code. Time of day and distance band are derived from them.

## Data

- **Source:** *Zomato Delivery Operations Analytics Dataset* on Kaggle (author `saurabhbadole`). Check the dataset page for its license.
- **Size:** 45,584 orders from 11 February to 6 April 2022, delivered by 1,320 riders. 228 orders with no festival value were left out, leaving 45,356.
- **Split:** random, 70% train (31,749), 15% validation (6,803) and 15% test (6,804), with a fixed seed.
- **Delay label:** an order counts as delayed if it takes **longer than 32.0 minutes**, the 75th percentile of training delivery times (about 25% of orders). The dataset has no promised delivery time, so this is a *relative* definition and not a missed customer promise.

## Intended use

- Exploring how a delivery-time and delay-risk model behaves, and how SHAP explanations read.
- Demonstrating a reproducible pipeline: cleaning, features, evaluation, explanation, a dashboard and tests.

## Out of scope

- **Dispatching, routing, promising delivery times to customers or any other operational decision.**
- **Assessing, ranking, paying or disciplining riders.** Rider age and rating are among the most important inputs here (see below), but in this data they are not stable properties of a person.
- **Other cities, months or platforms.** The data covers about eight weeks in one dataset.
- **Inputs the data does not contain:** order hours 1 to 7 (there are no orders then), traffic that does not match the hour (such as Jam at 9am), and rider ages or ratings outside the training range. The dashboard warns about these.

## Performance

All figures below are on rows not used for training or tuning. The test set was scored once, after the models and settings were chosen on validation data.

### Delivery time (test set)

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| LightGBM (final) | 3.086 | 3.875 | 0.836 |
| Linear Regression | 4.707 | 5.896 | 0.621 |
| Baseline (always predict the average) | 7.750 | 9.582 | 0.000 |

On the validation set, 56% of orders were predicted within 3 minutes and 83% within 5 minutes. The average delivery takes 26.3 minutes.

### Delay risk (test set, probability cut-off 0.4)

| ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.976 | 0.935 | 0.841 | 0.868 | 0.854 |

Festival orders and orders with 2 or more other deliveries were almost always delayed in the data, which makes them easy. On validation data **without** those orders, F1 was 0.805 and ROC-AUC 0.968, against 0.851 and 0.975 on all orders. Quote the lower figure when comparing with other work.

### Risk tiers (test set)

| Tier | Estimated delay chance | Orders | Actually delayed | Share of all delays |
|---|---|---|---|---|
| Low | under 20% | 4,631 | 2.2% | 5.8% |
| Medium | 20% to under 70% | 725 | 44.4% | 18.7% |
| High | 70% or more | 1,448 | 90.0% | 75.5% |

The tiers describe rates, not individual orders. The Low tier contains slow deliveries and the High tier contains some on-time ones.

## What the models rely on

Average share of the total SHAP effect (delivery-time model): traffic 17.7%, rider age 16.1%, rider rating 14.2%, vehicle condition code 12.3%, weather 12.1%, distance 11.4%. The delay model ranks the features almost identically.

- **Rider age and rating matter a lot.** Without age, validation MAE rose from 3.05 to 3.79 min, and without both to 4.32 min. In this data a rider's age and rating change between that rider's own orders, so they work as per-order attributes. The models also learned sharp steps at rider age 30 and rating 4.5 (average delivery time 23.0 vs 29.5 min around age 30, and 35.0 vs 24.3 min around rating 4.5). None of this should be read as a statement about riders.
- **Traffic, distance and order hour overlap.** Traffic is almost fixed by the hour, so the models cannot separate the two.
- **Festival effects are tangled with other slow conditions.** All 896 festival orders took longer than 32 minutes, and 70% were in Jam traffic against 30% of other orders. The festival flag alone accounts for only part of the extra time.

## Known weaknesses

- **Slow and fast extremes.** Orders that took 46 to 54 minutes were predicted about 5.1 minutes too fast on average, and orders that took 10 to 15 minutes about 3.5 minutes too slow (validation data).
- **Missing inputs.** Orders with missing weather or traffic had a MAE of 5.94 minutes (87 validation rows), and orders with a missing hour 5.5 minutes (245 rows), against about 3.05 overall. The dashboard requires hour, traffic and weather.
- **Unseen combinations.** Predictions for combinations the data never contains are extrapolations. Some fully favourable orders come out slower with Low traffic than with Medium traffic. Real orders of the same kind in the data did the same (average 19.7 vs 14.2 minutes), but it is not a pattern to rely on.
- **Cliffs.** A small change in rider rating (4.4 to 4.5) or age (29 to 30) can move a prediction by several minutes, because the data contains those steps.
- **Small groups.** Semi-Urban (164 orders in total, 18 in validation), bicycles (68 orders) and orders with 3 other deliveries (361) have little training data.
- **The two models can disagree.** A festival order can get a moderate predicted time and a very high delay chance, because every festival order in training was delayed. The dashboard flags large disagreements.
- **No uncertainty range yet.** The dashboard shows a single predicted number. The typical error is about 3 minutes.

## How the numbers were checked

- **Date-based check:** training on 11 February to 23 March and scoring on 24 March to 6 April changed the error by at most 0.05 minutes (LightGBM: 3.117 vs 3.105 on the random split).
- **Delay detection by thresholding:** flagging an order when the regression prediction exceeds 32 minutes detected delays about as well as the classifier (validation ROC-AUC 0.972 vs 0.975).
- **Risk tiers were revised once.** The first version used average rates and put orders with a 40% delay chance in "Low risk". They were redefined by probability after looking at validation data only. The test tier table was recomputed afterwards, so it is a second look at the test set.
- **Reproducibility:** `python -m src.run_pipeline` retrains both models from the raw CSV and compares its results with the headline figures above. A test suite covers the time parsing, input validation, feature lists, delay labels, risk tiers, the prediction core and the data audit.

## Software

Python 3.12, with the library versions in `requirements.txt`. The saved models load only with compatible versions.

## Author

[@unishpc88](https://github.com/unishpc88)