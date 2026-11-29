"""Small, explicit hyperparameter searches for DeliveryGuard.

Every search fits on the training rows and scores on the validation rows.
The test set is never used here.
"""

import itertools
import time

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from src.preprocessing import RANDOM_STATE, build_preprocessor

LIGHTGBM_FIXED = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                      n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
LIGHTGBM_GRID = {
    "n_estimators": [200, 400, 600],
    "learning_rate": [0.03, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "min_child_samples": [20, 50],
}

XGBOOST_FIXED = dict(subsample=0.8, colsample_bytree=0.8,
                     n_jobs=-1, random_state=RANDOM_STATE)
XGBOOST_GRID = {
    "n_estimators": [200, 400, 600],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [3, 5, 7],
}


def grid_search(model_class, fixed_params, grid, X_train, y_train, X_val, y_val):
    """Try every combination in `grid`; return a table sorted by validation MAE.

    The preprocessor is fitted once, on training rows only, and reused for every
    combination. That gives the same result as refitting it each time and saves time.
    """
    prep = build_preprocessor()
    X_tr = prep.fit_transform(X_train)
    X_va = prep.transform(X_val)

    names = list(grid)
    rows = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(names, values))
        start = time.time()
        model = model_class(**fixed_params, **params)
        model.fit(X_tr, y_train)
        train_mae = mean_absolute_error(y_train, model.predict(X_tr))
        val_mae = mean_absolute_error(y_val, model.predict(X_va))
        rows.append({**params,
                     "train_MAE": round(train_mae, 3),
                     "val_MAE": round(val_mae, 3),
                     "gap": round(val_mae - train_mae, 3),
                     "seconds": round(time.time() - start, 1),
                     "params": params})
    print(f"{model_class.__name__}: tried {len(rows)} combinations")
    return pd.DataFrame(rows).sort_values("val_MAE").reset_index(drop=True)