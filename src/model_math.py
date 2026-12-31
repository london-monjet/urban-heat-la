"""Model helpers: scoring, train/test splits, and the models themselves."""

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config

# Every feature, and a second set without the two that come from the same satellite images as the target
FEATURES_ALL = ["impervious", "tree_canopy", "ndvi", "albedo", "elevation", "slope", "dist_coast_km"]
FEATURES_LAND = ["impervious", "tree_canopy", "elevation", "slope", "dist_coast_km"]


def rmse(y_true, y_pred):
    """Typical size of the error"""
    diff = np.asarray(y_true, dtype="float64") - np.asarray(y_pred, dtype="float64")
    return float(np.sqrt(np.mean(diff ** 2)))


def mae(y_true, y_pred):
    diff = np.asarray(y_true, dtype="float64") - np.asarray(y_pred, dtype="float64")
    return float(np.mean(np.abs(diff)))


def r2(y_true, y_pred):
    """1 is perfect, 0 is no better than average, below 0 is worse."""

    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot)


def spatial_splits(groups, n_splits):
    """Train/test splits that keep every map block entirely on one side."""

    groups = np.asarray(groups)
    dummy = np.zeros(len(groups))
    return list(GroupKFold(n_splits=n_splits).split(dummy, groups=groups))


def random_splits(n_rows, n_splits, seed):
    """Ordinary shuffled splits."""

    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(n_rows)))


def make_model(key):
    """Untrained model. Settings are defaults, not tuned on the test blocks."""

    seed = config.RANDOM_SEED
    if key == "baseline":
        return DummyRegressor(strategy="median")
    if key == "linear":
        return make_pipeline(StandardScaler(), LinearRegression())
    if key == "random_forest":
        return RandomForestRegressor(
            n_estimators=config.RF_TREES, min_samples_leaf=10, max_samples=0.5,
            n_jobs=-1, random_state=seed,
        )
    if key == "gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            min_samples_leaf=50, l2_regularization=1.0, random_state=seed,
        )
    raise ValueError(f"Unknown model: {key}")


def cross_validate(X, y, splits, model_key, importance=False):
    """Train on each training part, predict the held-out part, and stitch the predictions together.

    Returns (predictions, fold_number, importance). Each cell is predicted exactly once, by a model
    that never saw it. importance is a Series (or None): how many deg C worse the error gets
    when a feature is shuffled, averaged over the folds. """
    
    preds = np.full(len(y), np.nan)
    fold_of = np.full(len(y), -1)
    imps = []
    rng = np.random.default_rng(config.RANDOM_SEED)

    for k, (train, test) in enumerate(splits):
        model = make_model(model_key)
        model.fit(X.iloc[train], y.iloc[train])
        preds[test] = model.predict(X.iloc[test])
        fold_of[test] = k

        if importance:
            sample = rng.choice(test, size=min(len(test), 20000), replace=False)
            result = permutation_importance(
                model, X.iloc[sample], y.iloc[sample], n_repeats=3,
                scoring="neg_root_mean_squared_error", random_state=config.RANDOM_SEED,
            )
            imps.append(result.importances_mean)

    imp = None
    if importance:
        import pandas as pd
        imp = pd.Series(np.mean(imps, axis=0), index=X.columns)
    return preds, fold_of, imp