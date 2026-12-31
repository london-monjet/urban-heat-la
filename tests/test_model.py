import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsRegressor

from model_math import (
    FEATURES_ALL, FEATURES_LAND, cross_validate, make_model, mae, r2, random_splits, rmse, spatial_splits,
)


def test_rmse():
    # errors are 1, 1, 4 -> squares 1, 1, 16 -> mean 6 -> sqrt(6)
    assert rmse([0, 0, 0], [1, -1, 4]) == pytest.approx(np.sqrt(6))


def test_mae():
    assert mae([0, 0, 0], [1, -1, 4]) == pytest.approx(2.0)


def test_average_scores():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    assert r2(y, np.full(4, y.mean())) == pytest.approx(0.0)


def test_perfect_predictions():
    y = np.array([1.0, 5.0, 9.0])
    assert r2(y, y) == pytest.approx(1.0)


def test_block_overlap():
    groups = np.repeat(np.arange(20), 7)       # 20 blocks of 7 cells
    for train, test in spatial_splits(groups, 5):
        assert set(groups[train]).isdisjoint(set(groups[test]))


def test_cell_coverage():
    groups = np.repeat(np.arange(20), 7)
    tested = np.concatenate([test for _, test in spatial_splits(groups, 5)])
    assert sorted(tested) == list(range(len(groups)))


def test_random_splits():
    a = random_splits(50, 5, seed=1)
    b = random_splits(50, 5, seed=1)
    assert all((x[1] == y[1]).all() for x, y in zip(a, b))


def _smooth_field(n=40, block=10):
    """A smooth map: nearby cells look alike. Returns coordinates, target, and block labels."""

    xs, ys = np.meshgrid(np.arange(n), np.arange(n))
    x, y = xs.ravel(), ys.ravel()
    target = np.sin(x / 5.0) + np.cos(y / 5.0)
    blocks = (x // block) * 100 + (y // block)
    return pd.DataFrame({"x": x, "y": y}), pd.Series(target), blocks


def test_random_splits_smooth():
    X, y, blocks = _smooth_field()

    def score(splits):
        preds = np.full(len(y), np.nan)
        for train, test in splits:
            m = KNeighborsRegressor(n_neighbors=1).fit(X.iloc[train], y.iloc[train])
            preds[test] = m.predict(X.iloc[test])
        return r2(y, preds)

    random_score = score(random_splits(len(y), 5, seed=0))
    spatial_score = score(spatial_splits(blocks, 5))
    assert random_score > 0.95
    assert spatial_score < random_score - 0.1


def test_cross_validate():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)})
    y = pd.Series(3.0 * X["signal"] + rng.normal(scale=0.1, size=n))
    groups = np.repeat(np.arange(30), 20)
    preds, folds, imp = cross_validate(X, y, spatial_splits(groups, 5), "gradient_boosting", importance=True)
    assert not np.isnan(preds).any()
    assert (folds >= 0).all()
    assert imp["signal"] > imp["noise"]
    assert r2(y, preds) > 0.9


def test_baseline():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=200)})
    y = pd.Series(rng.normal(loc=30, scale=3, size=200))
    preds, _, _ = cross_validate(X, y, spatial_splits(np.repeat(np.arange(20), 10), 5), "baseline")
    assert r2(y, preds) <= 0.01


def test_unknown_model():
    with pytest.raises(ValueError):
        make_model("magic")


def test_feature_sets():
    assert set(FEATURES_LAND) < set(FEATURES_ALL)
    assert set(FEATURES_ALL) - set(FEATURES_LAND) == {"ndvi", "albedo"}