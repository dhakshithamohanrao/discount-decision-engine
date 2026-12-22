import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from engine.data.lake import Table
from engine.data.randomization import auc_interval, randomization_test


def _table(rng, n, shift):
    x = rng.normal(size=(n, 3)).astype(np.float32)
    t = (rng.random(n) < 1 / (1 + np.exp(-shift * x[:, 0]))).astype(np.int8)
    return Table(x, t, {}, np.arange(n))


def test_auc_matches_scikit_learn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    score = np.round(rng.normal(size=2000) + 0.3 * y, 1)  # rounded, so there are ties
    auc, low, high = auc_interval(y, score)
    assert auc == pytest.approx(roc_auc_score(y, score))
    assert low < auc < high


def test_a_fair_coin_passes_and_a_biased_one_is_found():
    rng = np.random.default_rng(1)
    names = ["a", "b", "c"]
    fair = randomization_test(_table(rng, 20_000, 0), _table(rng, 20_000, 0), names)
    biased = randomization_test(_table(rng, 20_000, 0.5), _table(rng, 20_000, 0.5), names)
    assert fair["auc_low"] < 0.505
    assert biased["auc_low"] > 0.55
    assert biased["largest_difference"][0] == "a"
