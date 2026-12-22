"""The profit-trained loss: exact gradient, a known ratio is found, shuffled labels gain nothing."""

import numpy as np
import pytest

from engine.models.profit_learner import ProfitLearner, derivatives, loss, sigmoid

SETTINGS = {
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_data_in_leaf": 200,
    "lambda_l2": 1.0,
    "rounds": 60,
}


def test_the_gradient_matches_a_numerical_gradient():
    rng = np.random.default_rng(0)
    n = 200
    s, reward = rng.normal(0, 2, n), rng.random(n)
    cost, w = rng.random(n), rng.choice([-1.4, 1.0], n)
    exact, curvature = derivatives(s, reward, cost, w)
    h = 1e-5
    for i in range(n):
        up, down = s.copy(), s.copy()
        up[i] += h
        down[i] -= h
        slope = (loss(up, reward, cost, w) - loss(down, reward, cost, w)) / (2 * h)
        assert slope == pytest.approx(exact[i], abs=1e-7)
        bend = derivatives(up, reward, cost, w)[0][i] - derivatives(down, reward, cost, w)[0][i]
        assert abs(bend / (2 * h)) == pytest.approx(curvature[i], abs=1e-7)


def test_the_loss_is_smallest_at_the_true_ratio():
    """1,000 of 10,000 treated and 600 of 10,000 control customers buy: ratio 0.4."""
    reward = np.r_[np.ones(1000), np.ones(600)]
    cost = np.r_[np.ones(1000), np.zeros(600)]
    w = np.r_[np.ones(1000), -np.ones(600)] / 10_000
    s = np.linspace(-4, 4, 8001)
    best = s[np.argmin([loss(np.full(1600, v), reward, cost, w) for v in s])]
    assert sigmoid(np.array(best)) == pytest.approx(0.4, abs=0.001)


def randomized_test(n, seed, shuffle=False):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 4)).astype(np.float32)
    t = rng.integers(0, 3, n)
    p0 = 0.1 + 0.1 * x[:, 1]
    p = np.column_stack([p0, p0 + 0.15 * x[:, 0], p0 + 0.15 * x[:, 0] + 0.1 * x[:, 2]])
    y = (rng.random(n) < p[np.arange(n), t]).astype(np.int8)
    if shuffle:
        t = rng.permutation(t)
    cost1, cost2 = 5 * p[:, 1], 10 * p[:, 2]
    true = np.column_stack([5 * (p[:, 1] - p0) / cost1, 5 * (p[:, 2] - p[:, 1]) / (cost2 - cost1)])
    return x, t, y, true


def test_a_known_effect_per_euro_is_recovered_for_every_step():
    x, t, y, _ = randomized_test(200_000, 0)
    fresh, _, _, true = randomized_test(20_000, 1)
    found = ProfitLearner(SETTINGS, [5.0, 10.0]).fit(x, t, y, list("abcd")).predict(fresh)
    for step in range(2):
        assert np.corrcoef(found[:, step], true[:, step])[0, 1] > 0.85
        assert found[:, step].mean() == pytest.approx(true[:, step].mean(), abs=0.05)


def test_shuffled_treatment_labels_give_no_gain():
    x, t, y, _ = randomized_test(200_000, 0, shuffle=True)
    fresh, _, _, true = randomized_test(20_000, 1)
    found = ProfitLearner(SETTINGS, [5.0, 10.0]).fit(x, t, y, list("abcd")).predict(fresh)
    assert found[:, 0].mean() < 0.06
    assert found[:, 0].mean() < true[:, 0].mean() / 4
