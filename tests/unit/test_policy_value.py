import numpy as np
import pytest

from engine.evaluate.policy_value import gain_over_nobody, group_shares, policy_value


def test_ipw_recovers_the_value_of_a_policy_with_three_treatments():
    rng = np.random.default_rng(0)
    n = 300_000
    x = rng.random(n)
    t = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    truth = np.column_stack([np.full(n, 1.0), 1 + x, 2 - x])  # best choice depends on x
    value = truth[np.arange(n), t] + rng.normal(0, 0.5, n)
    policy = np.where(x > 0.5, 1, 2)
    shares = group_shares(t, 3)
    result = policy_value(policy, t, value, shares, repeats=100)
    assert result["value"] == pytest.approx(1.75, abs=0.03)
    assert result["low"] < 1.75 < result["high"]
    gain = gain_over_nobody(policy, t, value, shares, repeats=100)
    assert gain["low"] < 0.75 < gain["high"]


def test_sending_nothing_gains_exactly_nothing():
    t = np.array([0, 1, 0, 1])
    gain = gain_over_nobody(np.zeros(4, int), t, np.ones(4), np.array([0.5, 0.5]), repeats=20)
    assert gain == {"value": 0.0, "low": 0.0, "high": 0.0}
