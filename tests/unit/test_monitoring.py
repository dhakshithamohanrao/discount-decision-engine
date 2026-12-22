"""A shifted dataset raises the alarm, an unchanged one does not, and broken promises show."""

import numpy as np
import pytest

from engine.monitor.drift import check, check_promise, feature_index, stability_index
from engine.optimize.planner import Estimate

NAMES = ["basket", "orders"]


def customers(seed, n=20_000):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.gamma(4, 15, n), rng.poisson(3, n)])


def levels(seed, p, n=20_000):
    return np.random.default_rng(seed).choice(4, n, p=p)


def test_equal_shares_have_index_zero():
    assert stability_index(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0
    assert stability_index(np.array([0.5, 0.5]), np.array([0.9, 0.1])) > 0.25


def test_new_customers_from_the_same_shop_raise_no_alert():
    mix = [0.7, 0.2, 0.07, 0.03]
    report = check(customers(0), customers(1), NAMES, levels(0, mix), levels(1, mix), 3)
    assert report.ok
    assert max(report.features.values()) < 0.01


def test_a_shifted_dataset_raises_the_alert():
    shifted = customers(1)
    shifted[:, 0] *= 1.5
    mix = [0.7, 0.2, 0.07, 0.03]
    report = check(customers(0), shifted, NAMES, levels(0, mix), levels(1, mix), 3)
    assert not report.ok
    assert len(report.alerts) == 1 and report.alerts[0].startswith("basket")


def test_a_different_voucher_mix_raises_the_alert():
    x = customers(0)
    before, now = levels(0, [0.7, 0.2, 0.07, 0.03]), levels(1, [0.3, 0.2, 0.2, 0.3])
    assert check(x, x, NAMES, before, now, 3).alerts == [
        a for a in check(x, x, NAMES, before, now, 3).alerts if a.startswith("the voucher mix")
    ]
    assert not check(x, x, NAMES, before, now, 3).ok


def test_a_constant_feature_does_not_break_the_check():
    assert feature_index(np.ones(1000), np.ones(1000)) == pytest.approx(0)


def test_a_broken_promise_is_reported():
    rng = np.random.default_rng(0)
    held_back = rng.random(50_000) < 0.2
    profit = rng.normal(2.0, 5, 50_000) + 0.5 * ~held_back
    promise = 0.5 * (~held_back).sum()
    fair = check_promise(Estimate(promise, promise * 0.8, promise * 1.2), profit, held_back)
    wild = check_promise(Estimate(5 * promise, 4 * promise, 6 * promise), profit, held_back)
    assert fair["kept"] and not wild["kept"]
