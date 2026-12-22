import numpy as np
import pytest

from engine.experiment.holdout import hold_back, measured_effect
from engine.experiment.power import detectable_change, sample_size


def test_the_guide_value_from_the_blueprint():
    """A 10% relative change at a 0.31% rate needs roughly 500,000 customers per group."""
    assert sample_size(0.0031, 0.10).control == pytest.approx(500_000, rel=0.1)


def test_simulated_tests_reach_the_promised_power():
    size = sample_size(0.10, 0.15)
    rng = np.random.default_rng(0)
    a = rng.binomial(size.control, 0.10, 4_000) / size.control
    b = rng.binomial(size.treated, 0.115, 4_000) / size.treated
    se = np.sqrt(a * (1 - a) / size.control + b * (1 - b) / size.treated)
    assert np.mean(np.abs(b - a) / se > 1.96) == pytest.approx(0.8, abs=0.03)


def test_detectable_change_is_the_inverse():
    size = sample_size(0.05, 0.2, control_share=0.1)
    assert detectable_change(0.05, size.total, control_share=0.1) == pytest.approx(0.2, rel=0.01)
    assert sample_size(0.05, 0.2, control_share=0.1).total > sample_size(0.05, 0.2).total


def test_impossible_questions_are_refused():
    for bad in [(0, 0.1), (0.5, 1.5), (0.1, 0)]:
        with pytest.raises(ValueError):
            sample_size(*bad)
    with pytest.raises(ValueError):
        detectable_change(0.001, 1)
    with pytest.raises(ValueError):
        hold_back(10, 1.0)


def test_the_control_group_is_random_and_reveals_the_effect():
    held_back = hold_back(200_000, 0.1, seed=4)
    assert held_back.sum() == 20_000
    assert abs(np.flatnonzero(held_back).mean() - 100_000) < 2_000
    value = np.random.default_rng(1).normal(5, 3, 200_000) + 0.2 * ~held_back
    effect = measured_effect(value, held_back)
    assert effect["low"] < 0.2 < effect["high"]
    with pytest.raises(ValueError):
        measured_effect(value[:3], held_back[:3])
