import numpy as np
import pytest
from sklift.metrics import qini_auc_score, uplift_auc_score

from engine.evaluate.bootstrap import bootstrap_mean, event_weights, interval
from engine.evaluate.calibration import effect_by_group, share_inside_interval
from engine.evaluate.uplift import (
    Events,
    RankedGroups,
    auuc_score,
    best_gains,
    budget_curve,
    qini_score,
    rank_position,
)


def experiment(n=200_000, seed=0, treated_share=0.85):
    """Customers with a known effect: it grows with x, and x says nothing about the control."""
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    t = (rng.random(n) < treated_share).astype(np.int8)
    effect = 0.08 * x**2
    y = (rng.random(n) < 0.05 + t * effect).astype(np.int8)
    return x, t, y, effect


@pytest.mark.parametrize("ties", [False, True])
def test_qini_and_auuc_match_scikit_uplift(ties):
    x, t, y, _ = experiment(20_000)
    score = np.round(x, 1) if ties else x
    assert qini_score(y, score, t) == pytest.approx(qini_auc_score(y, score, t), rel=1e-9)
    assert auuc_score(y, score, t) == pytest.approx(uplift_auc_score(y, score, t), rel=1e-9)


def test_a_random_ranking_captures_as_much_effect_as_customers():
    x, t, y, _ = experiment(1_000_000)
    curve = budget_curve(rank_position(np.random.default_rng(5).random(len(x))), Events.of(y, t))
    assert curve.extra_kept_at_customers(0.2) == pytest.approx(0.2, abs=0.03)
    assert curve.extra_kept_at_spend(0.5) == pytest.approx(0.5, abs=0.03)


def test_the_true_effect_captures_what_theory_says():
    x, t, y, effect = experiment(1_000_000)
    curve = budget_curve(rank_position(effect), Events.of(y, t))
    assert curve.extra_kept_at_customers(0.2) == pytest.approx(1 - 0.8**3, abs=0.03)
    assert curve.extra[-1] == pytest.approx(effect.mean(), abs=0.002)


def test_ranking_by_file_order_gives_a_constant_score_no_advantage():
    x, t, y, _ = experiment(400_000)
    best_first = np.argsort(-x)
    y, t = y[best_first], t[best_first]
    curve = budget_curve(rank_position(np.zeros(len(y))), Events.of(y, t))
    assert curve.extra_kept_at_customers(0.2) == pytest.approx(0.2, abs=0.05)


def test_bootstrap_interval_covers_the_truth_about_95_percent_of_the_time():
    hits = 0
    for seed in range(100):
        _, t, y, effect = experiment(4_000, seed=seed, treated_share=0.5)
        events = Events.of(y, t)
        place = np.zeros(len(y), dtype=np.float32)
        samples = [
            budget_curve(place, events, w).extra[-1] for w in event_weights(events, 200, seed)
        ]
        low, high = interval(samples)
        hits += low <= effect.mean() <= high
    assert 88 <= hits <= 100


def test_bootstrap_mean_has_the_textbook_width():
    values = np.random.default_rng(0).normal(3, 2, 50_000)
    samples = bootstrap_mean(values, 300, chunk=20_000)
    assert samples.mean() == pytest.approx(3, abs=0.03)
    assert samples.std() == pytest.approx(2 / np.sqrt(50_000), rel=0.15)


def test_calibration_groups_accept_the_truth_and_reject_a_wrong_scale():
    _, t, y, effect = experiment(1_000_000)
    assert share_inside_interval(effect_by_group(effect, y, t)) >= 0.8
    assert share_inside_interval(effect_by_group(effect * 3, y, t)) <= 0.3


def test_grouped_scores_match_the_exact_ones():
    x, t, y, _ = experiment(300_000)
    groups = RankedGroups.of(rank_position(x), y, t)
    qini, auuc = (g / b for g, b in zip(groups.gains(), best_gains(y, t), strict=True))
    assert qini == pytest.approx(qini_score(y, x, t), rel=0.01)
    assert auuc == pytest.approx(auuc_score(y, x, t), rel=0.01)


def test_propensity_weights_remove_a_known_imbalance():
    """Treatment depends on x, and x also drives purchases. Only weighting finds the truth."""
    rng = np.random.default_rng(3)
    n = 1_000_000
    x = rng.random(n)
    e = 0.3 + 0.4 * x
    t = (rng.random(n) < e).astype(np.int8)
    y = (rng.random(n) < 0.05 + 0.1 * x + 0.02 * t).astype(np.int8)
    place = rank_position(rng.random(n))
    plain = budget_curve(place, Events.of(y, t)).extra[-1]
    weighted = budget_curve(place, Events.of(y, t, e)).extra[-1]
    assert plain > 0.03
    assert weighted == pytest.approx(0.02, abs=0.002)
