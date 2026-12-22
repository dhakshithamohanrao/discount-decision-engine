import numpy as np
import pytest

from engine.config import load_yaml
from engine.models.voucher import VoucherModel
from engine.optimize.economics import economics
from engine.optimize.lagrangian import pick
from engine.optimize.planner import Evidence, Planner
from engine.optimize.rules import Rules
from engine.simulate.customers import FEATURES
from engine.simulate.response import make_world

CONFIG = load_yaml("simulator") | {"customers": 30_000, "experiment": 120_000}


def setup(world_name, seed=0):
    world = make_world(world_name, CONFIG, seed)
    e = world.experiment
    model = VoucherModel(CONFIG["models"], groups=4).fit(e.x, e.t, e.y, FEATURES)
    evidence = Evidence(model.out_of_fold, e.t, e.y, e.margin_eur)
    planner = Planner(evidence, CONFIG["levels_eur"], CONFIG["message_cost_eur"])
    return world, planner, model.predict(world.customers.x)


@pytest.fixture(scope="module")
def strong():
    return setup("strong")


def true_profit(world, level):
    e = economics(world.truth, world.customers.margin_eur, CONFIG["levels_eur"], 0.05)
    return float(pick(e.profit, level).sum())


def test_a_good_plan_is_found_in_the_strong_world(strong):
    world, planner, p = strong
    plan = planner.plan(p, world.customers.margin_eur, Rules(5_000))
    assert plan.recommended and 0 < plan.cost <= 5_000
    assert plan.profit.low < plan.profit.value < plan.profit.high
    assert plan.profit.low <= true_profit(world, plan.level) <= plan.profit.high
    likely = next(a for a in plan.alternatives if a.name == "likely buyers")
    assert plan.profit.value > likely.profit.value
    assert [a.name for a in plan.alternatives] == [
        "random", "likely buyers", "everyone", "no voucher"
    ]  # fmt: skip


def test_the_no_effect_world_gives_an_empty_plan():
    for seed in range(3):
        world, planner, p = setup("no_effect", seed)
        plan = planner.plan(p, world.customers.margin_eur, Rules(1e6))
        assert not plan.recommended
        assert plan.level.max() == 0 and plan.cost == 0


def test_ten_percent_are_held_back_and_never_contacted(strong):
    world, planner, p = strong
    plan = planner.plan(p, world.customers.margin_eur, Rules(5_000))
    assert plan.held_back.mean() == pytest.approx(0.1, abs=0.001)
    assert plan.level[plan.held_back].max() == 0


def test_excluded_customers_and_the_contact_limit_are_respected(strong):
    world, planner, p = strong
    excluded = np.arange(len(p)) % 3 == 0
    plan = planner.plan(p, world.customers.margin_eur, Rules(5_000, 500, excluded=excluded))
    assert plan.level[excluded].max() == 0
    assert np.count_nonzero(plan.level) <= 500
    for a in plan.alternatives:
        assert a.contacts <= 500 or not a.within_budget


def test_the_same_input_gives_the_same_plan(strong):
    world, planner, p = strong
    a = planner.plan(p, world.customers.margin_eur, Rules(5_000))
    b = planner.plan(p, world.customers.margin_eur, Rules(5_000))
    assert np.array_equal(a.level, b.level) and a.profit == b.profit


def test_the_profit_estimate_is_right_for_a_fixed_policy(strong):
    """Everyone gets EUR 10: compare the measured gain with the truth for the testers."""
    world, planner, _ = strong
    n = len(world.experiment.t)
    truth = economics(
        world.experiment_truth, world.experiment.margin_eur, CONFIG["levels_eur"], 0.05
    ).profit[:, 1].sum()  # fmt: skip
    found = planner._measure(np.full(n, 2), n)
    assert found.low <= truth <= found.high
