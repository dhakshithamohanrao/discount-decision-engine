import time

import numpy as np
import pytest

from engine.config import load_yaml
from engine.optimize.economics import economics, realized_profit
from engine.optimize.exact import solve_exact
from engine.optimize.lagrangian import solve
from engine.optimize.rules import Rules
from engine.simulate.response import make_world

LEVELS = [5.0, 10.0, 15.0]


@pytest.fixture(scope="module")
def shop():
    config = load_yaml("simulator") | {"customers": 100_000, "experiment": 1_000}
    world = make_world("strong", config)
    return world, economics(world.truth, world.customers.margin_eur, LEVELS, 0.05)


def test_the_example_from_the_blueprint():
    """100,000 vouchers of EUR 5, 3,000 buyers, 2,000 of them anyway: EUR 15,000 for 1,000 sales."""
    n = 100_000
    e = economics(np.tile([0.02, 0.03], (n, 1)), np.full(n, 20.0), [5.0], 0.0)
    assert e.cost.sum() == pytest.approx(15_000)
    assert e.extra_margin.sum() / 20 == pytest.approx(1_000)
    assert solve(e, 1e9).profit == pytest.approx(20_000 - 15_000)
    cheap = economics(np.tile([0.02, 0.03], (n, 1)), np.full(n, 14.0), [5.0], 0.0)
    assert solve(cheap, 1e9).contacts == 0  # EUR 14 margin does not pay EUR 15 per extra sale


def test_the_fast_solver_is_within_one_percent_of_the_exact_one(shop):
    _, e = shop
    rng = np.random.default_rng(0)
    for budget in (100, 400, 1_000):
        rows = rng.choice(len(e.cost), 2_000, replace=False)
        sample = type(e)(e.extra_margin[rows], e.cost[rows])
        fast, exact = solve(sample, budget), solve_exact(sample, budget)
        assert fast.profit >= 0.99 * exact.profit
        limited = {"max_contacts": 60}
        fast, exact = solve(sample, budget, **limited), solve_exact(sample, budget, **limited)
        assert fast.profit >= 0.99 * exact.profit


def test_zero_effect_and_zero_budget_give_an_empty_plan(shop):
    world, e = shop
    same = np.repeat(world.truth[:, :1], 4, axis=1)
    nothing = solve(economics(same, world.customers.margin_eur, LEVELS, 0.05), 1e6)
    assert nothing.contacts == 0 and nothing.cost == 0
    assert solve(e, 0.0).contacts == 0


def test_sleeping_dogs_are_never_contacted(shop):
    world, e = shop
    plan = solve(e, 1e9)
    assert (plan.level[world.customers.annoyed] == 0).all()


def test_the_budget_price_falls_as_the_budget_grows(shop):
    _, e = shop
    prices = [solve(e, b).budget_price for b in (1_000, 10_000, 30_000, 1e6)]
    assert prices == sorted(prices, reverse=True)
    assert prices[-1] == 0


def test_100_000_customers_are_optimized_in_seconds(shop):
    _, e = shop
    start = time.perf_counter()
    solve(e, 20_000)
    assert time.perf_counter() - start < 10


def test_rules_reject_nonsense():
    with pytest.raises(ValueError):
        Rules(-1)
    with pytest.raises(ValueError):
        Rules(float("nan"))
    with pytest.raises(ValueError):
        Rules(1, max_contacts=-1)
    with pytest.raises(ValueError):
        economics(np.ones((2, 2)), np.ones(2), LEVELS, 0)


def test_realized_profit_counts_margin_voucher_and_message():
    y, t = np.array([1, 1, 0, 0]), np.array([0, 2, 2, 0])
    result = realized_profit(y, t, np.full(4, 30.0), LEVELS, 0.5)
    assert result.tolist() == [30.0, 19.5, -0.5, 0.0]
