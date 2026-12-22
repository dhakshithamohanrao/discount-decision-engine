"""Rules that must hold for every input Hypothesis can think of."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine.optimize.economics import economics
from engine.optimize.exact import solve_exact
from engine.optimize.lagrangian import solve
from engine.optimize.rules import Rules

LEVELS = [5.0, 10.0, 15.0]


@st.composite
def problems(draw, largest=60):
    n = draw(st.integers(1, largest))
    seed = draw(st.integers(0, 2**32 - 1))
    rng = np.random.default_rng(seed)
    p0 = rng.random(n) * draw(st.sampled_from([0.05, 0.3, 0.9]))
    lift = rng.normal(0.05, 0.1, (n, 3)) * draw(st.sampled_from([0.0, 0.5, 2.0]))
    p = np.clip(np.column_stack([p0, p0[:, None] + lift]), 0, 1)
    if draw(st.booleans()):
        p = np.round(p, 1)  # many ties
    margin = rng.gamma(4, 6, n)
    e = economics(p, margin, LEVELS, draw(st.sampled_from([0.0, 0.05, 1.0])))
    budget = draw(st.floats(0, 200)) if draw(st.booleans()) else float(e.cost.sum())
    contacts = draw(st.none() | st.integers(0, n))
    excluded = rng.random(n) < 0.2
    rules = Rules(budget, contacts, draw(st.sampled_from([0.0, 5.0])), excluded=excluded)
    return e, margin, rules


@settings(max_examples=300, deadline=None)
@given(problems())
def test_every_plan_obeys_every_rule(problem):
    e, margin, rules = problem
    allowed = rules.allowed(margin, LEVELS)
    plan = solve(e, rules.budget_eur, allowed=allowed, max_contacts=rules.max_contacts)
    chosen = np.flatnonzero(plan.level)
    columns = plan.level[chosen] - 1
    spent = e.cost[chosen, columns].sum()
    assert spent <= rules.budget_eur  # never over budget, not even by a cent
    assert plan.cost == pytest.approx(spent)
    assert plan.level.shape == (len(margin),)  # one entry each: never two vouchers
    assert plan.level.min() >= 0 and plan.level.max() <= 3
    if rules.max_contacts is not None:
        assert len(chosen) <= rules.max_contacts
    assert not rules.excluded[chosen].any()
    left = margin[chosen] - np.array(LEVELS)[columns]
    assert (left >= rules.min_margin_after_voucher_eur).all()
    assert (e.profit[chosen, columns] > 0).all()  # nobody is contacted at a loss


@settings(max_examples=60, deadline=None)
@given(problems(largest=25))
def test_the_fast_plan_never_beats_the_exact_one(problem):
    """If it did, one of the two would be breaking a rule."""
    e, margin, rules = problem
    options = {"allowed": rules.allowed(margin, LEVELS), "max_contacts": rules.max_contacts}
    fast, exact = solve(e, rules.budget_eur, **options), solve_exact(e, rules.budget_eur, **options)
    assert exact.cost <= rules.budget_eur + 1e-6
    assert fast.profit <= exact.profit + 1e-6 * (1 + abs(exact.profit))


@settings(max_examples=100, deadline=None)
@given(problems(), st.floats(0, 100))
def test_more_budget_never_costs_much_profit(problem, more):
    e, margin, rules = problem
    allowed = rules.allowed(margin, LEVELS)
    small = solve(e, rules.budget_eur, allowed=allowed)
    large = solve(e, rules.budget_eur + more, allowed=allowed)
    biggest_single = max(np.where(allowed, e.profit, 0).max(), 0)
    assert large.profit >= small.profit - biggest_single - 1e-9
