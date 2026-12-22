"""Fast solver: put a price on budget.

Every euro of budget costs 1 + lambda euros. Each customer takes the level with the highest
v - (1 + lambda) c, or nothing if all are negative. A higher lambda means less spending, so a
simple search finds the lambda that just uses the budget. Each step looks at every customer once,
which is why this scales to millions.

At the final lambda a little budget is left, because customers cannot be split. It goes to the
customers who would be next, best return first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.optimize.economics import Economics


@dataclass
class Solution:
    level: np.ndarray  # 0 = nothing, 1.. = voucher level
    budget_price: float  # lambda: profit gained by one more euro of budget
    cost: float
    profit: float

    @property
    def contacts(self) -> int:
        return int(np.count_nonzero(self.level))


def _choose(
    value: np.ndarray, cost: np.ndarray, price: float, max_contacts: int | None
) -> np.ndarray:
    """Best level per customer at this budget price. value is minus infinity where forbidden."""
    score = value - (1 + price) * cost
    best = score.argmax(axis=1)
    gain = score[np.arange(len(score)), best]
    level = np.where(gain > 0, best + 1, 0)
    if max_contacts is not None and np.count_nonzero(level) > max_contacts:
        keep = np.argsort(-np.where(level > 0, gain, 0), kind="stable")[:max_contacts]
        limited = np.zeros_like(level)
        limited[keep] = level[keep]
        level = limited
    return level


def _pick(table: np.ndarray, level: np.ndarray) -> np.ndarray:
    """The chosen column per customer, and 0 for customers who get nothing."""
    padded = table[np.arange(len(level)), np.maximum(level - 1, 0)]
    return np.where(level > 0, padded, 0.0)


def solve(
    e: Economics,
    budget: float,
    *,
    allowed: np.ndarray | None = None,
    max_contacts: int | None = None,
    steps: int = 60,
) -> Solution:
    n = len(e.cost)
    if n == 0:
        return Solution(np.zeros(0, dtype=np.int64), 0.0, 0.0, 0.0)
    value = e.extra_margin if allowed is None else np.where(allowed, e.extra_margin, -np.inf)

    def at(price: float) -> tuple[np.ndarray, float]:
        level = _choose(value, e.cost, price, max_contacts)
        return level, float(_pick(e.cost, level).sum())

    level, cost = at(0.0)
    price = 0.0
    if cost > budget:
        low, high = 0.0, 1.0
        rich = level
        level, cost = at(high)
        while cost > budget:
            low, rich = high, level
            high *= 4
            if high > 1e9:  # nothing affordable at any price
                level, cost = np.zeros(n, dtype=np.int64), 0.0
                break
            level, cost = at(high)
        for _ in range(steps):
            middle = (low + high) / 2
            trial, trial_cost = at(middle)
            if trial_cost > budget:
                low, rich = middle, trial
            else:
                high, level, cost = middle, trial, trial_cost
            if high - low < 1e-9 * (1 + high):
                break
        price = high
        level = _fill(e, level, rich, budget, max_contacts)
    level = _never_over(e, level, budget)
    cost = float(_pick(e.cost, level).sum())
    return Solution(level, price, cost, float(_pick(e.profit, level).sum()))


def _fill(
    e: Economics, level: np.ndarray, rich: np.ndarray, budget: float, max_contacts: int | None
) -> np.ndarray:
    """Spend what is left on changes from the affordable plan towards the one just too dear."""
    level = level.copy()
    rows = np.flatnonzero(rich != level)
    extra_cost = _pick(e.cost, rich)[rows] - _pick(e.cost, level)[rows]
    extra_profit = _pick(e.profit, rich)[rows] - _pick(e.profit, level)[rows]
    useful = extra_profit > 0
    rows, extra_cost, extra_profit = rows[useful], extra_cost[useful], extra_profit[useful]
    order = np.argsort(-extra_profit / np.maximum(extra_cost, 1e-12), kind="stable")
    left = budget - float(_pick(e.cost, level).sum())
    contacts = int(np.count_nonzero(level))
    for i in order:
        row = rows[i]
        new_contact = level[row] == 0
        if extra_cost[i] > left:
            continue
        if new_contact and max_contacts is not None and contacts >= max_contacts:
            continue
        level[row] = rich[row]
        left -= extra_cost[i]
        contacts += int(new_contact)
    return level


def _never_over(e: Economics, level: np.ndarray, budget: float) -> np.ndarray:
    """Guard against rounding: drop the weakest customers if the sum is above the budget."""
    while (total := float(_pick(e.cost, level).sum())) > budget and np.any(level):
        cost, profit = _pick(e.cost, level), _pick(e.profit, level)
        ratio = np.where(level > 0, profit / np.maximum(cost, 1e-12), np.inf)
        order = np.argsort(ratio)
        drop = int(np.searchsorted(np.cumsum(cost[order]), total - budget)) + 1
        level = level.copy()
        level[order[:drop]] = 0
    return level
