"""From customers and rules to a plan a manager can judge.

The profit of a plan is never the model's own promise. The same decision rule is applied to the
people of the randomized test, where we know what happened with and without a voucher, and the
result is scaled to the number of customers in the plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from engine.experiment.holdout import hold_back
from engine.optimize.economics import Economics, economics, from_ratios, realized_profit
from engine.optimize.lagrangian import Solution, choose, pick, solve
from engine.optimize.rules import Rules

Z = 1.96  # for 95% intervals


@dataclass
class Estimate:
    value: float
    low: float
    high: float

    @classmethod
    def total(cls, per_customer: np.ndarray, customers: int) -> Estimate:
        """Mean and 95% interval of one number per tester, scaled to the plan's customers."""
        mean = float(per_customer.mean())
        margin = Z * float(per_customer.std(ddof=1)) / np.sqrt(len(per_customer))
        return cls(mean * customers, (mean - margin) * customers, (mean + margin) * customers)


@dataclass
class Evidence:
    """The randomized test, with predictions from models that never saw each tester."""

    probabilities: np.ndarray
    t: np.ndarray
    y: np.ndarray
    margin_eur: np.ndarray
    euro_ratio: np.ndarray | None = None  # set when a profit-trained model makes the choice

    def gain_scores(self, level: np.ndarray, levels_eur: list[float], message: float) -> np.ndarray:
        """Profit of a policy minus profit of sending nothing, per tester (doubly robust).

        Start from the model's guess. If the tester really received the chosen level, correct
        the guess by what happened, weighted by one over the chance of receiving it.
        """
        shares = np.bincount(self.t, minlength=self.probabilities.shape[1]) / len(self.t)
        vouchers = np.r_[0.0, levels_eur]
        guess = self.probabilities * (self.margin_eur[:, None] - vouchers)
        guess[:, 1:] -= message
        happened = realized_profit(self.y, self.t, self.margin_eur, levels_eur, message)
        everyone = np.arange(len(self.t))

        def value(policy: np.ndarray) -> np.ndarray:
            expected = guess[everyone, policy]
            return expected + (self.t == policy) / shares[policy] * (happened - expected)

        return value(level) - value(np.zeros_like(level))

    def spend_scores(
        self, level: np.ndarray, levels_eur: list[float], message: float
    ) -> np.ndarray:
        """Voucher and message cost of a policy, per tester."""
        shares = np.bincount(self.t, minlength=self.probabilities.shape[1]) / len(self.t)
        voucher = np.r_[0.0, levels_eur][level]
        expected = self.probabilities[np.arange(len(self.t)), level]
        buys = expected + (self.t == level) / shares[level] * (self.y - expected)
        return np.where(level > 0, voucher * buys + message, 0.0)


@dataclass
class Alternative:
    name: str
    contacts: int
    cost: float
    profit: Estimate
    within_budget: bool


@dataclass
class Plan:
    level: np.ndarray  # per customer: 0 = nothing, 1.. = voucher level
    held_back: np.ndarray  # True = random control group, never contacted
    recommended: bool  # False = the evidence does not show a profit, so nothing is sent
    reason: str
    cost: float
    profit: Estimate
    budget_price: float
    solution: Solution = field(repr=False)
    alternatives: list[Alternative] = field(default_factory=list)


class Planner:
    def __init__(self, evidence: Evidence, levels_eur: list[float], message_cost: float) -> None:
        self.evidence = evidence
        self.levels_eur = [float(v) for v in levels_eur]
        self.message_cost = float(message_cost)
        self._tests = economics(
            evidence.probabilities, evidence.margin_eur, self.levels_eur, self.message_cost
        )
        if evidence.euro_ratio is not None:
            self._tests = from_ratios(self._tests, evidence.euro_ratio)

    def economics(
        self,
        probabilities: np.ndarray,
        margin_eur: np.ndarray,
        euro_ratio: np.ndarray | None = None,
    ) -> Economics:
        if (euro_ratio is None) != (self.evidence.euro_ratio is None):
            raise ValueError("customers and testers need predictions from the same kind of model")
        e = economics(probabilities, margin_eur, self.levels_eur, self.message_cost)
        return e if euro_ratio is None else from_ratios(e, euro_ratio)

    def plan(
        self,
        probabilities: np.ndarray,
        margin_eur: np.ndarray,
        rules: Rules,
        *,
        euro_ratio: np.ndarray | None = None,
        control_share: float = 0.1,
        seed: int = 0,
        compare: bool = True,
    ) -> Plan:
        n = len(margin_eur)
        held_back = hold_back(n, control_share, seed)
        allowed = rules.allowed(margin_eur, self.levels_eur) & ~held_back[:, None]
        e = self.economics(probabilities, margin_eur, euro_ratio)
        found = solve(e, rules.budget_eur, allowed=allowed, max_contacts=rules.max_contacts)
        reachable = n - int(held_back.sum()) - self._excluded(rules, held_back)
        profit = self._measure(self._same_rule(e, found, rules), reachable)
        plan = Plan(
            level=found.level,
            held_back=held_back,
            recommended=True,
            reason="The test shows a profit for this plan.",
            cost=found.cost,
            profit=profit,
            budget_price=found.budget_price,
            solution=found,
        )
        if found.contacts == 0:
            plan.recommended = False
            plan.reason = "No customer is worth a voucher under these rules."
            plan.profit = Estimate(0.0, 0.0, 0.0)
        elif profit.low <= 0:
            plan.recommended = False
            plan.reason = (
                "The test shows a loss for this plan. Send nothing."
                if profit.high < 0
                else "The test does not prove a profit, because the 95% interval includes zero. "
                "Send nothing, or run a larger test."
            )
            plan.level = np.zeros_like(found.level)
            plan.cost = 0.0
        if compare:
            plan.alternatives = self._alternatives(e, probabilities, allowed, rules, reachable)
        return plan

    @staticmethod
    def _excluded(rules: Rules, held_back: np.ndarray) -> int:
        if rules.excluded is None:
            return 0
        return int((np.asarray(rules.excluded, dtype=bool) & ~held_back).sum())

    def _same_rule(self, e: Economics, found: Solution, rules: Rules) -> np.ndarray:
        """Apply the plan's decision rule to the testers: same budget price, same threshold."""
        allowed = replace(rules, excluded=None).allowed(self.evidence.margin_eur, self.levels_eur)
        value = np.where(allowed, self._tests.extra_margin, -np.inf)
        level = choose(value, self._tests.cost, found.budget_price, None)
        if rules.max_contacts is not None and found.contacts:
            price = 1 + found.budget_price
            weakest = (pick(e.extra_margin, found.level) - price * pick(e.cost, found.level))[
                found.level > 0
            ].min()
            gain = pick(self._tests.extra_margin, level) - price * pick(self._tests.cost, level)
            if found.contacts >= rules.max_contacts:
                level = np.where(gain >= weakest, level, 0)
        return level

    def _measure(self, tester_level: np.ndarray, customers: int) -> Estimate:
        scores = self.evidence.gain_scores(tester_level, self.levels_eur, self.message_cost)
        return Estimate.total(scores, customers)

    def best_single_level(self, vouchers_eur: tuple[float, ...] | None = None) -> int:
        """The voucher that earns most when everyone gets the same one."""
        n = len(self.evidence.t)
        options = [
            j + 1
            for j, v in enumerate(self.levels_eur)
            if vouchers_eur is None or v in vouchers_eur
        ]
        return max(options, key=lambda level: self._measure(np.full(n, level), 1).value)

    def _alternatives(
        self,
        e: Economics,
        probabilities: np.ndarray,
        allowed: np.ndarray,
        rules: Rules,
        reachable: int,
    ) -> list[Alternative]:
        """The four baselines. Where one voucher value is needed, they use the best single one."""
        single = self.best_single_level(rules.vouchers_eur)
        result = []
        for name, score, tester_score in (
            ("random", None, None),
            ("likely buyers", probabilities[:, 0], self.evidence.probabilities[:, 0]),
        ):
            level = fill_in_order(e, score, single, allowed, rules)
            share = np.count_nonzero(level) / max(reachable, 1)
            if tester_score is None:
                tester_score = np.random.default_rng(1).random(len(self.evidence.t))
            cut = np.quantile(tester_score, 1 - min(share, 1.0)) if share > 0 else np.inf
            tester_level = np.where(tester_score >= cut, single, 0)
            cost = float(pick(e.cost, level).sum())
            profit = self._measure(tester_level, reachable)
            result.append(Alternative(name, int(np.count_nonzero(level)), cost, profit, True))
        level = np.where(allowed[:, single - 1], single, 0)
        cost = float(pick(e.cost, level).sum())
        testers = np.full(len(self.evidence.t), single)
        contacts = int(np.count_nonzero(level))
        inside = cost <= rules.budget_eur and (
            rules.max_contacts is None or contacts <= rules.max_contacts
        )
        result.append(
            Alternative("everyone", contacts, cost, self._measure(testers, reachable), inside)
        )
        result.append(Alternative("no voucher", 0, 0.0, Estimate(0.0, 0.0, 0.0), True))
        return result


def fill_in_order(
    e: Economics,
    score: np.ndarray | None,
    level: int,
    allowed: np.ndarray,
    rules: Rules,
    seed: int = 1,
) -> np.ndarray:
    """Give one voucher value to customers in order of a score until the budget is used."""
    n = len(e.cost)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n) if score is None else np.argsort(-score, kind="stable")
    order = order[allowed[order, level - 1]]
    if rules.max_contacts is not None:
        order = order[: rules.max_contacts]
    spent = np.cumsum(e.cost[order, level - 1])
    chosen = order[: int(np.searchsorted(spent, rules.budget_eur, side="right"))]
    result = np.zeros(n, dtype=np.int64)
    result[chosen] = level
    return result
