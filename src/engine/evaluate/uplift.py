"""Ranking quality: Qini, AUUC, and how much of the extra sales a budget keeps.

Nobody sees the same customer with and without a voucher. Everything here therefore compares
treated and control customers that the model ranks alike, in a randomized experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID = 1000  # curves are measured at 1,000 equally spaced shares of customers


def order_by(score: np.ndarray, seed: int = 0) -> np.ndarray:
    """Best customers first. Ties are broken at random, so file order never helps a model."""
    shuffle = np.random.default_rng(seed).permutation(len(score))
    return shuffle[np.argsort(-score[shuffle], kind="stable")]


def rank_position(score: np.ndarray, seed: int = 0) -> np.ndarray:
    """Each customer's place in the ranking, from 0 (first) to almost 1 (last)."""
    position = np.empty(len(score), dtype=np.float32)
    position[order_by(score, seed)] = np.arange(len(score), dtype=np.float32) / len(score)
    return position


def _cumulative(y: np.ndarray, score: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, ...]:
    order = np.argsort(-score, kind="stable")
    y, t, ranked = y[order].astype(np.float64), t[order] == 1, score[order]
    ends = np.r_[np.where(np.diff(ranked))[0], len(ranked) - 1]  # one point per distinct score
    treated = np.cumsum(t, dtype=np.float64)[ends]
    everyone = ends + 1.0
    buys_treated = np.cumsum(y * t)[ends]
    buys_control = np.cumsum(y * ~t)[ends]
    return everyone, treated, everyone - treated, buys_treated, buys_control


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def qini_curve(y: np.ndarray, score: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extra buyers among the treated, after scaling the control group to the same size."""
    n, n1, n0, y1, y0 = _cumulative(y, score, t)
    return np.r_[0, n], np.r_[0, y1 - y0 * _ratio(n1, n0)]


def uplift_curve(y: np.ndarray, score: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Difference in purchase rates, multiplied by the number of customers so far."""
    n, n1, n0, y1, y0 = _cumulative(y, score, t)
    return np.r_[0, n], np.r_[0, (_ratio(y1, n1) - _ratio(y0, n0)) * n]


def _gain(curve: tuple[np.ndarray, np.ndarray]) -> float:
    x, y = curve
    return float(np.trapezoid(y, x) - x[-1] * y[-1] / 2)


def qini_score(y: np.ndarray, score: np.ndarray, t: np.ndarray) -> float:
    """Area between the Qini curve and random targeting, as a share of the best possible area."""
    y, t = y.astype(np.float64), t.astype(np.float64)
    return _gain(qini_curve(y, score, t)) / _gain(qini_curve(y, y * t - y * (1 - t), t))


def auuc_score(y: np.ndarray, score: np.ndarray, t: np.ndarray) -> float:
    """The same idea for the uplift curve."""
    y, t = y.astype(np.float64), t.astype(np.float64)
    control_buyers = np.sum((y == 1) & (t == 0))
    treated_without = np.sum((y == 0) & (t == 1))
    best = 2 * (y == t) + (y if control_buyers > treated_without else t)
    return _gain(uplift_curve(y, score, t)) / _gain(uplift_curve(y, best, t))


@dataclass
class Events:
    """Only the customers who bought. The others change nothing except the group sizes.

    With a purchase rate of 0.3%, this makes the bootstrap about 300 times smaller, and the
    result stays exact.
    """

    treated: np.ndarray  # bool per buyer
    rows: np.ndarray  # where the buyers are in the full table
    n_treated: int
    n_control: int

    @classmethod
    def of(cls, y: np.ndarray, t: np.ndarray) -> Events:
        rows = np.flatnonzero(y)
        treated = t > 0
        n1 = int(treated.sum())
        return cls(treated[rows], rows, n1, len(t) - n1)


@dataclass
class BudgetCurve:
    """What happens as more customers receive a voucher, best-ranked first.

    share    customers contacted, 0 to 1
    extra    extra purchases per customer in the table
    redeemed vouchers redeemed per customer: every purchase by a contacted customer costs one
    """

    share: np.ndarray
    extra: np.ndarray
    redeemed: np.ndarray

    def extra_kept_at_spend(self, spend: float) -> float:
        """Share of all extra purchases kept when spending this share of the full budget."""
        reach = np.interp(spend * self.redeemed[-1], self.redeemed, self.share)
        return float(np.interp(reach, self.share, self.extra) / self.extra[-1])

    def customers_at_spend(self, spend: float) -> float:
        return float(np.interp(spend * self.redeemed[-1], self.redeemed, self.share))

    def extra_kept_at_customers(self, share: float) -> float:
        return float(np.interp(share, self.share, self.extra) / self.extra[-1])


def budget_curve(
    position: np.ndarray, events: Events, weights: np.ndarray | None = None
) -> BudgetCurve:
    """Build the curve from the buyers' places in a ranking.

    position is rank_position() of the full table. weights are bootstrap counts per buyer,
    followed by the resampled sizes of the treated and control groups.
    """
    place = np.minimum((position[events.rows] * GRID).astype(np.int64), GRID - 1)
    w = np.ones(len(place)) if weights is None else weights[:-2]
    n1, n0 = (events.n_treated, events.n_control) if weights is None else weights[-2:]
    hit = events.treated
    buys1 = np.bincount(place[hit], w[hit], GRID) / n1
    buys0 = np.bincount(place[~hit], w[~hit], GRID) / n0
    return BudgetCurve(
        np.linspace(0, 1, GRID + 1),
        np.r_[0, np.cumsum(buys1 - buys0)],
        np.r_[0, np.cumsum(buys1)],
    )
