"""One model trained for the budget result: extra purchases per extra euro of cost.

The two-step engine predicts two purchase probabilities and then divides, so the errors of both
add up. This model learns the ratio directly, with the loss of direct ROI prediction (Zhou et al.
2023, https://arxiv.org/abs/2211.15728):

    L = - sum_i w_i [ reward_i * s_i - cost_i * log(1 + exp(s_i)) ]

w is +1/N1 for customers with the voucher and -1/N0 for those without. At the best score,
sigmoid(s) is the extra reward divided by the extra cost. This only works with randomized data,
and only for ratios between 0 and 1: a customer who is put off by a voucher gets a value near 0.

For several voucher values there is one model per step up, for example from 5 to 10 euros.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np

from engine.models.gbm import BinnedTable, predict


def sigmoid(s: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(s, -30, 30)))


def loss(s: np.ndarray, reward: np.ndarray, cost: np.ndarray, w: np.ndarray) -> float:
    return float(-np.sum(w * (reward * s - cost * np.logaddexp(0, s))))


def derivatives(
    s: np.ndarray, reward: np.ndarray, cost: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and curvature of the loss for each customer.

    A customer without the voucher who still had a cost bends the loss the wrong way. Trees need
    a positive curvature, so the absolute value is used. The gradient stays exact, so the best
    score does not move. Only the steps become more careful.
    """
    p = sigmoid(s)
    return -w * (reward - cost * p), np.abs(w) * cost * p * (1 - p)


def objective(
    reward: np.ndarray, cost: np.ndarray, w: np.ndarray, start: float
) -> Callable[[np.ndarray, lgb.Dataset], tuple[np.ndarray, np.ndarray]]:
    """The loss in the form LightGBM expects. start is added to every score."""

    def compute(s: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        return derivatives(s + start, reward, cost, w)

    return compute


@dataclass
class Step:
    """One model for the step between two neighbouring voucher values."""

    booster: lgb.Booster
    start: float

    def ratio(self, x: np.ndarray, rows: np.ndarray | None, threads: int) -> np.ndarray:
        return sigmoid(predict(self.booster, x, rows, threads) + self.start)


def train_step(
    binned: BinnedTable,
    settings: dict[str, Any],
    treated: np.ndarray,
    reward: np.ndarray,
    cost: np.ndarray,
    rows: np.ndarray,
    seed: int = 0,
) -> Step:
    """Train on the given sorted rows of a randomized test.

    Customers with neither a reward nor a cost have a gradient of exactly zero. They only count
    in the group sizes, so they are left out. With a purchase rate of 0.3% that is 300 times
    less work for the same result.
    """
    t = treated[rows]
    share = t.mean()
    w = np.where(t, 1.0, -share / (1 - share))  # N1 times the weights in the loss
    r, c = reward[rows].astype(np.float64), cost[rows].astype(np.float64)
    extra, spent = np.sum(w * r), np.sum(w * c)
    average = float(np.clip(extra / spent if spent > 0 else 0.0, 0.01, 0.99))
    start = float(np.log(average / (1 - average)))
    use = np.flatnonzero((r != 0) | (c != 0))
    fit = objective(r[use], c[use], w[use], start)
    booster = binned.train(settings, r[use], rows=rows[use], seed=seed, objective=fit)
    return Step(booster, start)


@dataclass
class ProfitLearner:
    """Extra purchases per redeemed voucher step, for every step between voucher values.

    levels_eur and message_eur describe the cost. Rewards are counted in purchases and costs in
    units of the step's extra euros, which keeps every ratio between 0 and 1. Multiply by
    margin / step to get extra margin per extra euro: euro_ratio() does that.
    """

    settings: dict[str, Any]
    levels_eur: list[float]
    message_eur: float = 0.0
    folds: int = 3
    seed: int = 0
    threads: int = 4
    steps: list[list[Step]] = field(default_factory=list)  # [fold][step]
    out_of_fold: np.ndarray | None = None

    def fit(
        self,
        x: np.ndarray,
        t: np.ndarray,
        y: np.ndarray,
        features: list[str],
        binned: BinnedTable | None = None,
    ) -> ProfitLearner:
        binned = binned or BinnedTable(x, features, self.threads)
        fold = np.random.default_rng(self.seed).integers(0, self.folds, len(t))
        vouchers = np.r_[0.0, self.levels_eur]
        paid = vouchers[t] * y + self.message_eur * (t > 0)
        self.out_of_fold = np.empty((len(t), len(self.levels_eur)), dtype=np.float32)
        for k in range(self.folds):
            held_out = np.flatnonzero(fold == k)
            learn = fold != k if self.folds > 1 else np.ones(len(t), dtype=bool)
            models = []
            for level in range(1, len(vouchers)):
                rows = np.flatnonzero(learn & ((t == level) | (t == level - 1)))
                cost = paid / (vouchers[level] - vouchers[level - 1])
                step = train_step(binned, self.settings, t == level, y, cost, rows, self.seed)
                self.out_of_fold[held_out, level - 1] = step.ratio(x, held_out, self.threads)
                models.append(step)
            self.steps.append(models)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """One column per step, averaged over the folds."""
        total = np.zeros((len(x), len(self.levels_eur)), dtype=np.float64)
        for models in self.steps:
            for j, step in enumerate(models):
                total[:, j] += step.ratio(x, None, self.threads) / self.folds
        return total

    def euro_ratio(self, ratio: np.ndarray, margin_eur: np.ndarray) -> np.ndarray:
        """Extra margin per extra euro of cost, for every step up."""
        return ratio * margin_eur[:, None] / np.diff(np.r_[0.0, self.levels_eur])
