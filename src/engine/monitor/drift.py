"""Three questions to ask about a running engine.

1. Do today's customers still look like the ones the models learned from?
2. Does the plan still hand out about the same mix of vouchers?
3. Did the last campaign do what the plan promised?
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.experiment.holdout import measured_effect
from engine.optimize.planner import Estimate

WATCH, ALARM = 0.10, 0.25  # usual limits for the population stability index


def stability_index(expected: np.ndarray, observed: np.ndarray) -> float:
    """Population stability index of two lists of shares. 0 means nothing changed."""
    a = np.maximum(np.asarray(expected, dtype=float), 1e-4)
    b = np.maximum(np.asarray(observed, dtype=float), 1e-4)
    a, b = a / a.sum(), b / b.sum()
    return float(np.sum((b - a) * np.log(b / a)))


def feature_index(reference: np.ndarray, current: np.ndarray, groups: int = 10) -> float:
    """Cut the reference values into equal groups and compare how many customers fall in each."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, groups + 1)[1:-1]))
    count = len(edges) + 1

    def shares(values: np.ndarray) -> np.ndarray:
        place = np.searchsorted(edges, values, side="right")
        return np.bincount(place, minlength=count) / len(values)

    return stability_index(shares(reference), shares(current))


def verdict(index: float) -> str:
    return "alarm" if index >= ALARM else "watch" if index >= WATCH else "fine"


@dataclass
class Report:
    features: dict[str, float]
    vouchers: float
    voucher_shares: dict[str, list[float]]
    alerts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.alerts


def check(
    reference: np.ndarray,
    current: np.ndarray,
    names: list[str],
    planned_before: np.ndarray,
    planned_now: np.ndarray,
    levels: int,
) -> Report:
    """Compare customers (one column per feature) and voucher levels with the reference."""
    features = {n: feature_index(reference[:, i], current[:, i]) for i, n in enumerate(names)}
    before = np.bincount(planned_before, minlength=levels + 1) / len(planned_before)
    now = np.bincount(planned_now, minlength=levels + 1) / len(planned_now)
    vouchers = stability_index(before, now)
    alerts = [
        f"{n} has shifted (index {v:.2f})" for n, v in features.items() if verdict(v) == "alarm"
    ]
    if verdict(vouchers) == "alarm":
        alerts.append(f"the voucher mix has shifted (index {vouchers:.2f})")
    shares = {"before": before.tolist(), "now": now.tolist()}
    return Report(features, vouchers, shares, alerts)


def check_promise(
    promised: Estimate, profit_eur: np.ndarray, held_back: np.ndarray
) -> dict[str, float | bool]:
    """Compare the promised profit with the one measured against the random control group.

    profit_eur is what each customer really earned the shop, after voucher and message.
    The promise is broken when the two 95% intervals do not overlap.
    """
    found = measured_effect(profit_eur, held_back)
    reached = int((~held_back).sum())
    measured = {k: v * reached for k, v in found.items()}
    overlap = measured["low"] <= promised.high and promised.low <= measured["high"]
    return {**measured, "promised": promised.value, "kept": bool(overlap)}
