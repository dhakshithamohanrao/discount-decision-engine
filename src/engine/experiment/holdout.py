"""The random control group: without it, nobody can say later what the vouchers really did."""

from __future__ import annotations

import numpy as np


def hold_back(customers: int, share: float, seed: int = 0) -> np.ndarray:
    """Pick a random share of customers who will never be contacted. True = held back."""
    if not 0 <= share < 1:
        raise ValueError("the control share must be at least 0 and below 1")
    chosen = np.zeros(customers, dtype=bool)
    chosen[
        np.random.default_rng(seed).permutation(customers)[: int(np.ceil(share * customers))]
    ] = True
    return chosen


def measured_effect(value: np.ndarray, held_back: np.ndarray) -> dict[str, float]:
    """After a campaign: profit per customer in the plan minus profit in the control group."""
    a, b = value[~held_back], value[held_back]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("both groups need at least two customers")
    effect = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    return {"value": effect, "low": effect - 1.96 * se, "high": effect + 1.96 * se}
