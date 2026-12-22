"""Turn purchase probabilities into euros.

    extra margin   v = margin * (p_level - p_none)
    expected cost  c = voucher * p_level + message

The cost uses the full purchase probability, because sure things redeem the voucher too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Economics:
    """One row per customer, one column per voucher level (without the "no voucher" option)."""

    extra_margin: np.ndarray
    cost: np.ndarray

    @property
    def profit(self) -> np.ndarray:
        return self.extra_margin - self.cost


def economics(
    probabilities: np.ndarray, margin_eur: np.ndarray, levels_eur: list[float], message_cost: float
) -> Economics:
    """probabilities: column 0 is the chance to buy without a voucher, then one per level."""
    if probabilities.shape[1] != len(levels_eur) + 1:
        raise ValueError("need one probability per voucher level, plus one for no voucher")
    p0, p = probabilities[:, :1], probabilities[:, 1:]
    return Economics(
        extra_margin=margin_eur[:, None] * (p - p0),
        cost=np.asarray(levels_eur, dtype=float) * p + message_cost,
    )


def realized_profit(
    y: np.ndarray,
    t: np.ndarray,
    margin_eur: np.ndarray,
    levels_eur: list[float],
    message_cost: float,
) -> np.ndarray:
    """Euros per customer in an experiment: margin if they bought, minus voucher and message."""
    voucher = np.r_[0.0, levels_eur][t]
    return y * (margin_eur - voucher) - message_cost * (t > 0)
