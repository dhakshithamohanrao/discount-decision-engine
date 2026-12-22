"""How many customers does a live test need?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class SampleSize:
    control: int
    treated: int

    @property
    def total(self) -> int:
        return self.control + self.treated


def sample_size(
    base_rate: float,
    relative_change: float,
    *,
    control_share: float = 0.5,
    power: float = 0.8,
    alpha: float = 0.05,
) -> SampleSize:
    """Customers needed to detect a change in a purchase rate with a two-sided test."""
    new_rate = base_rate * (1 + relative_change)
    if not (0 < base_rate < 1 and 0 < new_rate < 1):
        raise ValueError("both rates must lie between 0 and 1")
    if relative_change == 0 or not 0 < control_share < 1:
        raise ValueError("need a change to detect and customers in both groups")
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    noise = base_rate * (1 - base_rate) / control_share + new_rate * (1 - new_rate) / (
        1 - control_share
    )
    total = z**2 * noise / (new_rate - base_rate) ** 2
    return SampleSize(
        int(np.ceil(total * control_share)), int(np.ceil(total * (1 - control_share)))
    )


def detectable_change(
    base_rate: float,
    customers: int,
    *,
    control_share: float = 0.5,
    power: float = 0.8,
    alpha: float = 0.05,
) -> float:
    """The smallest relative increase that this many customers can reveal."""
    low, high = 1e-6, (1 - base_rate) / base_rate * 0.999
    options = {"control_share": control_share, "power": power, "alpha": alpha}
    if sample_size(base_rate, high, **options).total > customers:
        raise ValueError("too few customers to detect any change")
    for _ in range(80):
        middle = (low + high) / 2
        if sample_size(base_rate, middle, **options).total > customers:
            low = middle
        else:
            high = middle
    return high
