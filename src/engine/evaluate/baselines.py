"""The four simple alternatives that stand beside every plan."""

from __future__ import annotations

import numpy as np

BASELINES = ("random", "everyone", "likely buyers", "no voucher")


def random_score(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random(n, dtype=np.float32)


def likely_buyer_score(purchase_probability: np.ndarray) -> np.ndarray:
    """What many shops do: send vouchers to those most likely to buy anyway."""
    return purchase_probability
