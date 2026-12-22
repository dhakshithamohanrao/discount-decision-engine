"""Business rules a manager can set. They decide which options exist before any optimization."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Rules:
    budget_eur: float
    max_contacts: int | None = None
    min_margin_after_voucher_eur: float = 0.0
    vouchers_eur: tuple[float, ...] | None = None  # None = every tested voucher value
    excluded: np.ndarray | None = field(default=None, compare=False)  # True = never contact

    def __post_init__(self) -> None:
        if not self.budget_eur >= 0:
            raise ValueError("the budget cannot be negative")
        if self.max_contacts is not None and self.max_contacts < 0:
            raise ValueError("the contact limit cannot be negative")

    def allowed(self, margin_eur: np.ndarray, levels_eur: list[float]) -> np.ndarray:
        """True where a customer may receive a level."""
        left = margin_eur[:, None] - np.asarray(levels_eur, dtype=float)
        allowed = left >= self.min_margin_after_voucher_eur
        if self.vouchers_eur is not None:
            unknown = set(self.vouchers_eur) - set(levels_eur)
            if unknown:
                raise ValueError(f"these voucher values were never tested: {sorted(unknown)}")
            allowed &= np.isin(np.asarray(levels_eur, dtype=float), self.vouchers_eur)
        if self.excluded is not None:
            allowed &= ~np.asarray(self.excluded, dtype=bool)[:, None]
        return allowed
