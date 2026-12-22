"""What every effect model shares."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import lightgbm as lgb
import numpy as np

from engine.models.gbm import BinnedTable, predict


@dataclass
class Prediction:
    """p0: chance to buy without a voucher. effect: change caused by the voucher."""

    p0: np.ndarray
    effect: np.ndarray

    @property
    def p1(self) -> np.ndarray:
        return np.clip(self.p0 + self.effect, 0, 1)

    def per_cost(self) -> np.ndarray:
        """Extra purchases per redeemed voucher. Every buyer with a voucher redeems it."""
        return self.effect / np.maximum(self.p1, 1e-7)


@dataclass
class TrainingData:
    """Features (raw and binned), treatment (0 or 1), one label, and customer ids."""

    x: np.ndarray
    binned: BinnedTable
    t: np.ndarray
    y: np.ndarray
    customer: np.ndarray


class EffectModel(Protocol):
    def fit(self, data: TrainingData, config: dict[str, Any], seed: int) -> EffectModel: ...

    def predict(self, x: np.ndarray) -> Prediction: ...

    def boosters(self) -> dict[str, lgb.Booster]: ...


def customer_folds(customer: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Assign folds by customer, so duplicates of one customer stay in one fold."""
    mixed = (customer.view(np.uint64) ^ np.uint64(seed + 1)) * np.uint64(0x9E3779B97F4A7C15)
    return ((mixed >> np.uint64(33)) % np.uint64(folds)).astype(np.int8)


def save_boosters(model: EffectModel, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, booster in model.boosters().items():
        booster.save_model(folder / f"{name}.txt")


__all__ = [
    "EffectModel",
    "Prediction",
    "TrainingData",
    "customer_folds",
    "predict",
    "save_boosters",
]
