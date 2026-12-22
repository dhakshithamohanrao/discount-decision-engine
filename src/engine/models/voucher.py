"""Purchase probability at every voucher level, learned from a randomized test.

This is a T-learner with one model per level, trained in folds. Every tester is predicted by
models that never saw them. Those predictions calibrate the models and later measure the profit
of a plan. New customers get the average over the folds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np

from engine.models.base import Prediction, predict
from engine.models.calibrate import Calibrator
from engine.models.gbm import BinnedTable


@dataclass
class VoucherModel:
    settings: dict[str, Any]
    groups: int  # voucher levels plus the group without a voucher
    folds: int = 3
    seed: int = 0
    boosters: list[list[lgb.Booster]] = field(default_factory=list)  # [fold][level]
    calibrators: list[Calibrator] = field(default_factory=list)  # one per level
    out_of_fold: np.ndarray | None = None  # calibrated probabilities of the testers

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray, features: list[str]) -> VoucherModel:
        threads = self.settings.get("threads", 4)
        fold = np.random.default_rng(self.seed).integers(0, self.folds, len(t))
        binned = BinnedTable(x, features, threads)
        raw = np.empty((len(t), self.groups), dtype=np.float32)
        for k in range(self.folds):
            held_out = np.flatnonzero(fold == k)
            models = []
            for level in range(self.groups):
                rows = np.flatnonzero((fold != k) & (t == level))
                model = binned.train(self.settings["response"], y[rows], rows=rows, seed=self.seed)
                raw[held_out, level] = predict(model, x, held_out, threads)
                models.append(model)
            self.boosters.append(models)
        self.calibrators = self._calibrators(raw, t, y)
        # Each fold is calibrated with the other folds, so testers never correct themselves.
        calibrated = np.empty_like(raw)
        for k in range(self.folds):
            use = fold == k
            tools = self._calibrators(raw[~use], t[~use], y[~use])
            calibrated[use] = _apply(tools, raw[use])
        self.out_of_fold = calibrated
        return self

    def _calibrators(self, raw: np.ndarray, t: np.ndarray, y: np.ndarray) -> list[Calibrator]:
        tools = []
        for level in range(1, self.groups):
            rows = (t == 0) | (t == level)
            guess = Prediction(raw[rows, 0], raw[rows, level] - raw[rows, 0])
            tools.append(Calibrator.fit(guess, y[rows], (t[rows] == level).astype(np.int8)))
        return tools

    def predict(self, x: np.ndarray) -> np.ndarray:
        threads = self.settings.get("threads", 4)
        raw = np.zeros((len(x), self.groups), dtype=np.float32)
        for models in self.boosters:
            for level, model in enumerate(models):
                raw[:, level] += predict(model, x, threads=threads) / self.folds
        return _apply(self.calibrators, raw)


def _apply(tools: list[Calibrator], raw: np.ndarray) -> np.ndarray:
    result = np.empty_like(raw)
    for level, tool in enumerate(tools, start=1):
        fixed = tool.apply(Prediction(raw[:, 0], raw[:, level] - raw[:, 0]))
        result[:, 0] = fixed.p0  # the same for every level: all use the control customers
        result[:, level] = fixed.p1
    return result
