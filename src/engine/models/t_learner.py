"""T-learner: one purchase model per treatment group. The effect is their difference."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np

from engine.models.base import Prediction, TrainingData, predict


class TLearner:
    control: lgb.Booster
    treated: lgb.Booster

    def fit(self, data: TrainingData, config: dict[str, Any], seed: int) -> TLearner:
        settings = config["response"]
        rows0, rows1 = np.flatnonzero(data.t == 0), np.flatnonzero(data.t == 1)
        self.control = data.binned.train(settings, data.y[rows0], rows=rows0, seed=seed)
        self.treated = data.binned.train(settings, data.y[rows1], rows=rows1, seed=seed)
        return self

    def predict(self, x: np.ndarray) -> Prediction:
        p0 = predict(self.control, x)
        return Prediction(p0, predict(self.treated, x) - p0)

    def boosters(self) -> dict[str, lgb.Booster]:
        return {"control": self.control, "treated": self.treated}
