"""Purchase probability only: the common marketing approach, and the baseline to question."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np

from engine.models.base import TrainingData, predict


class ResponseModel:
    """Predicts who will buy and ignores who was treated."""

    model: lgb.Booster

    def fit(self, data: TrainingData, config: dict[str, Any], seed: int) -> ResponseModel:
        self.model = data.binned.train(config["response"], data.y, seed=seed)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return predict(self.model, x)

    def boosters(self) -> dict[str, lgb.Booster]:
        return {"response": self.model}
