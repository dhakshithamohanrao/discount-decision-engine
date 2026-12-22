"""X-learner: made for unequal groups, such as Criteo's 85% treated and 15% control.

1. Start from the two purchase models of the T-learner.
2. For each treated customer, subtract what the control model expects: an individual effect.
   For each control customer, do the reverse.
3. Learn both sets of effects and mix them. The side built on the larger group's purchase model
   gets more weight.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np

from engine.models.base import Prediction, TrainingData, predict
from engine.models.t_learner import TLearner


class XLearner:
    from_treated: lgb.Booster
    from_control: lgb.Booster

    def __init__(self, first_step: TLearner) -> None:
        self.first_step = first_step
        self.treated_share = 0.5

    def fit(self, data: TrainingData, config: dict[str, Any], seed: int) -> XLearner:
        rows0, rows1 = np.flatnonzero(data.t == 0), np.flatnonzero(data.t == 1)
        self.treated_share = len(rows1) / len(data.t)
        effect1 = data.y[rows1] - predict(self.first_step.control, data.x, rows1)
        effect0 = predict(self.first_step.treated, data.x, rows0) - data.y[rows0]
        settings = config["effect"]
        self.from_treated = data.binned.train(settings, effect1, rows=rows1, seed=seed)
        self.from_control = data.binned.train(settings, effect0, rows=rows0, seed=seed)
        return self

    def predict(self, x: np.ndarray) -> Prediction:
        g = self.treated_share
        effect = g * predict(self.from_control, x) + (1 - g) * predict(self.from_treated, x)
        return Prediction(predict(self.first_step.control, x), effect)

    def boosters(self) -> dict[str, lgb.Booster]:
        return {"from_treated": self.from_treated, "from_control": self.from_control}
