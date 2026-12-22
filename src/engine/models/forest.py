"""Causal forest on a sample: does a different family of models agree?"""

from __future__ import annotations

from typing import Any

import numpy as np

from engine.models.base import Prediction, TrainingData, predict
from engine.models.t_learner import TLearner


class CausalForest:
    def __init__(self, response: TLearner) -> None:
        self.response = response

    def fit(self, data: TrainingData, config: dict[str, Any], seed: int) -> CausalForest:
        from econml.grf import CausalForest as Grf

        settings = config["forest"]
        rng = np.random.default_rng(seed)
        size = min(settings["rows"], len(data.t))
        rows = np.sort(rng.choice(len(data.t), size, replace=False))
        x, t, y = data.x[rows], data.t[rows].astype(float), data.y[rows].astype(float)
        # Centring both removes what the features explain on their own.
        expected = data.y.mean()
        self.model = Grf(
            n_estimators=settings["trees"],
            min_samples_leaf=settings["min_samples_leaf"],
            max_depth=settings["max_depth"],
            max_samples=0.4,
            n_jobs=min(config["threads"], 2),  # every worker copies its sample
            random_state=seed,
        )
        self.model.fit(x, t - data.t.mean(), y - expected)
        return self

    def effect(self, x: np.ndarray) -> np.ndarray:
        effect = np.empty(len(x), dtype=np.float32)
        for start in range(0, len(x), 200_000):
            part = slice(start, start + 200_000)
            effect[part] = self.model.predict(x[part]).ravel()
        return effect

    def predict(self, x: np.ndarray) -> Prediction:
        return Prediction(predict(self.response.control, x), self.effect(x))
