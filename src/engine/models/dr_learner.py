"""DR-learner: combine purchase models and a treatment model into one effect per customer.

    effect = m1 - m0 + t (y - m1) / e - (1 - t) (y - m0) / (1 - e)

m1 and m0 are the expected purchases with and without treatment, and e is the chance of being
treated. "Doubly robust" means that the average is right if either the purchase models or the
treatment model is right.

Cross-fitting: m0, m1 and e for a customer always come from models that never saw them. The
same method is in EconML (econml.dr.DRLearner). This version shares one binned table between
all models, so 8 million rows fit in about 1 GB. A test checks that both agree.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np

from engine.models.base import Prediction, TrainingData, customer_folds, predict
from engine.models.t_learner import TLearner


def doubly_robust_effect(
    y: np.ndarray, t: np.ndarray, m0: np.ndarray, m1: np.ndarray, e: np.ndarray
) -> np.ndarray:
    return m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)


def cross_fit_propensity(data: TrainingData, config: dict[str, Any], seed: int) -> np.ndarray:
    """Chance of being treated, from models that never saw the customer."""
    fold = customer_folds(data.customer, config["folds"], seed)
    e = np.empty(len(data.t), dtype=np.float32)
    for k in range(config["folds"]):
        rows, held_out = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        model = data.binned.train(config["propensity"], data.t[rows], rows=rows, seed=seed)
        e[held_out] = predict(model, data.x, held_out)
    return np.clip(e, 0.01, 0.99)


class DRLearner:
    effect: lgb.Booster

    def __init__(self, response: TLearner, propensity: np.ndarray) -> None:
        self.response = response  # gives p0 for predictions; not used in training
        self.propensity = propensity

    def fit(self, data: TrainingData, config: dict[str, Any], seed: int) -> DRLearner:
        fold = customer_folds(data.customer, config["folds"], seed)
        target = np.empty(len(data.t), dtype=np.float32)
        for k in range(config["folds"]):
            held_out = np.flatnonzero(fold == k)
            expected = []
            for group in (0, 1):
                rows = np.flatnonzero((fold != k) & (data.t == group))
                model = data.binned.train(config["response"], data.y[rows], rows=rows, seed=seed)
                expected.append(predict(model, data.x, held_out))
            target[held_out] = doubly_robust_effect(
                data.y[held_out],
                data.t[held_out],
                expected[0],
                expected[1],
                self.propensity[held_out],
            )
        self.effect = data.binned.train(config["effect"], target, seed=seed)
        return self

    def predict(self, x: np.ndarray) -> Prediction:
        return Prediction(predict(self.response.control, x), predict(self.effect, x))

    def boosters(self) -> dict[str, lgb.Booster]:
        return {"effect": self.effect}
