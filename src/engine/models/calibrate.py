"""Calibration: the optimizer needs correct probabilities, not only a correct ranking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

from engine.models.base import Prediction, customer_folds


@dataclass
class Calibrator:
    """Two corrections, both learned from customers the model was not trained on.

    p0      a step function that keeps the order (isotonic regression) on control customers
    effect  a straight line through the observed effects of 20 groups. Single effects are far too
            noisy for a flexible curve, and a line cannot invent a pattern.
    """

    p0: IsotonicRegression
    slope: float
    offset: float

    @classmethod
    def fit(
        cls, prediction: Prediction, y: np.ndarray, t: np.ndarray, groups: int = 20
    ) -> Calibrator:
        control = t == 0
        p0 = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        p0.fit(prediction.p0[control], y[control])
        guess, seen, weight = [], [], []
        for rows in np.array_split(np.argsort(prediction.effect, kind="stable"), groups):
            a, b = y[rows][~control[rows]], y[rows][control[rows]]
            if len(a) < 2 or len(b) < 2:
                continue
            variance = a.var() / len(a) + b.var() / len(b)
            guess.append(prediction.effect[rows].mean(dtype=np.float64))
            seen.append(a.mean() - b.mean())
            weight.append(1 / max(variance, 1e-12))
        x, v, w = np.array(guess), np.array(seen), np.array(weight)
        mean_x, mean_v = np.average(x, weights=w), np.average(v, weights=w)
        spread = np.average((x - mean_x) ** 2, weights=w)
        slope = np.average((x - mean_x) * (v - mean_v), weights=w) / spread if spread > 0 else 0.0
        slope = max(float(slope), 0.0)  # never turn a ranking upside down
        return cls(p0, slope, float(mean_v - slope * mean_x))

    def apply(self, prediction: Prediction) -> Prediction:
        p0 = self.p0.predict(prediction.p0).astype(np.float32)
        effect = (self.offset + self.slope * prediction.effect).astype(np.float32)
        return Prediction(p0, np.clip(effect, -p0, 1 - p0))


def cross_calibrate(
    prediction: Prediction, y: np.ndarray, t: np.ndarray, customer: np.ndarray, seed: int = 0
) -> Prediction:
    """Calibrate each half of the customers with the other half, so nobody corrects themselves."""
    half = customer_folds(customer, 2, seed + 77)
    p0, effect = np.empty_like(prediction.p0), np.empty_like(prediction.effect)
    for k in (0, 1):
        fit, use = half != k, half == k
        tool = Calibrator.fit(
            Prediction(prediction.p0[fit], prediction.effect[fit]), y[fit], t[fit]
        )
        result = tool.apply(Prediction(prediction.p0[use], prediction.effect[use]))
        p0[use], effect[use] = result.p0, result.effect
    return Prediction(p0, effect)
