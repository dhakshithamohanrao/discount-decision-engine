"""Do predicted effects match observed ones? Compare them in ten groups."""

from __future__ import annotations

import numpy as np

from engine.evaluate.uplift import order_by


def effect_by_group(
    predicted: np.ndarray, y: np.ndarray, t: np.ndarray, groups: int = 10
) -> list[dict[str, float]]:
    """Groups run from the largest predicted effect (1) to the smallest."""
    result = []
    for number, rows in enumerate(np.array_split(order_by(predicted), groups), start=1):
        treated = t[rows] > 0
        outcome = y[rows].astype(np.float64)
        a, b = outcome[treated], outcome[~treated]
        effect = a.mean() - b.mean()
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        result.append(
            {
                "group": number,
                "predicted": float(predicted[rows].mean(dtype=np.float64)),
                "observed": float(effect),
                "low": float(effect - 1.96 * se),
                "high": float(effect + 1.96 * se),
            }
        )
    return result


def share_inside_interval(groups: list[dict[str, float]]) -> float:
    return float(np.mean([g["low"] <= g["predicted"] <= g["high"] for g in groups]))
