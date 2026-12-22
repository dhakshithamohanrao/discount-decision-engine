"""95% intervals by resampling customers.

Drawing n customers with replacement gives each one a count that is close to a Poisson(1)
number, and for millions of customers the two are the same in practice. The Poisson version
needs no list of 14 million indices.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from engine.evaluate.uplift import Events


def event_weights(events: Events, repeats: int = 500, seed: int = 0) -> np.ndarray:
    """One row per repeat: a count per buyer, then the resampled group sizes."""
    rng = np.random.default_rng(seed)
    buyers1 = int(events.treated.sum())
    buyers0 = len(events.treated) - buyers1
    counts = rng.poisson(1.0, size=(repeats, len(events.rows))).astype(np.float64)
    others1 = rng.poisson(events.n_treated - buyers1, size=repeats)
    others0 = rng.poisson(events.n_control - buyers0, size=repeats)
    n1 = counts[:, events.treated].sum(axis=1) + others1
    n0 = counts[:, ~events.treated].sum(axis=1) + others0
    return np.column_stack([counts, n1, n0])


def interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(np.asarray(samples), [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_mean(
    values: np.ndarray, repeats: int = 500, seed: int = 0, chunk: int = 200_000
) -> np.ndarray:
    """Resampled means of one number per customer, a chunk at a time to save memory."""
    rng = np.random.default_rng(seed)
    total, size = np.zeros(repeats), np.zeros(repeats)
    for start in range(0, len(values), chunk):
        part = values[start : start + chunk]
        for r in range(repeats):
            w = rng.poisson(1.0, len(part))
            total[r] += w @ part
            size[r] += w.sum()
    return total / size


def summarize(point: float, samples: np.ndarray | list[float]) -> dict[str, float]:
    low, high = interval(np.asarray(samples))
    return {"value": float(point), "low": low, "high": high}


def bootstrap(
    statistic: Callable[[np.ndarray | None], float], weights: np.ndarray
) -> dict[str, float]:
    """Point estimate and interval of a statistic that accepts bootstrap weights."""
    return summarize(statistic(None), [statistic(w) for w in weights])
