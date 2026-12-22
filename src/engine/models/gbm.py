"""LightGBM on millions of rows with little memory.

LightGBM sorts each feature into at most 255 bins, one byte each. The training table is binned
once, then every model is trained on a view of it: another label, or only some of the rows.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np

QUIET = {"verbose": -1, "max_bin": 255, "deterministic": True, "force_row_wise": True}


class BinnedTable:
    """The features of one training table, binned once and shared by all models."""

    def __init__(self, x: np.ndarray, features: list[str], threads: int = 8) -> None:
        self.rows = len(x)
        self.threads = threads
        self._base = {**QUIET, "num_threads": threads}
        # min_data_in_leaf also decides which features are kept when binning, so switch that off.
        params = {**self._base, "feature_pre_filter": False}
        self._data = lgb.Dataset(
            x, label=np.zeros(self.rows, np.float32), feature_name=features, params=params
        )
        self._data.construct()

    def train(
        self,
        settings: dict[str, Any],
        label: np.ndarray,
        *,
        rows: np.ndarray | None = None,
        weight: np.ndarray | None = None,
        seed: int = 0,
        objective: Any = None,
    ) -> lgb.Booster:
        """Train on all rows, or on the given sorted row numbers. label covers only those rows."""
        settings = dict(settings)
        rounds = settings.pop("rounds")
        if objective is not None:
            settings["objective"] = objective
        params = {**self._base, **settings, "seed": seed, "feature_pre_filter": False}
        data = self._data
        if rows is not None:
            data = data.subset(rows)  # type: ignore[arg-type]
            data.construct()
        data.set_label(np.asarray(label, dtype=np.float32))
        data.set_weight(None if weight is None else np.asarray(weight, dtype=np.float32))
        return lgb.train(params, data, num_boost_round=rounds)


def predict(
    model: lgb.Booster, x: np.ndarray, rows: np.ndarray | None = None, threads: int = 8
) -> np.ndarray:
    """Predict in batches, for all rows or only the given ones, without copying the table."""
    size = len(x) if rows is None else len(rows)
    out = np.empty(size, dtype=np.float32)
    for start in range(0, size, 500_000):
        part = slice(start, start + 500_000)
        batch = x[part] if rows is None else x[rows[part]]
        out[part] = model.predict(batch, num_threads=threads)
    return out
