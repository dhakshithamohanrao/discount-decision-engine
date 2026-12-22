"""Is the experiment really randomized? If so, features cannot predict who was treated."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from engine.data.lake import Table


def auc_interval(treated: np.ndarray, score: np.ndarray) -> tuple[float, float, float]:
    """AUC with a 95% interval from the DeLong variance."""
    positive = treated.astype(bool)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    overall = rankdata(score)
    within1, within0 = rankdata(score[positive]), rankdata(score[~positive])
    auc = (overall[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    v10 = (overall[positive] - within1) / n0
    v01 = 1 - (overall[~positive] - within0) / n1
    se = float(np.sqrt(v10.var(ddof=1) / n1 + v01.var(ddof=1) / n0))
    return float(auc), float(auc - 1.96 * se), float(auc + 1.96 * se)


def standardized_differences(table: Table, features: list[str]) -> dict[str, float]:
    """Difference in means between treated and control, in standard deviations."""
    treated = table.t > 0
    result = {}
    for i, name in enumerate(features):
        column = table.x[:, i]
        a, b = column[treated], column[~treated]
        spread = np.sqrt((a.var(dtype=np.float64) + b.var(dtype=np.float64)) / 2)
        gap = a.mean(dtype=np.float64) - b.mean(dtype=np.float64)
        result[name] = float(gap / spread) if spread > 0 else 0.0
    return result


def randomization_test(
    train: Table, held_out: Table, features: list[str], *, seed: int = 0
) -> dict:
    """Train a classifier for the treatment and measure it on other customers."""
    import lightgbm as lgb

    model = lgb.train(
        {
            "objective": "binary",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": max(20, len(train) // 2000),
            "seed": seed,
            "verbose": -1,
            "num_threads": 6,
        },
        lgb.Dataset(train.x, (train.t > 0).astype(np.int8), feature_name=features),
        num_boost_round=100,
    )
    auc, low, high = auc_interval(held_out.t > 0, np.asarray(model.predict(held_out.x)))
    differences = standardized_differences(held_out, features)
    worst = max(differences, key=lambda c: abs(differences[c]))
    return {
        "rows_train": len(train),
        "rows_held_out": len(held_out),
        "auc": auc,
        "auc_low": low,
        "auc_high": high,
        "standardized_differences": differences,
        "largest_difference": [worst, differences[worst]],
    }
