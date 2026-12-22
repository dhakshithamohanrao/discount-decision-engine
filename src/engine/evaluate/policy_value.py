"""What a policy would have earned, measured in a randomized experiment.

A policy picks a treatment for each customer. Some customers happened to receive exactly that
treatment. Weighting them by one over the chance of it makes them stand for everybody. This is
inverse propensity weighting (IPW).
"""

from __future__ import annotations

import numpy as np

from engine.evaluate.bootstrap import bootstrap_mean, summarize


def group_shares(t: np.ndarray, groups: int) -> np.ndarray:
    return np.bincount(t, minlength=groups) / len(t)


def policy_scores(
    policy: np.ndarray, t: np.ndarray, value: np.ndarray, propensity: np.ndarray
) -> np.ndarray:
    """One number per customer. Their mean is the policy's value per customer.

    policy      chosen treatment per customer, 0 for no voucher
    value       what the customer brought under the treatment they really received
    propensity  chance of each treatment: one number per group, or one row per customer
    """
    chance = propensity[policy] if propensity.ndim == 1 else propensity[np.arange(len(t)), policy]
    return np.where(policy == t, value / chance, 0.0)


def policy_value(
    policy: np.ndarray,
    t: np.ndarray,
    value: np.ndarray,
    propensity: np.ndarray,
    *,
    repeats: int = 300,
    seed: int = 0,
) -> dict[str, float]:
    scores = policy_scores(policy, t, value, propensity)
    return summarize(scores.mean(), bootstrap_mean(scores, repeats, seed))


def gain_over_nobody(
    policy: np.ndarray,
    t: np.ndarray,
    value: np.ndarray,
    propensity: np.ndarray,
    *,
    repeats: int = 300,
    seed: int = 0,
) -> dict[str, float]:
    """Profit of the policy minus the profit of sending nothing, on the same customers."""
    nobody = np.zeros_like(policy)
    scores = policy_scores(policy, t, value, propensity) - policy_scores(
        nobody, t, value, propensity
    )
    return summarize(scores.mean(), bootstrap_mean(scores, repeats, seed))
