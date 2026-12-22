"""Make up customers with the details a real shop would know, plus two it would not use.

What the shop sees: recency, frequency, basket size, margin, use of past vouchers, share of
e-mails opened. Age group and region are kept only for the fairness report. Models never get them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURES = [
    "recency_days",
    "orders_per_year",
    "basket_eur",
    "margin_rate",
    "past_voucher_share",
    "email_open_rate",
]
AGE_GROUPS = ["18-29", "30-44", "45-59", "60+"]
REGIONS = ["North", "East", "South", "West"]


@dataclass
class Customers:
    x: np.ndarray  # the features as models see them, possibly noisy
    margin_eur: np.ndarray  # profit on one order before any voucher
    age_group: np.ndarray
    region: np.ndarray
    price_sensitivity: np.ndarray  # hidden: only the simulator knows it
    annoyed: np.ndarray  # hidden: true for sleeping dogs
    clean: np.ndarray  # the features without noise, used for the true behaviour

    def __len__(self) -> int:
        return len(self.margin_eur)


def make_customers(
    n: int, rng: np.random.Generator, *, sleeping_dogs: float = 0.1, feature_noise: float = 0.0
) -> Customers:
    age = rng.choice(4, n, p=[0.25, 0.30, 0.27, 0.18])
    region = rng.choice(4, n, p=[0.2, 0.2, 0.3, 0.3])
    orders = rng.gamma(1.5, 2.0, n) + 0.2
    recency = np.minimum(rng.exponential(365 / (orders + 1)), 730)
    basket = np.exp(rng.normal(4.1, 0.45, n))  # median about EUR 60
    margin_rate = np.clip(rng.normal(0.35, 0.08, n), 0.1, 0.6)
    # Younger customers and small baskets react more to prices, on average.
    sensitivity = rng.beta(2, 3, n) + 0.12 * (age == 0) - 0.08 * (age == 3)
    sensitivity = np.clip(sensitivity - 0.15 * (np.log(basket) - 4.1), 0.02, 1.0)
    past_vouchers = np.clip(sensitivity + rng.normal(0, 0.15, n), 0, 1)
    opens = np.clip(rng.beta(2, 3, n) + 0.1 * sensitivity, 0, 1)
    # Messages annoy people who rarely open them and still order often.
    irritation = (opens < 0.35) * (orders > 2.0) * rng.random(n)
    threshold = np.quantile(irritation, 1 - sleeping_dogs) if sleeping_dogs > 0 else np.inf
    clean = np.column_stack([recency, orders, basket, margin_rate, past_vouchers, opens])
    seen = clean
    if feature_noise > 0:
        seen = clean + rng.normal(0, feature_noise, clean.shape) * clean.std(axis=0)
        seen[:, 2:4] = clean[:, 2:4]  # a shop always knows its own prices and margins
    return Customers(
        x=seen.astype(np.float32),
        margin_eur=basket * margin_rate,
        age_group=age,
        region=region,
        price_sensitivity=sensitivity,
        annoyed=irritation > threshold,
        clean=clean,
    )
