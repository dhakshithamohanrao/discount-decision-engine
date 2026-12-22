"""The true purchase probability at every voucher level, and a randomized test on top of it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.simulate.customers import Customers, make_customers


def true_probabilities(people: Customers, levels: list[float], effect: float) -> np.ndarray:
    """One row per customer, one column per level. Column 0 is "no voucher".

    The voucher's pull depends on its size relative to the basket and on price sensitivity, with
    diminishing returns. Sleeping dogs are pushed away by any message.
    """
    recency, orders, basket = people.clean[:, 0], people.clean[:, 1], people.clean[:, 2]
    base = -2.9 + 0.75 * np.log1p(orders) - 0.004 * recency
    columns = [base]
    for level in levels:
        discount = level / basket
        pull = effect * 9.0 * people.price_sensitivity**1.5 * np.sqrt(discount) * 0.6
        push = np.where(people.annoyed, -1.2 * effect, pull)
        columns.append(base + push)
    logits = np.column_stack(columns)
    return 1 / (1 + np.exp(-logits))


def customer_groups(truth: np.ndarray) -> np.ndarray:
    """Name each customer's group at the middle voucher: the four groups from the introduction."""
    p0, p1 = truth[:, 0], truth[:, truth.shape[1] // 2]
    change = p1 - p0
    group = np.full(len(truth), "lost cause", dtype=object)
    group[p0 >= 0.15] = "sure thing"
    group[change >= 0.03] = "persuadable"
    group[change < -0.001] = "sleeping dog"
    return group.astype(str)


@dataclass
class Experiment:
    """What a real randomized test would record. The true effects are not in here."""

    x: np.ndarray
    t: np.ndarray  # 0 = no voucher, 1.. = voucher level
    y: np.ndarray
    margin_eur: np.ndarray


@dataclass
class World:
    name: str
    experiment: Experiment
    experiment_truth: np.ndarray  # for tests and reports only
    customers: Customers
    truth: np.ndarray  # for tests and reports only


def make_world(name: str, config: dict, seed: int = 0) -> World:
    settings = config["worlds"][name]
    levels = config["levels_eur"]
    rng = np.random.default_rng([seed, sorted(config["worlds"]).index(name)])
    traits = {k: settings[k] for k in ("sleeping_dogs", "feature_noise")}
    testers = make_customers(
        int(config["experiment"] * settings["experiment_share"]), rng, **traits
    )
    p = true_probabilities(testers, levels, settings["effect"])
    t = rng.integers(0, len(levels) + 1, len(testers)).astype(np.int8)
    y = (rng.random(len(testers)) < p[np.arange(len(testers)), t]).astype(np.int8)
    people = make_customers(config["customers"], rng, **traits)
    return World(
        name,
        Experiment(testers.x, t, y, testers.margin_eur),
        p,
        people,
        true_probabilities(people, levels, settings["effect"]),
    )
