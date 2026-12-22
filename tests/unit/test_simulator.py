import numpy as np
import pytest

from engine.config import load_yaml
from engine.simulate.response import customer_groups, make_world

CONFIG = load_yaml("simulator") | {"customers": 20_000, "experiment": 60_000}


@pytest.fixture(scope="module")
def worlds():
    return {name: make_world(name, CONFIG) for name in CONFIG["worlds"]}


def test_the_strong_world_contains_all_four_groups(worlds):
    names, counts = np.unique(customer_groups(worlds["strong"].truth), return_counts=True)
    assert set(names) == {"persuadable", "sure thing", "lost cause", "sleeping dog"}
    assert counts.min() > 200


def test_in_the_no_effect_world_vouchers_change_nothing(worlds):
    truth = worlds["no_effect"].truth
    assert np.allclose(truth, truth[:, :1])


def test_weak_effects_are_smaller_than_strong_ones(worlds):
    lift = {k: (w.truth[:, 2] - w.truth[:, 0]).mean() for k, w in worlds.items()}
    assert 0 < lift["weak"] < lift["strong"] / 2


def test_the_experiment_is_randomized_and_matches_the_truth(worlds):
    world = worlds["strong"]
    e = world.experiment
    assert np.bincount(e.t) / len(e.t) == pytest.approx([0.25] * 4, abs=0.01)
    for level in range(4):
        seen = e.y[e.t == level].mean()
        assert seen == pytest.approx(world.experiment_truth[:, level].mean(), abs=0.012)


def test_the_same_seed_gives_the_same_world():
    a, b = make_world("strong", CONFIG, 3), make_world("strong", CONFIG, 3)
    assert np.array_equal(a.experiment.y, b.experiment.y)
    assert not np.array_equal(a.truth, make_world("strong", CONFIG, 4).truth)
