"""On fake data with a known effect, every model must find it. Shuffled labels must kill it."""

import numpy as np
import pytest

from engine.models.base import Prediction, TrainingData, customer_folds
from engine.models.calibrate import Calibrator, cross_calibrate
from engine.models.dr_learner import DRLearner, cross_fit_propensity
from engine.models.forest import CausalForest
from engine.models.gbm import BinnedTable
from engine.models.t_learner import TLearner
from engine.models.x_learner import XLearner

BASE = {"learning_rate": 0.1, "feature_fraction": 1.0, "lambda_l2": 1.0}
SMALL = {**BASE, "num_leaves": 7, "min_data_in_leaf": 1000}
CONFIG = {
    "folds": 2,
    "threads": 4,
    "response": {**BASE, "objective": "binary", "num_leaves": 15, "min_data_in_leaf": 200}
    | {"rounds": 60},
    "effect": {**SMALL, "objective": "regression", "rounds": 40},
    "propensity": {**SMALL, "objective": "binary", "rounds": 20},
    "forest": {"rows": 20_000, "trees": 100, "min_samples_leaf": 100, "max_depth": 6},
}


def world(n=80_000, seed=0, shuffle=False):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 4)).astype(np.float32)
    t = (rng.random(n) < 0.7).astype(np.int8)
    effect = 0.3 * (x[:, 0] - 0.3)  # some customers react badly
    y = (rng.random(n) < 0.3 + 0.2 * x[:, 1] + t * effect).astype(np.int8)
    if shuffle:
        t = rng.permutation(t)
    binned = BinnedTable(x, list("abcd"), threads=4)
    return TrainingData(x, binned, t, y, np.arange(n, dtype=np.int64)), effect


def build(kind, data):
    t_learner = TLearner().fit(data, CONFIG, 0)
    if kind == "T":
        return t_learner
    if kind == "X":
        return XLearner(t_learner).fit(data, CONFIG, 0)
    if kind == "forest":
        return CausalForest(t_learner).fit(data, CONFIG, 0)
    return DRLearner(t_learner, cross_fit_propensity(data, CONFIG, 0)).fit(data, CONFIG, 0)


@pytest.mark.parametrize("kind", ["T", "X", "DR", "forest"])
def test_a_known_effect_is_recovered(kind):
    data, _ = world()
    fresh, effect = world(20_000, seed=9)
    found = build(kind, data).predict(fresh.x).effect
    assert np.corrcoef(found, effect)[0, 1] > 0.85
    assert found.mean() == pytest.approx(effect.mean(), abs=0.015)


@pytest.mark.parametrize("kind", ["T", "X", "DR"])
def test_shuffled_treatment_labels_give_no_effect(kind):
    data, _ = world(shuffle=True)
    fresh, effect = world(20_000, seed=9)
    found = build(kind, data).predict(fresh.x).effect
    assert abs(found.mean()) < 0.015
    assert abs(np.corrcoef(found, effect)[0, 1]) < 0.4


def test_our_dr_learner_agrees_with_econml():
    from econml.dr import DRLearner as EconmlDR
    from lightgbm import LGBMClassifier, LGBMRegressor

    data, _ = world(40_000)
    fresh, _ = world(10_000, seed=9)
    ours = build("DR", data).predict(fresh.x).effect
    small = {"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 200}
    final = {"n_estimators": 40, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 1000}
    quiet = {"verbose": -1, "n_jobs": 4}
    theirs = EconmlDR(
        model_propensity=LGBMClassifier(**small, **quiet),
        model_regression=LGBMRegressor(**small, **quiet),
        model_final=LGBMRegressor(**final, **quiet),
        cv=2,
        random_state=0,
    )
    theirs.fit(data.y, data.t, X=data.x)
    reference = theirs.effect(fresh.x).ravel()
    assert np.corrcoef(ours, reference)[0, 1] > 0.9
    assert ours.mean() == pytest.approx(reference.mean(), abs=0.01)


def test_duplicates_of_a_customer_share_a_fold():
    ids = np.random.default_rng(0).integers(-(2**62), 2**62, 5_000)
    fold = customer_folds(np.r_[ids, ids], 3, seed=1)
    assert (fold[:5_000] == fold[5_000:]).all()
    assert np.bincount(fold).min() > 3_000


def test_calibration_repairs_a_wrong_scale():
    data, effect = world(200_000)
    p0 = 0.3 + 0.2 * data.x[:, 1]
    wrong = Prediction((p0**2).astype(np.float32), (3 * effect + 0.1).astype(np.float32))
    tool = Calibrator.fit(wrong, data.y, data.t)
    fixed = tool.apply(wrong)
    assert np.abs(fixed.effect - effect).mean() < 0.02
    assert np.abs(fixed.p0 - p0).mean() < 0.02
    crossed = cross_calibrate(wrong, data.y, data.t, data.customer)
    assert np.abs(crossed.effect - effect).mean() < 0.02


def test_probabilities_stay_between_zero_and_one():
    p = Prediction(np.array([0.01, 0.99]), np.array([-0.5, 0.5]))
    assert ((p.p1 >= 0) & (p.p1 <= 1)).all()
