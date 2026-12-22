"""Phase 6: personal choice between several treatments against the single best one for everybody.

    uv run python -m engine.studies.coupon_choice --dataset hillstrom

Every customer is judged by models that never saw them, and each policy is measured with the
doubly robust estimate on the randomized test. The two policies are compared on the same
customers. The test split is not used.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from engine.config import load_config, load_yaml
from engine.data import lake
from engine.models.voucher import VoucherModel
from engine.optimize.planner import Estimate, Evidence, Planner
from engine.paths import RESULTS


def study(name: str) -> dict[str, Any]:
    dataset, config = load_config(name), load_yaml("coupons")
    own = config[name]
    parts = [lake.load(dataset, split) for split in ("train", "validation")]
    x = np.concatenate([p.x for p in parts])
    t = np.concatenate([p.t for p in parts])
    y = np.concatenate([p.y[own["outcome"]] for p in parts])
    levels, worth = len(own["names"]), np.ones(len(t))
    tests = []
    for seed in config["seeds"]:
        model = VoucherModel(config["models"], levels + 1, config["folds"], seed)
        model.fit(x, t, y, dataset.features)
        assert model.out_of_fold is not None
        tests.append(Evidence(model.out_of_fold, t, y, worth))
    result: dict[str, Any] = {
        "dataset": name,
        "layer": dataset.layer,
        "outcome": own["outcome"],
        "customers": len(t),
        "names": own["names"],
        "group_sizes": np.bincount(t).tolist(),
        "rates": [float(y[t == g].mean()) for g in range(levels + 1)],
        "scenarios": {},
    }
    for scenario, cost in own["scenarios"].items():
        personal, same, mix = np.zeros(len(t)), np.zeros(len(t)), np.zeros(levels + 1)
        winners = []
        for test in tests:
            planner = Planner(test, cost["redeemed"], cost["sent"])
            profit = planner.economics(test.probabilities, worth).profit
            choice = np.where(profit.max(axis=1) > 0, profit.argmax(axis=1) + 1, 0)
            best = planner.best_single_level()
            winners.append(own["names"][best - 1])
            price = (cost["redeemed"], cost["sent"])
            personal += test.gain_scores(choice, *price) / len(tests)
            same += test.gain_scores(np.full(len(t), best), *price) / len(tests)
            mix += np.bincount(choice, minlength=levels + 1) / len(t) / len(tests)
        result["scenarios"][scenario] = {
            "costs": cost,
            "single_best": max(set(winners), key=winners.count),
            "personal_mix": mix.tolist(),
            # Net successes per 1,000 customers, compared with sending nothing.
            "personal": vars(Estimate.total(personal, 1000)),
            "single": vars(Estimate.total(same, 1000)),
            "difference": vars(Estimate.total(personal - same, 1000)),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="hillstrom", choices=["hillstrom", "mtlift"])
    name = parser.parse_args().dataset
    result = study(name)
    for scenario, r in result["scenarios"].items():
        print(f"{scenario:7} single best: {r['single_best']}  mix {np.round(r['personal_mix'], 2)}")
        for key in ("personal", "single", "difference"):
            v = r[key]
            print(f"   {key:11}{v['value']:7.2f} [{v['low']:.2f}, {v['high']:.2f}] per 1,000")
    (RESULTS / f"coupon_choice_{name}.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
