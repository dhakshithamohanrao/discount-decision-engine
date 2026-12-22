"""Phase 5, simulator: does training for profit beat predicting first and optimizing second?

    uv run python -m engine.studies.simulator_profit

Both approaches learn from the same randomized test and plan for the same customers with the
same planner. They only differ in how they value a voucher. The true profit of both plans is
known, because the simulator knows every customer's real probabilities.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from engine.config import load_yaml
from engine.models.profit_learner import ProfitLearner
from engine.optimize.economics import economics
from engine.optimize.lagrangian import pick
from engine.optimize.planner import Evidence, Planner
from engine.optimize.rules import Rules
from engine.paths import DATA, RESULTS
from engine.simulate.customers import FEATURES
from engine.simulate.response import make_world
from engine.studies.simulator_gaps import SEEDS, build

SPENDS = (0.25, 0.5, 0.75)


def measure(name: str, seed: int) -> dict[str, Any]:
    config = load_yaml("simulator")
    world = make_world(name, config, seed)
    two_step, p = build(world, config, seed)
    e, people = world.experiment, world.customers
    levels, message = two_step.levels_eur, two_step.message_cost
    learner = ProfitLearner(config["models"]["profit"], levels, message, config["folds"], seed).fit(
        e.x, e.t, e.y, FEATURES
    )
    assert learner.out_of_fold is not None
    test = two_step.evidence
    tested = learner.euro_ratio(learner.out_of_fold, test.margin_eur)
    trained = Planner(
        Evidence(test.probabilities, test.t, test.y, test.margin_eur, tested), levels, message
    )
    ratio = learner.euro_ratio(learner.predict(people.x), people.margin_eur)
    truth = economics(world.truth, people.margin_eur, levels, message)
    everyone = float(truth.cost[:, two_step.best_single_level() - 1].sum())
    runs = []
    for share in SPENDS:
        rules = Rules(share * everyone)
        row: dict[str, Any] = {"spend": share, "budget_eur": rules.budget_eur}
        for key, planner, own in (("two_step", two_step, None), ("profit_trained", trained, ratio)):
            plan = planner.plan(
                p, people.margin_eur, rules, euro_ratio=own, control_share=0.0, compare=False
            )
            # The choice of customers is compared, so the evidence rule is reported separately.
            level = plan.solution.level
            row[key] = {
                "true_profit": float(pick(truth.profit, level).sum()),
                "true_cost": float(pick(truth.cost, level).sum()),
                "contacts": plan.solution.contacts,
                "recommended": plan.recommended,
                "promised": vars(plan.profit),
            }
        runs.append(row)
    return {"world": name, "seed": seed, "runs": runs}


def saved(name: str, seed: int) -> dict[str, Any]:
    path = DATA / "simulator" / f"profit_{name}_{seed}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(measure(name, seed)), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def difference(values: list[float]) -> dict[str, float]:
    """Mean over the simulated shops with a 95% t interval (4 degrees of freedom for 5 seeds)."""
    from scipy.stats import t

    v = np.asarray(values)
    half = float(t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return {"value": float(v.mean()), "low": float(v.mean()) - half, "high": float(v.mean()) + half}


def main() -> None:
    config = load_yaml("simulator")
    runs = [saved(name, seed) for name in config["worlds"] for seed in SEEDS]
    table = []
    for name in config["worlds"]:
        for i, spend in enumerate(SPENDS):
            rows = [r["runs"][i] for r in runs if r["world"] == name]
            line: dict[str, Any] = {"world": name, "spend": spend}
            for key in ("two_step", "profit_trained"):
                line[key] = float(np.mean([r[key]["true_profit"] for r in rows]))
                line[f"{key}_recommended"] = sum(r[key]["recommended"] for r in rows)
            line["difference"] = difference(
                [r["profit_trained"]["true_profit"] - r["two_step"]["true_profit"] for r in rows]
            )
            table.append(line)
            d = line["difference"]
            print(
                f"{name:10} spend {spend:.0%}  two-step {line['two_step']:8.0f}"
                f"  profit-trained {line['profit_trained']:8.0f}"
                f"  difference {d['value']:7.0f} [{d['low']:.0f}, {d['high']:.0f}]"
                f"  recommended {line['two_step_recommended']}/5"
                f" and {line['profit_trained_recommended']}/5"
            )
    result = {"layer": config["layer"], "seeds": len(SEEDS), "table": table, "runs": runs}
    (RESULTS / "simulator_profit.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
