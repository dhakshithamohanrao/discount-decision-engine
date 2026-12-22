"""Phase 3: how much profit is lost to wrong predictions, and how much to the solver?

    uv run python -m engine.studies.simulator_gaps

All four worlds are reported, whatever they show. "True" numbers use the simulator's hidden
probabilities, which the models never see.
"""

from __future__ import annotations

import json

import numpy as np

from engine.config import load_yaml
from engine.models.voucher import VoucherModel
from engine.optimize.economics import Economics, economics
from engine.optimize.exact import solve_exact
from engine.optimize.lagrangian import pick, solve
from engine.optimize.planner import Evidence, Planner, fill_in_order
from engine.optimize.rules import Rules
from engine.paths import DATA, RESULTS
from engine.simulate.customers import AGE_GROUPS, FEATURES, REGIONS
from engine.simulate.response import World, customer_groups, make_world

BUDGET = 20_000.0
SEEDS = range(5)


def build(world: World, config: dict, seed: int = 0) -> tuple[Planner, np.ndarray]:
    """Train on the randomized test only, then predict the new customers."""
    e = world.experiment
    model = VoucherModel(config["models"], len(config["levels_eur"]) + 1, config["folds"], seed)
    model.fit(e.x, e.t, e.y, FEATURES)
    assert model.out_of_fold is not None
    evidence = Evidence(model.out_of_fold, e.t, e.y, e.margin_eur)
    planner = Planner(evidence, config["levels_eur"], config["message_cost_eur"])
    return planner, model.predict(world.customers.x)


def solver_gap(e: Economics, seed: int, samples: int = 5, size: int = 2_000) -> list[float]:
    """Profit lost by the fast solver on random samples, in percent of the exact plan."""
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(samples):
        rows = rng.choice(len(e.cost), size, replace=False)
        sample = Economics(e.extra_margin[rows], e.cost[rows])
        budget = BUDGET * size / len(e.cost)
        exact = solve_exact(sample, budget).profit
        result.append(0.0 if exact <= 0 else 100 * (1 - solve(sample, budget).profit / exact))
    return result


def measure(name: str, seed: int) -> dict:
    config = load_yaml("simulator")
    world = make_world(name, config, seed)
    planner, p = build(world, config, seed)
    people = world.customers
    levels, message = planner.levels_eur, planner.message_cost
    truth = economics(world.truth, people.margin_eur, levels, message)
    guess = planner.economics(p, people.margin_eur)
    rules = Rules(BUDGET)
    allowed = rules.allowed(people.margin_eur, levels)

    def really(level: np.ndarray) -> float:
        return float(pick(truth.profit, level).sum())

    best = solve(truth, BUDGET, allowed=allowed)
    plan = planner.plan(p, people.margin_eur, rules, control_share=0.0)
    single = planner.best_single_level()
    baselines = {
        "random": fill_in_order(guess, None, single, allowed, rules),
        "likely buyers": fill_in_order(guess, p[:, 0], single, allowed, rules),
        "everyone": np.where(allowed[:, single - 1], single, 0),
        "no voucher": np.zeros(len(p), dtype=np.int64),
    }
    result: dict = {
        "world": name,
        "seed": seed,
        "best_possible": best.profit,
        "engine": really(plan.level),
        "engine_without_evidence_rule": really(plan.solution.level),
        "engine_promised": vars(plan.profit),
        "engine_true_cost": float(pick(truth.cost, plan.level).sum()),
        "recommended": plan.recommended,
        "reason": plan.reason,
        "solver_gap_pct": solver_gap(guess, seed),
        "baselines": {k: really(v) for k, v in baselines.items()},
        "baseline_costs": {k: float(pick(truth.cost, v).sum()) for k, v in baselines.items()},
        "best_single_level_eur": levels[single - 1],
    }
    if seed == 0:
        result["curve"] = budget_curve(planner, p, world, truth, guess)
        result["mix"] = mix(plan.solution.level, world, people)
    return result


def budget_curve(
    planner: Planner, p: np.ndarray, world: World, truth: Economics, guess: Economics
) -> list[dict]:
    """Expected and true profit for budgets from zero to the cost of contacting everyone."""
    margin = world.customers.margin_eur
    top = float(guess.cost[:, planner.best_single_level() - 1].sum())
    rows = []
    for budget in np.linspace(0, top, 31):
        plan = planner.plan(p, margin, Rules(float(budget)), control_share=0.0, compare=False)
        level = plan.solution.level
        rows.append(
            {
                "budget": float(budget),
                "spent": plan.solution.cost,
                "contacts": plan.solution.contacts,
                "profit": vars(plan.profit),
                "true_profit": float(pick(truth.profit, level).sum()),
                "best_profit": solve(truth, float(budget)).profit,
                "recommended": plan.recommended,
            }
        )
    return rows


def mix(level: np.ndarray, world: World, people) -> dict:  # type: ignore[no-untyped-def]
    """Who receives which voucher: by behaviour group, and by age and region for fairness."""

    def table(group: np.ndarray) -> dict[str, list[float]]:
        return {
            str(g): (np.bincount(level[group == g], minlength=4) / np.sum(group == g)).tolist()
            for g in np.unique(group)
        }

    return {
        "behaviour": table(customer_groups(world.truth)),
        "age": table(np.array(AGE_GROUPS)[people.age_group]),
        "region": table(np.array(REGIONS)[people.region]),
    }


def saved(name: str, seed: int) -> dict:
    """Keep each finished run, so an interrupted study continues where it stopped."""
    path = DATA / "simulator" / f"{name}_{seed}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(measure(name, seed)), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    config = load_yaml("simulator")
    jobs = [(name, seed) for name in config["worlds"] for seed in SEEDS]
    runs = [saved(name, seed) for name, seed in jobs]
    result = {"layer": config["layer"], "budget_eur": BUDGET, "runs": runs}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "simulator_gaps.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8", newline="\n"
    )
    for name in config["worlds"]:
        own = [r for r in runs if r["world"] == name]

        def mean(key: str, own: list[dict] = own) -> float:
            return float(np.mean([r[key] for r in own]))

        base = {
            k: round(float(np.mean([r["baselines"][k] for r in own]))) for k in own[0]["baselines"]
        }
        inside = sum(
            r["engine_promised"]["low"]
            <= r["engine_without_evidence_rule"]
            <= r["engine_promised"]["high"]
            for r in own
        )
        print(
            f"{name:10} best {mean('best_possible'):8.0f}  engine {mean('engine'):8.0f}"
            f"  without evidence rule {mean('engine_without_evidence_rule'):8.0f}"
            f"  solver gap {max(max(r['solver_gap_pct']) for r in own):.3f}%"
            f"  recommended {sum(r['recommended'] for r in own)}/5"
            f"  interval right {inside}/5  {base}"
        )


if __name__ == "__main__":
    main()
