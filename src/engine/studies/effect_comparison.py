"""Phase 2, measurement: compare every ranking on the validation customers.

    uv run python -m engine.studies.effect_comparison

The outcome is always a conversion, also for models that learned from visits. The cost is one
redeemed voucher per conversion of a contacted customer. That is an assumption: Criteo has ads,
not vouchers. The deciding number was fixed in advance: extra conversions kept at half of the
full voucher spend, averaged over five seeds.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np

from engine.config import DatasetConfig, load_config, load_yaml
from engine.data import lake
from engine.evaluate.baselines import random_score
from engine.evaluate.bootstrap import event_weights, summarize
from engine.evaluate.calibration import effect_by_group, share_inside_interval
from engine.evaluate.uplift import (
    BudgetCurve,
    Events,
    RankedGroups,
    best_gains,
    budget_curve,
    rank_position,
)
from engine.models.base import Prediction, TrainingData
from engine.models.calibrate import cross_calibrate
from engine.models.dr_learner import cross_fit_propensity
from engine.models.gbm import BinnedTable
from engine.paths import RESULTS, ROOT
from engine.studies.effect_models import LABELS, folder, load_predictions

SPENDS = (0.25, 0.5, 0.75)
MODEL_NAMES = {"t": "T-learner", "x": "X-learner", "dr": "DR-learner", "forest": "Causal forest"}
REPEATS = 500


def as_prediction(p: dict[str, np.ndarray], model: str) -> Prediction:
    p0 = np.asarray(p["p0"])
    return Prediction(
        p0, np.asarray(p["p1"]) - p0 if model == "t" else np.asarray(p[f"effect_{model}"])
    )


def rankings(
    dataset: str, seed: int, split: str, n: int
) -> Iterator[tuple[str, str, str, np.ndarray]]:
    """Yield model, label it learned from, ranking rule, and score."""
    yield "Random", "nothing", "random", random_score(n, seed)
    for label in LABELS:
        p = load_predictions(dataset, seed, label, split)
        yield "Purchase probability", label, "likely buyers", np.asarray(p["response"])
        for key, name in MODEL_NAMES.items():
            if key != "t" and f"effect_{key}" not in p:
                continue
            prediction = as_prediction(p, key)
            yield name, label, "largest effect", prediction.effect
            yield name, label, "effect per voucher", prediction.per_cost()


def measures(curve: BudgetCurve) -> dict[str, float]:
    result = {f"kept_at_{int(100 * s)}": curve.extra_kept_at_spend(s) for s in SPENDS}
    result["customers_at_50"] = curve.customers_at_spend(0.5)
    result["kept_top20"] = curve.extra_kept_at_customers(0.2)
    result["vouchers_per_extra_sale_at_50"] = curve.vouchers_per_extra_sale(0.5)
    return result


def compare(
    config: DatasetConfig, split: str, seeds: list[int], outcome: str = "conversion"
) -> dict:
    table = lake.load(config, split)
    y, t = table.y[outcome], (table.t > 0).astype(np.int8)
    del table.x
    events = Events.of(y, t)
    weights = event_weights(events, REPEATS, seed=1)
    best = best_gains(y, t)
    rng = np.random.default_rng(2)
    points: dict[tuple, list[dict[str, float]]] = {}
    draws: dict[tuple, list[dict[str, float]]] = {}
    curves: dict[tuple, list[np.ndarray]] = {}
    for index, seed in enumerate(seeds):
        for model, label, rule, score in rankings(config.name, seed, split, len(y)):
            key = (model, label, rule)
            position = rank_position(score, seed)
            groups = RankedGroups.of(position, y, t)
            curve = budget_curve(position, events)
            qini, auuc = groups.gains()
            points.setdefault(key, []).append(
                measures(curve) | {"qini": qini / best[0], "auuc": auuc / best[1]}
            )
            kept = [curve.extra_kept_at_spend(s) for s in np.linspace(0, 1, 101)]
            curves.setdefault(key, []).append(np.array(kept))
            # Each resample also draws one seed, so the interval covers training luck as well.
            for w in weights[index :: len(seeds)]:
                qini, auuc = groups.resampled(rng).gains()
                draws.setdefault(key, []).append(
                    measures(budget_curve(position, events, w))
                    | {"qini": qini / best[0], "auuc": auuc / best[1]}
                )
    rows = []
    for key, by_seed in points.items():
        row: dict = {
            "model": key[0],
            "learned_from": key[1],
            "ranking": key[2],
            "seeds": len(by_seed),
        }
        for name in by_seed[0]:
            row[name] = summarize(
                float(np.mean([p[name] for p in by_seed])), [d[name] for d in draws[key]]
            )
        row["per_seed_kept_at_50"] = [p["kept_at_50"] for p in by_seed]
        row["curve"] = np.mean(curves[key], axis=0).round(5).tolist()
        rows.append(row)
    rows.sort(key=lambda r: -r["kept_at_50"]["value"])
    return {
        "dataset": config.name,
        "layer": config.layer,
        "split": split,
        "outcome": outcome,
        "customers": len(y),
        "buyers": len(events.rows),
        "repeats": REPEATS,
        "rows": rows,
    }


def calibration(config: DatasetConfig, split: str, seed: int, outcome: str = "conversion") -> dict:
    """Predicted against observed effect in ten groups, before and after calibration."""
    table = lake.load(config, split)
    y, t = table.y[outcome], (table.t > 0).astype(np.int8)
    p = load_predictions(config.name, seed, outcome, split)
    result: dict[str, dict] = {}
    for key, name in MODEL_NAMES.items():
        if key != "t" and f"effect_{key}" not in p:
            continue
        before = as_prediction(p, key)
        after = cross_calibrate(before, y, t, table.customer)
        result[name] = {}
        for stage, prediction in (("before", before), ("after", after)):
            groups = effect_by_group(prediction.effect, y, t)
            result[name][stage] = {
                "groups": groups,
                "share_inside_interval": share_inside_interval(groups),
            }
    return result


def propensity_sensitivity(
    config: DatasetConfig, split: str, seed: int, outcome: str = "conversion"
) -> dict:
    """Does the tiny imbalance between the groups change the picture? Reweight and compare.

    A customer's chance of treatment is predicted from the features, by a model that did not
    see the customer. Weighting by one over that chance removes the imbalance.
    """
    table = lake.load(config, split)
    y, t = table.y[outcome], (table.t > 0).astype(np.int8)
    settings = load_yaml("models")
    binned = BinnedTable(table.x, config.features, settings["threads"])
    data = TrainingData(table.x, binned, t, y, table.customer)
    chance = np.clip(cross_fit_propensity(data, settings, seed), 0.01, 0.99)
    plain, weighted = Events.of(y, t), Events.of(y, t, chance)
    rows = []
    for model, label, rule, score in rankings(config.name, seed, split, len(y)):
        position = rank_position(score, seed)
        rows.append(
            {
                "model": model,
                "learned_from": label,
                "ranking": rule,
                "plain": budget_curve(position, plain).extra_kept_at_spend(0.5),
                "weighted": budget_curve(position, weighted).extra_kept_at_spend(0.5),
            }
        )
    return {"seed": seed, "rows": rows}


def log_to_mlflow(config: DatasetConfig, result: dict) -> None:
    """One MLflow run per model, label and seed, with data hash, seed and settings."""
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(f"{config.name}-effect-models")
    for row in result["rows"]:
        for seed, kept in enumerate(row["per_seed_kept_at_50"]):
            with mlflow.start_run(run_name=f"{row['model']} / {row['learned_from']} / seed {seed}"):
                params = {k: row[k] for k in ("model", "learned_from", "ranking")}
                meta_file = folder(config.name, seed, row["learned_from"]) / "meta.json"
                if meta_file.exists():
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    params |= {f"response_{k}": v for k, v in meta["settings"]["response"].items()}
                    params |= {"data_sha256": meta["source_sha256"], "train_rows": meta["rows"]}
                mlflow.log_params(params | {"seed": seed, "split": result["split"]})
                mlflow.log_metric("extra_kept_at_half_spend", kept)


def main() -> None:
    config = load_config("criteo")
    seeds = load_yaml("models")["seeds"]
    result = compare(config, "validation", seeds)
    result["calibration"] = calibration(config, "validation", seeds[0])
    result["sensitivity"] = propensity_sensitivity(config, "validation", seeds[0])
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "effect_models_validation.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    for r in result["rows"]:
        k = r["kept_at_50"]
        print(
            f"{r['model']:22}{r['learned_from']:12}{r['ranking']:20}"
            f"{k['value']:.3f} [{k['low']:.3f}, {k['high']:.3f}]"
            f"  top20 {r['kept_top20']['value']:.3f}  qini {r['qini']['value']:.4f}"
        )
    moved = [abs(r["weighted"] - r["plain"]) for r in result["sensitivity"]["rows"]]
    print(f"largest change with propensity weights: {max(moved):.4f}")
    log_to_mlflow(config, result)


if __name__ == "__main__":
    main()
