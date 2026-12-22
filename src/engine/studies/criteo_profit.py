"""Phase 5, Criteo: the profit-trained model against the two-step engine.

    uv run python -m engine.studies.criteo_profit tune      # six validation runs per approach
    uv run python -m engine.studies.criteo_profit compare   # five seeds with the chosen settings
    uv run python -m engine.studies.criteo_profit test      # once, after decision record 004

Training uses only the training split. Settings are chosen on validation. The test split is
closed until the choices are written down, and the loader refuses it before that.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from engine.config import load_config, load_yaml
from engine.data import lake
from engine.evaluate.baselines import random_score
from engine.evaluate.bootstrap import event_weights, summarize
from engine.evaluate.uplift import Events, budget_curve, rank_position
from engine.models.base import Prediction, TrainingData
from engine.models.dr_learner import DRLearner, cross_fit_propensity
from engine.models.gbm import BinnedTable, predict
from engine.models.profit_learner import Step, sigmoid, train_step
from engine.paths import MODELS, RESULTS

APPROACHES = ("two_step", "profit")
NAMES = {
    "two_step": "Two-step engine",
    "profit": "Profit-trained model",
    "likely_buyers": "Likely buyers",  # from visits, the stronger version on validation
    "likely_buyers_conversions": "Likely buyers, learned from conversions",
    "random": "Random customers",
}
REPEATS = 1000
STORE = MODELS / "criteo_profit"


class Trainer:
    """Loads and bins the training rows once, and only if something still has to be trained."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.table: lake.Table | None = None
        self.propensity: dict[int, np.ndarray] = {}

    def _open(self) -> None:
        dataset = load_config("criteo")
        self.table = lake.load(dataset, "train")
        self.binned = BinnedTable(self.table.x, dataset.features, self.config["threads"])
        self.treated = self.table.t > 0

    def folder(self, approach: str, label: str, size: str, seed: int) -> Path:
        return STORE / f"{approach}_{label}_{size}_seed{seed}"

    def models(self, approach: str, label: str, size: str, seed: int) -> Path:
        """Train if needed, and return the folder with the finished model files."""
        folder = self.folder(approach, label, size, seed)
        if (folder / "done.json").exists():
            return folder
        if self.table is None:
            self._open()
        assert self.table is not None
        settings = self.config[approach] | self.config["sizes"][size]
        y, start = self.table.y[label], time.perf_counter()
        folder.mkdir(parents=True, exist_ok=True)
        if approach == "profit":
            rows = np.arange(len(y))
            step = train_step(self.binned, settings, self.treated, y, y * self.treated, rows, seed)
            step.booster.save_model(folder / "ratio.txt")
            extra = {"start": step.start}
        else:
            t = self.treated.astype(np.int8)
            data = TrainingData(self.table.x, self.binned, t, y, self.table.customer)
            sizes = self.config["sizes"][size]
            full = load_yaml("models")
            full |= {"response": settings, "effect": full["effect"] | sizes}
            if seed not in self.propensity:
                self.propensity = {seed: cross_fit_propensity(data, full, seed)}
            rows = np.flatnonzero(~self.treated)
            control = self.binned.train(settings, y[rows], rows=rows, seed=seed)
            learner = DRLearner(None, self.propensity[seed])  # type: ignore[arg-type]
            learner.fit(data, full, seed)
            control.save_model(folder / "control.txt")
            learner.effect.save_model(folder / "effect.txt")
            extra = {}
        seconds = round(time.perf_counter() - start, 1)
        (folder / "done.json").write_text(json.dumps(extra | {"seconds": seconds}))
        print(f"trained {folder.name} in {seconds}s", flush=True)
        return folder


def score(folder: Path, x: np.ndarray, threads: int) -> dict[str, np.ndarray]:
    """Expected extra purchases per redeemed voucher, and for two-step also the purchase rate."""
    if (folder / "ratio.txt").exists():
        start = json.loads((folder / "done.json").read_text())["start"]
        step = Step(lgb.Booster(model_file=folder / "ratio.txt"), start)
        return {"ratio": sigmoid(predict(step.booster, x, threads=threads) + start)}
    p0 = predict(lgb.Booster(model_file=folder / "control.txt"), x, threads=threads)
    effect = predict(lgb.Booster(model_file=folder / "effect.txt"), x, threads=threads)
    return {"ratio": Prediction(p0, effect).per_cost(), "p0": p0}


def tune(config: dict[str, Any]) -> dict[str, Any]:
    trainer = Trainer(config)
    for approach in APPROACHES:
        for label in config["labels"]:
            for size in config["sizes"]:
                trainer.models(approach, label, size, 0)
    trainer.table = None
    table = lake.load(load_config("criteo"), "validation")
    events = Events.of(table.y["conversion"], (table.t > 0).astype(np.int8))
    runs: list[dict[str, Any]] = []
    for approach in APPROACHES:
        for label in config["labels"]:
            for size in config["sizes"]:
                folder = trainer.folder(approach, label, size, 0)
                ratio = score(folder, table.x, config["threads"])["ratio"]
                curve = budget_curve(rank_position(ratio), events)
                kept = {f"{s:g}": curve.extra_kept_at_spend(s) for s in config["spends"]}
                runs.append({"approach": approach, "label": label, "size": size, "kept": kept})
                print(approach, label, size, {k: round(v, 4) for k, v in kept.items()}, flush=True)
    decide = f"{config['decide_at']:g}"
    chosen = {}
    for approach in APPROACHES:
        best = max((r for r in runs if r["approach"] == approach), key=lambda r: r["kept"][decide])
        chosen[approach] = {"label": best["label"], "size": best["size"]}
    return {"runs": runs, "chosen": chosen, "decided_at_spend": config["decide_at"]}


def compare(config: dict[str, Any], chosen: dict[str, Any], split: str) -> dict[str, Any]:
    trainer = Trainer(config)
    for seed in config["seeds"]:
        for approach in APPROACHES:
            trainer.models(approach, **chosen[approach], seed=seed)
    trainer.table = None
    table = lake.load(load_config("criteo"), split)
    events = Events.of(table.y["conversion"], (table.t > 0).astype(np.int8))
    weights = event_weights(events, REPEATS, seed=1)
    spends, seeds = config["spends"], config["seeds"]
    points: dict[str, list[list[float]]] = {name: [] for name in NAMES}
    draws: dict[str, list[list[float]]] = {name: [] for name in NAMES}
    curves: dict[str, list[np.ndarray]] = {name: [] for name in NAMES}
    grid = np.linspace(0, 1, 101)
    for index, seed in enumerate(seeds):
        two = score(trainer.folder("two_step", **chosen["two_step"], seed=seed), table.x, 8)
        own = score(trainer.folder("profit", **chosen["profit"], seed=seed), table.x, 8)
        likely = MODELS / "criteo" / f"seed{seed}" / "conversion" / "response" / "response.txt"
        scores = {
            "two_step": two["ratio"],
            "profit": own["ratio"],
            "likely_buyers": two["p0"],
            "likely_buyers_conversions": predict(lgb.Booster(model_file=likely), table.x),
            "random": random_score(len(table), seed),
        }
        for name, values in scores.items():
            position = rank_position(values, seed)
            curve = budget_curve(position, events)
            points[name].append([curve.extra_kept_at_spend(s) for s in spends])
            curves[name].append(np.array([curve.extra_kept_at_spend(s) for s in grid]))
            # All rankings share each resample and seed, so their differences are paired.
            for w in weights[index :: len(seeds)]:
                sample = budget_curve(position, events, w)
                draws[name].append([sample.extra_kept_at_spend(s) for s in spends])
        print(f"seed {seed} measured on {split}", flush=True)
    result: dict[str, Any] = {"split": split, "customers": len(table), "buyers": len(events.rows)}
    result |= {"chosen": chosen, "seeds": len(seeds), "repeats": REPEATS, "table": []}
    mean = {name: np.mean(points[name], axis=0) for name in NAMES}
    drawn = {name: np.array(draws[name]) for name in NAMES}
    for i, spend in enumerate(spends):
        row: dict[str, Any] = {"spend": spend}
        for name in NAMES:
            row[name] = summarize(mean[name][i], drawn[name][:, i])
        for other in ("two_step", "likely_buyers"):
            row[f"profit_minus_{other}"] = summarize(
                mean["profit"][i] - mean[other][i], drawn["profit"][:, i] - drawn[other][:, i]
            )
        row["two_step_minus_likely_buyers"] = summarize(
            mean["two_step"][i] - mean["likely_buyers"][i],
            drawn["two_step"][:, i] - drawn["likely_buyers"][:, i],
        )
        result["table"].append(row)
    result["curves"] = {n: np.mean(c, axis=0).round(5).tolist() for n, c in curves.items()}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["tune", "compare", "test"])
    step = parser.parse_args().step
    config = load_yaml("profit")
    if step == "tune":
        result, name = tune(config), "criteo_profit_tuning"
    else:
        chosen = json.loads((RESULTS / "criteo_profit_tuning.json").read_text())["chosen"]
        split = "test" if step == "test" else "validation"
        result, name = compare(config, chosen, split), f"criteo_profit_{split}"
        for row in result["table"]:
            print(f"at {row['spend']:.0%} of the spend")
            for key, v in row.items():
                if key != "spend":
                    print(f"  {key:32}{v['value']:7.3f} [{v['low']:.3f}, {v['high']:.3f}]")
    (RESULTS / f"{name}.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
