"""Phase 2, training: every effect model, on visits and on conversions, with five seeds.

    uv run python -m engine.studies.effect_models --seeds 0 1 2 3 4

One seed takes several minutes. Finished parts are kept, so an interrupted run continues.
Predictions are saved for the validation split only. The test split stays closed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine.config import DatasetConfig, load_config, load_yaml
from engine.data import lake
from engine.data.download import SOURCES
from engine.models.base import TrainingData, predict, save_boosters
from engine.models.dr_learner import DRLearner, cross_fit_propensity
from engine.models.forest import CausalForest
from engine.models.gbm import BinnedTable
from engine.models.response import ResponseModel
from engine.models.t_learner import TLearner
from engine.models.x_learner import XLearner
from engine.paths import MODELS, PREDICTIONS

LABELS = ("visit", "conversion")


def folder(dataset: str, seed: int, label: str) -> Path:
    return PREDICTIONS / dataset / f"seed{seed}" / label


def _save(target: Path, split: str, arrays: dict[str, np.ndarray]) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, values in arrays.items():
        np.save(target / f"{split}_{name}.npy", values.astype(np.float32))


def load_predictions(dataset: str, seed: int, label: str, split: str) -> dict[str, np.ndarray]:
    """All saved predictions: response, p0, p1, and one effect per model."""
    files = folder(dataset, seed, label).glob(f"{split}_*.npy")
    return {f.stem.removeprefix(f"{split}_"): np.load(f, mmap_mode="r") for f in files}


def _done(path: Path) -> bool:
    return path.exists()


def train_seed(config: DatasetConfig, seed: int) -> None:
    settings = load_yaml("models")
    pending = [
        label for label in LABELS if not _done(folder(config.name, seed, label) / "meta.json")
    ]
    if not pending:
        return
    start = time.perf_counter()
    table = lake.load(config, "train")
    binned = BinnedTable(table.x, config.features, settings["threads"])
    treated = (table.t > 0).astype(np.int8)
    held_out = lake.load(config, "validation").x
    print(
        f"seed {seed}: loaded {len(table):,} rows in {time.perf_counter() - start:.0f}s", flush=True
    )

    def data(label: str) -> TrainingData:
        return TrainingData(table.x, binned, treated, table.y[label], table.customer)

    propensity = cross_fit_propensity(data("visit"), settings, seed)
    for label in pending:
        start = time.perf_counter()
        d = data(label)
        seconds: dict[str, float] = {}

        def clock(name: str, since: float, seconds: dict[str, float] = seconds) -> float:
            now = time.perf_counter()
            seconds[name] = round(now - since, 1)
            return now

        mark = start
        response = ResponseModel().fit(d, settings, seed)
        mark = clock("response", mark)
        t_learner = TLearner().fit(d, settings, seed)
        mark = clock("T-learner", mark)
        x_learner = XLearner(t_learner).fit(d, settings, seed)
        mark = clock("X-learner", mark)
        dr_learner = DRLearner(t_learner, propensity).fit(d, settings, seed)
        mark = clock("DR-learner", mark)
        store = MODELS / config.name / f"seed{seed}" / label
        for name, model in (
            ("response", response),
            ("t", t_learner),
            ("x", x_learner),
            ("dr", dr_learner),
        ):
            save_boosters(model, store / name)  # type: ignore[arg-type]
        g = x_learner.treated_share
        arrays = {
            "response": response.predict(held_out),
            "p0": predict(t_learner.control, held_out),
            "p1": predict(t_learner.treated, held_out),
            "effect_x": g * predict(x_learner.from_control, held_out)
            + (1 - g) * predict(x_learner.from_treated, held_out),
            "effect_dr": predict(dr_learner.effect, held_out),
        }
        clock("prediction", mark)
        target = folder(config.name, seed, label)
        _save(target, "validation", arrays)
        meta = {
            "seed": seed,
            "label": label,
            "treated_share": g,
            "rows": len(table),
            "source_sha256": SOURCES[config.source].sha256,
            "settings": settings,
            "seconds": seconds,
        }
        (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"seed {seed} {label}: {seconds}", flush=True)


def train_forest(config: DatasetConfig, seed: int) -> None:
    """Separate from the others, because it needs only a sample of the training rows."""
    settings = load_yaml("models")
    share = min(1.0, 1.15 * settings["forest"]["rows"] / (0.6 * config.expected.rows))
    table, held_out = None, None
    for label in LABELS:
        target = folder(config.name, seed, label)
        if _done(target / "validation_effect_forest.npy") or not _done(target / "meta.json"):
            continue
        if table is None:
            table = lake.load(config, "train", fraction=share, seed=seed)
            held_out = lake.load(config, "validation").x
        assert held_out is not None
        start = time.perf_counter()
        # The forest needs no binned table and no purchase model, only the shared interface.
        d = TrainingData(
            table.x,
            None,  # type: ignore[arg-type]
            (table.t > 0).astype(np.int8),
            table.y[label],
            table.customer,
        )
        forest = CausalForest(None).fit(d, settings, seed)  # type: ignore[arg-type]
        effect = forest.effect(held_out)
        _save(target, "validation", {"effect_forest": effect})
        print(f"seed {seed} {label}: forest {time.perf_counter() - start:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="criteo")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--forest", action="store_true", help="train only the causal forests")
    args = parser.parse_args()
    config = load_config(args.dataset)
    for seed in args.seeds:
        (train_forest if args.forest else train_seed)(config, seed)


if __name__ == "__main__":
    main()
