"""The demo shop behind the API and the dashboard, and the store that remembers every plan.

The shop is simulated. Its models are trained at start-up in a few seconds, always with the same
seed, so no model file has to be shipped and the same input always gives the same plan.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from engine import __version__
from engine.config import load_yaml
from engine.models.profit_learner import ProfitLearner
from engine.models.voucher import VoucherModel
from engine.optimize.planner import Evidence, Plan, Planner
from engine.optimize.rules import Rules
from engine.simulate.customers import FEATURES
from engine.simulate.response import make_world

APPROACHES = ("two_step", "profit_trained")


@dataclass(frozen=True)
class PlanRequest:
    budget_eur: float
    margin_factor: float = 1.0  # 1.1 means every order earns 10% more
    vouchers_eur: tuple[float, ...] = (5.0, 10.0, 15.0)
    max_contacts: int | None = None
    min_margin_after_voucher_eur: float = 0.0
    excluded_customers: tuple[int, ...] = ()
    control_share: float = 0.1
    approach: str = "two_step"  # or "profit_trained"


class Shop:
    """Simulated customers, a randomized test, and the models trained on that test."""

    def __init__(self, world: str = "strong", seed: int = 0, **changes: Any) -> None:
        self.config = load_yaml("simulator") | changes
        self.layer = self.config["layer"]
        self.seed = seed
        self.levels_eur = [float(v) for v in self.config["levels_eur"]]
        self.world = make_world(world, self.config, seed)
        test = self.world.experiment
        model = VoucherModel(
            self.config["models"], len(self.levels_eur) + 1, self.config["folds"], seed
        ).fit(test.x, test.t, test.y, FEATURES)
        assert model.out_of_fold is not None
        self.evidence = Evidence(model.out_of_fold, test.t, test.y, test.margin_eur)
        self.probabilities = model.predict(self.world.customers.x)
        self.margin_eur = self.world.customers.margin_eur
        recipe = json.dumps([self.config, world, seed, __version__], sort_keys=True)
        self.model_version = f"{__version__}-{hashlib.sha256(recipe.encode()).hexdigest()[:8]}"

    @property
    def customers(self) -> int:
        return len(self.margin_eur)

    def full_budget(self) -> float:
        """Cost of giving everyone the smallest voucher: a natural upper end for the budget."""
        e = Planner(self.evidence, self.levels_eur, self.config["message_cost_eur"]).economics(
            self.probabilities, self.margin_eur
        )
        return float(e.cost[:, 0].sum())

    @cached_property
    def profit_model(self) -> tuple[ProfitLearner, np.ndarray]:
        """The profit-trained model and its ratios for the customers. Trained when first used."""
        test, seed = self.world.experiment, self.seed
        settings, folds = self.config["models"]["profit"], self.config["folds"]
        message = self.config["message_cost_eur"]
        learner = ProfitLearner(settings, self.levels_eur, message, folds, seed)
        learner.fit(test.x, test.t, test.y, FEATURES)
        return learner, learner.predict(self.world.customers.x)

    def euro_ratio(self, request: PlanRequest) -> np.ndarray | None:
        """Extra margin per extra euro for every customer, or None for the two-step engine."""
        if request.approach == "two_step":
            return None
        learner, ratio = self.profit_model
        return learner.euro_ratio(ratio, self.margin_eur * request.margin_factor)

    def planner(self, margin_factor: float = 1.0, approach: str = "two_step") -> Planner:
        if approach not in APPROACHES:
            raise ValueError(f"approach must be one of {', '.join(APPROACHES)}")
        test = self.evidence
        margin = test.margin_eur * margin_factor
        ratio = None
        if approach == "profit_trained":
            learner, _ = self.profit_model
            assert learner.out_of_fold is not None
            ratio = learner.euro_ratio(learner.out_of_fold, margin)
        scaled = Evidence(test.probabilities, test.t, test.y, margin, ratio)
        return Planner(scaled, self.levels_eur, self.config["message_cost_eur"])

    def plan(self, request: PlanRequest, *, compare: bool = True) -> Plan:
        excluded = np.zeros(self.customers, dtype=bool)
        ids = np.asarray(request.excluded_customers, dtype=np.int64)
        if len(ids) and (ids.min() < 0 or ids.max() >= self.customers):
            raise ValueError(f"customer ids run from 0 to {self.customers - 1}")
        excluded[ids] = True
        rules = Rules(
            request.budget_eur,
            request.max_contacts,
            request.min_margin_after_voucher_eur,
            tuple(float(v) for v in request.vouchers_eur),
            excluded,
        )
        return self.planner(request.margin_factor, request.approach).plan(
            self.probabilities,
            self.margin_eur * request.margin_factor,
            rules,
            euro_ratio=self.euro_ratio(request),
            control_share=request.control_share,
            compare=compare,
        )


class NotApprovedError(PermissionError):
    """Somebody tried to export a plan that no person has approved."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS plans (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_version TEXT NOT NULL,
    data_layer TEXT NOT NULL,
    request TEXT NOT NULL,
    summary TEXT NOT NULL,
    levels BLOB NOT NULL,
    held_back BLOB NOT NULL,
    approved_by TEXT,
    approved_at TEXT
)
"""


class PlanStore:
    """SQLite: one row per plan with its model version, rules and approver."""

    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        with self._open() as db:
            db.execute(SCHEMA)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, shop: Shop, request: PlanRequest, plan: Plan) -> str:
        plan_id = uuid.uuid4().hex[:12]
        with self._open() as db:
            db.execute(
                "INSERT INTO plans VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                (
                    plan_id,
                    _now(),
                    shop.model_version,
                    shop.layer,
                    json.dumps(asdict(request)),
                    json.dumps(summarize_plan(shop, plan)),
                    plan.level.astype(np.uint8).tobytes(),
                    np.packbits(plan.held_back).tobytes(),
                ),
            )
        return plan_id

    def get(self, plan_id: str) -> dict[str, Any]:
        row = self._row(plan_id)
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "model_version": row["model_version"],
            "data_layer": row["data_layer"],
            "rules": json.loads(row["request"]),
            **json.loads(row["summary"]),
            "status": "approved" if row["approved_by"] else "waiting for approval",
            "approved_by": row["approved_by"],
            "approved_at": row["approved_at"],
        }

    def approve(self, plan_id: str, approver: str) -> dict[str, Any]:
        """Record who approved. The first approval stands and cannot be overwritten."""
        name = approver.strip()
        if not name:
            raise ValueError("an approval needs a name")
        self._row(plan_id)
        with self._open() as db:
            db.execute(
                "UPDATE plans SET approved_by = ?, approved_at = ?"
                " WHERE id = ? AND approved_by IS NULL",
                (name, _now(), plan_id),
            )
        return self.get(plan_id)

    def export(self, plan_id: str, levels_eur: list[float]) -> str:
        """CSV with every customer who gets a voucher and everyone in the control group."""
        row = self._row(plan_id)
        if not row["approved_by"]:
            raise NotApprovedError("a person has to approve this plan before it can be exported")
        level = np.frombuffer(row["levels"], dtype=np.uint8)
        held_back = np.unpackbits(np.frombuffer(row["held_back"], np.uint8), count=len(level))
        lines = ["customer_id,group,voucher_eur"]
        for i in np.flatnonzero((level > 0) | (held_back == 1)):
            if held_back[i]:
                lines.append(f"{i},control,0")
            else:
                lines.append(f"{i},voucher,{levels_eur[level[i] - 1]:g}")
        return "\n".join(lines) + "\n"

    def _row(self, plan_id: str) -> sqlite3.Row:
        with self._open() as db:
            row = db.execute("SELECT * FROM plans WHERE id = ?", (plan_id,)).fetchone()
        if row is None:
            raise KeyError(plan_id)
        return row


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def summarize_plan(shop: Shop, plan: Plan) -> dict[str, Any]:
    counts = np.bincount(plan.level, minlength=len(shop.levels_eur) + 1)
    return {
        "recommended": plan.recommended,
        "reason": plan.reason,
        "expected_cost_eur": round(plan.cost, 2),
        "expected_profit_eur": {k: round(v, 2) for k, v in vars(plan.profit).items()},
        "budget_price": round(plan.budget_price, 4),
        "contacts": int((plan.level > 0).sum()),
        "vouchers": {f"{v:g}": int(n) for v, n in zip(shop.levels_eur, counts[1:], strict=True)},
        "control_group": int(plan.held_back.sum()),
        "alternatives": [
            {
                "name": a.name,
                "contacts": a.contacts,
                "expected_cost_eur": round(a.cost, 2),
                "expected_profit_eur": {k: round(v, 2) for k, v in vars(a.profit).items()},
                "within_budget": a.within_budget,
            }
            for a in plan.alternatives
        ],
    }


def explain(shop: Shop, request: PlanRequest, plan: Plan) -> dict[str, dict[str, int]]:
    """Count customers by the reason for what they receive."""
    planner = shop.planner(request.margin_factor, request.approach)
    margin = shop.margin_eur * request.margin_factor
    e = planner.economics(shop.probabilities, margin, shop.euro_ratio(request))
    excluded = np.zeros(shop.customers, dtype=bool)
    excluded[list(request.excluded_customers)] = True
    rules = Rules(
        request.budget_eur,
        None,
        request.min_margin_after_voucher_eur,
        tuple(float(v) for v in request.vouchers_eur),
    )
    allowed = rules.allowed(margin, shop.levels_eur)
    worth_it = (np.where(allowed, e.profit, -np.inf) > 0).any(axis=1)
    hurts = (e.extra_margin[:, 0] <= 0) & ~worth_it
    reasons = {
        "Gets a voucher": plan.level > 0,
        "Random control group": plan.held_back,
        "Excluded by you": excluded,
        "Margin too small for any voucher": ~allowed.any(axis=1),
        "A voucher would not add purchases": hurts,
        "A voucher would cost more than it earns": ~worth_it,
        "Worth it, but the budget or contact limit is used up": np.ones(shop.customers, dtype=bool),
    }
    result: dict[str, dict[str, int]] = {}
    left = np.ones(shop.customers, dtype=bool)
    for name, group in reasons.items():
        rows = left & group
        result[name] = {"customers": int(rows.sum())}
        left &= ~group
    return result


def groups_by(shop: Shop, plan: Plan, feature: str, groups: int = 5) -> list[dict[str, Any]]:
    """Voucher shares and average predictions for equal groups of a customer detail."""
    values = shop.world.customers.x[:, FEATURES.index(feature)]
    edges = np.unique(np.quantile(values, np.linspace(0, 1, groups + 1)))
    place = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)
    p = shop.probabilities
    result = []
    for g in range(len(edges) - 1):
        rows = place == g
        counts = np.bincount(plan.level[rows], minlength=len(shop.levels_eur) + 1) / rows.sum()
        result.append(
            {
                "from": float(edges[g]),
                "to": float(edges[g + 1]),
                "customers": int(rows.sum()),
                "buys_without": float(p[rows, 0].mean()),
                "extra_with_smallest": float((p[rows, 1] - p[rows, 0]).mean()),
                **{f"€{v:g}": float(c) for v, c in zip(shop.levels_eur, counts[1:], strict=True)},
            }
        )
    return result
