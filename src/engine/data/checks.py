"""Run the SQL files on a prepared table. Each check returns name, observed, expected, passed."""

from __future__ import annotations

from string import Template
from typing import TYPE_CHECKING, Any

from engine.config import DatasetConfig
from engine.paths import SQL

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession


def parameters(config: DatasetConfig) -> dict[str, str]:
    want = config.expected
    shares = config.split
    return {
        "treatment": config.treatment,
        "expected_rows": str(want.rows),
        "treated_share": str(want.treated_share),
        "unique_rows": "NULL" if want.unique_feature_rows is None else str(want.unique_feature_rows),
        "rate_rows": ", ".join(f"({g}, '{c}', {r}, {t})" for g, c, r, t in want.rates),
        "label_count": str(len(config.labels)),
        "label_stack": ", ".join(f"'{c}', CAST({c} AS INT)" for c in config.labels),
        "funnel_broken": " OR ".join(f"{a} > {b}" for a, b in config.funnel.items()) or "false",
        "control_exposed": " OR ".join(f"{c} = 1" for c in config.control_never) or "false",
        "share_rows": ", ".join(
            f"('{name}', {getattr(shares, name) / 100})" for name in ("train", "validation", "test")
        ),
        "group_feature": config.report.group_feature,
        "outcome": config.report.outcome,
        "voucher_eur": str(config.report.voucher_eur),
    }


def query(kind: str, name: str, config: DatasetConfig) -> str:
    text = (SQL / kind / f"{name}.sql").read_text(encoding="utf-8")
    return Template(text).substitute(parameters(config))


def run_checks(spark: SparkSession, events: DataFrame, config: DatasetConfig) -> list[dict[str, Any]]:
    events.createOrReplaceTempView("events")
    results = []
    for path in sorted((SQL / "checks").glob("*.sql")):
        for row in spark.sql(query("checks", path.stem, config)).collect():
            # A NULL comparison means the group was missing, which is a failure too.
            results.append({**row.asDict(), "passed": bool(row["passed"]), "file": path.name})
    return results


def run_report(spark: SparkSession, events: DataFrame, config: DatasetConfig) -> list[dict[str, Any]]:
    events.createOrReplaceTempView("events")
    rows = spark.sql(query("reports", "effect_per_euro", config)).collect()
    return [row.asDict() for row in rows]
