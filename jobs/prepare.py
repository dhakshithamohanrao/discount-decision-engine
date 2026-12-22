"""PySpark job: raw CSV in, clean and split Parquet out.

    uv run python jobs/prepare.py --dataset criteo

The steps are: read with a fixed schema, derive numeric columns, remove invalid rows and count
them, add the split by feature hash, and write Parquet partitioned by split.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from engine.config import DatasetConfig, load_config
from engine.data.download import SOURCES, download
from engine.data.schema import raw_schema
from engine.data.spark import spark_session
from engine.data.split import add_split
from engine.paths import LAKE

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession


def read_header(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:  # type: ignore[operator]
        return [c.strip().strip('"') for c in stream.readline().split(",")]


def clean(frame: DataFrame, config: DatasetConfig) -> tuple[DataFrame, DataFrame]:
    """Return valid rows and rejected rows."""
    from pyspark.sql import functions as sf

    for column, expression in config.derive.items():
        frame = frame.withColumn(column, sf.expr(expression))
    keep = [*config.features, config.treatment, *config.labels, *config.extra]
    valid = sf.lit(True)
    for column in keep:
        valid = valid & sf.col(column).isNotNull()
    for column in config.features:
        valid = valid & ~sf.isnan(sf.col(column).cast("double"))
    for label in config.labels:
        valid = valid & sf.col(label).isin(0, 1)
    valid = valid & (sf.col(config.treatment) >= 0)
    ok = sf.coalesce(valid, sf.lit(False))
    frame = frame.select(*keep, ok.alias("_ok"))
    return frame.where("_ok").drop("_ok"), frame.where("not _ok").drop("_ok")


def prepare(spark: SparkSession, config: DatasetConfig, source: Path, target: Path) -> dict:
    from pyspark.sql import functions as sf

    start = time.perf_counter()
    raw = spark.read.csv(
        str(source),
        header=True,
        schema=raw_schema(config, read_header(source)),
        mode="FAILFAST",
        enforceSchema=False,
    )
    good, bad = clean(raw, config)
    good = add_split(good, config)
    for column in config.features:
        good = good.withColumn(column, sf.col(column).cast("float"))
    for column in [config.treatment, *config.labels]:
        good = good.withColumn(column, sf.col(column).cast("tinyint"))
    # One gzip file is one Spark task. Spreading rows here lets the other cores do the writing.
    good = good.repartition(sum(config.files_per_split.values()), "feature_hash")
    good.write.mode("overwrite").partitionBy("split").parquet(str(target))
    plan = good._jdf.queryExecution().explainString(  # type: ignore[operator]
        spark._jvm.org.apache.spark.sql.execution.ExplainMode.fromString("formatted")  # type: ignore[union-attr]
    )
    written = spark.read.parquet(str(target)).count()
    rejected = 0 if written == config.expected.rows else bad.count()
    return {
        "dataset": config.name,
        "source_sha256": SOURCES[config.source].sha256,
        "rows_written": written,
        "rows_rejected": rejected,
        "seconds": round(time.perf_counter() - start, 1),
        "query_plan": plan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="criteo")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--memory", default="2g")
    parser.add_argument("--ui", action="store_true", help="serve the Spark page on port 4040")
    args = parser.parse_args()
    config = load_config(args.dataset)
    source = download(config.source)
    spark = spark_session(
        f"prepare-{config.name}", cores=args.cores, memory=args.memory, ui=args.ui
    )
    try:
        result = prepare(spark, config, source, LAKE / config.name)
    finally:
        if not args.ui:
            spark.stop()
    (LAKE / f"{config.name}_prepare.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print({k: v for k, v in result.items() if k != "query_plan"})
    if args.ui:
        input("Spark page: http://localhost:4040. Press Enter to stop. ")
        spark.stop()


if __name__ == "__main__":
    main()
