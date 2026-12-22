# Discount decision engine

[![CI](https://github.com/dhakshithamohanrao/discount-decision-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/dhakshithamohanrao/discount-decision-engine/actions/workflows/ci.yml)

Decides who should get a voucher, how big it should be, and who should get nothing, so that a fixed budget creates the most extra profit.

**Status: phase 1 of 7 is done.** All 13,979,592 rows of the Criteo uplift dataset pass 13 SQL checks, and Spark and Polars agree on every count: [data report](reports/data_report_criteo.md). The effect models are next.

## Quick start

You need [uv](https://docs.astral.sh/uv/). Java 17 is fetched into the project folder if it is missing. The last command downloads the data, runs the Spark job and writes the data report. On a computer with little free memory, set `ENGINE_SPARK_CORES=2`, `ENGINE_SPARK_MEMORY=900m` and `POLARS_MAX_THREADS=4` first.

```
git clone https://github.com/dhakshithamohanrao/discount-decision-engine.git
cd discount-decision-engine
uv sync --all-extras
uv run engine data
```

## Author

Dhakshitha Mohan Rao. Code: [MIT](LICENSE). The datasets are not included and keep their own terms: Criteo uplift is CC BY-NC-SA 4.0.
