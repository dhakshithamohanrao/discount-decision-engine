"""Command line: uv run engine <command>."""

from __future__ import annotations

import argparse
import subprocess
import sys

from engine.paths import LAKE, ROOT


def data(args: argparse.Namespace) -> None:
    """Download, prepare with Spark, run every check and write the data report."""
    from engine.data.report import main as report

    for name in args.datasets:
        if args.force or not (LAKE / f"{name}_prepare.json").exists():
            job = [sys.executable, str(ROOT / "jobs" / "prepare.py"), "--dataset", name]
            subprocess.run(job, check=True, cwd=ROOT)
        result = report(name, fresh=not args.resume)
        print(
            f"{name}: {len(result['checks'])} SQL checks passed, see reports/data_report_{name}.md"
        )


STUDIES = [
    ["engine.studies.effect_models"],
    ["engine.studies.effect_models", "--forest"],
    ["engine.studies.effect_comparison"],
    ["engine.studies.simulator_gaps"],
    ["engine.studies.simulator_profit"],
    ["engine.studies.criteo_profit", "tune"],
    ["engine.studies.criteo_profit", "compare"],
    ["engine.studies.criteo_profit", "test"],
    ["engine.studies.coupon_choice"],
]


def results(args: argparse.Namespace) -> None:
    """Redraw all charts and rewrite all tables from the saved results. Takes seconds."""
    from engine.figures import main as figures
    from engine.tables import main as tables

    figures()
    tables()


def reproduce(args: argparse.Namespace) -> None:
    """Run everything: data, training, studies, charts and tables. Takes a few hours."""
    subprocess.run([sys.executable, "-m", "engine.cli", "data"], check=True, cwd=ROOT)
    for study in STUDIES:
        print("==", *study, flush=True)
        subprocess.run([sys.executable, "-m", *study], check=True, cwd=ROOT)
    results(args)


def main() -> None:
    parser = argparse.ArgumentParser(prog="engine", description="Discount decision engine")
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("data", help=data.__doc__)
    p.add_argument("datasets", nargs="*", default=["hillstrom", "criteo"])
    p.add_argument("--force", action="store_true", help="run the Spark job again")
    p.add_argument("--resume", action="store_true", help="reuse finished parts of the report")
    p.set_defaults(run=data)
    commands.add_parser("results", help=results.__doc__).set_defaults(run=results)
    commands.add_parser("reproduce", help=reproduce.__doc__).set_defaults(run=reproduce)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
