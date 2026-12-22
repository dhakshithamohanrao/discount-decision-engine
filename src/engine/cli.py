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


def main() -> None:
    parser = argparse.ArgumentParser(prog="engine", description="Discount decision engine")
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("data", help=data.__doc__)
    p.add_argument("datasets", nargs="*", default=["hillstrom", "criteo"])
    p.add_argument("--force", action="store_true", help="run the Spark job again")
    p.add_argument("--resume", action="store_true", help="reuse finished parts of the report")
    p.set_defaults(run=data)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
