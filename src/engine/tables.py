"""Write every number in the README and the reports from the saved results files.

Text between <!-- table:name --> and <!-- /table --> is replaced. Nobody types a result by hand,
so the documents cannot disagree with the results.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from engine.paths import REPORTS, RESULTS, ROOT

WORLDS = {
    "strong": "Strong effects",
    "weak": "Weak effects",
    "no_effect": "No effect",
    "noisy": "Noisy details, small test",
}


def load(name: str) -> Any:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def percent(v: dict[str, float], signed: bool = False) -> str:
    sign = "+" if signed else ""
    low, high = 100 * v["low"], 100 * v["high"]
    return f"{100 * v['value']:{sign}.1f} ({low:{sign}.1f} to {high:{sign}.1f})".replace("-", "−")


def euro(value: float) -> str:
    return f"{'−' if round(value) < 0 else ''}€{abs(value):,.0f}"


def markdown(header: list[str], rows: list[list[str]]) -> str:
    line = "|" + "---|" * len(header)
    return "\n".join(
        ["| " + " | ".join(header) + " |", line, *("| " + " | ".join(r) + " |" for r in rows)]
    )


def effect_models() -> str:
    """Every model, label and ranking on Criteo validation data."""
    rows = [
        [
            r["model"],
            r["learned_from"],
            r["ranking"],
            percent(r["kept_at_50"]),
            percent(r["kept_top20"]),
            f"{r['qini']['value']:.3f}",
            f"{r['auuc']['value']:.3f}",
        ]
        for r in load("effect_models_validation")["rows"]
    ]
    names = ["Model", "Learned from", "Ranking", "Kept at half the spend, %"]
    return markdown([*names, "Kept with the top 20% of customers, %", "Qini", "AUUC"], rows)


def final_test() -> str:
    return _spends("criteo_profit_test")


def final_validation() -> str:
    return _spends("criteo_profit_validation")


def _spends(name: str) -> str:
    rows = [
        [
            f"{r['spend']:.0%}",
            percent(r["profit"]),
            percent(r["two_step"]),
            percent(r["likely_buyers"]),
            percent(r["likely_buyers_conversions"]),
            percent(r["random"]),
            percent(r["profit_minus_two_step"], signed=True),
        ]
        for r in load(name)["table"]
    ]
    header = ["Voucher spend", "Profit-trained", "Two-step", "Likely buyers"]
    header += ["Likely buyers, from conversions", "Random"]
    return markdown([*header, "Profit-trained minus two-step"], rows)


def worlds() -> str:
    runs = load("simulator_gaps")["runs"]
    rows = []
    for key, name in WORLDS.items():
        own = [r for r in runs if r["world"] == key]

        def mean(get: Callable[[dict], float], own: list[dict] = own) -> str:
            return euro(sum(get(r) for r in own) / len(own))

        rows.append(
            [
                name,
                mean(lambda r: r["best_possible"]),
                mean(lambda r: r["engine"]),
                mean(lambda r: r["baselines"]["random"]),
                mean(lambda r: r["baselines"]["likely buyers"]),
                f"{sum(r['recommended'] for r in own)} of {len(own)}",
                f"{max(max(r['solver_gap_pct']) for r in own):.2f}%",
            ]
        )
    header = ["World", "Best possible", "Engine", "Random", "Likely buyers"]
    return markdown([*header, "Campaign recommended", "Largest solver gap"], rows)


def profit_worlds() -> str:
    rows = []
    for r in load("simulator_profit")["table"]:
        d = r["difference"]
        rows.append(
            [
                WORLDS[r["world"]],
                f"{r['spend']:.0%}",
                euro(r["two_step"]),
                euro(r["profit_trained"]),
                f"{euro(d['value'])} ({euro(d['low'])} to {euro(d['high'])})",
            ]
        )
    return markdown(["World", "Spend", "Two-step", "Profit-trained", "Difference"], rows)


def coupons() -> str:
    rows = []
    for name, r in load("coupon_choice_hillstrom")["scenarios"].items():

        def show(v: dict[str, float]) -> str:
            return f"{v['value']:.1f} ({v['low']:.1f} to {v['high']:.1f})".replace("-", "−")

        rows.append(
            [name.capitalize(), show(r["personal"]), show(r["single"]), show(r["difference"])]
        )
    header = ["Assumed cost", "Personal choice", "One e-mail for everybody", "Difference"]
    return markdown(header, rows)


def fairness() -> str:
    """Share of each age group and region that receives a voucher in the simulated shop."""
    mix = load("simulator_gaps")["runs"][0]["mix"]
    rows = [
        [title, name, f"{100 * (1 - shares[0]):.1f}%"]
        for key, title in (("age", "Age"), ("region", "Region"))
        for name, shares in mix[key].items()
    ]
    return markdown(["", "Group", "Receives a voucher"], rows)


TABLES = {
    f.__name__: f
    for f in (effect_models, final_test, final_validation, worlds, profit_worlds, coupons, fairness)
}
MARK = re.compile(r"(<!-- table:(\w+) -->\n).*?(<!-- /table -->)", re.S)


def fill(text: str) -> str:
    return MARK.sub(lambda m: f"{m[1]}{TABLES[m[2]]()}\n{m[3]}", text)


def main() -> None:
    for path in [ROOT / "README.md", ROOT / "README.de.md", *sorted(REPORTS.glob("*.md"))]:
        if path.exists():
            before = path.read_text(encoding="utf-8")
            after = fill(before)
            if after != before:
                path.write_text(after, encoding="utf-8", newline="\n")
                print("updated", path.name)


if __name__ == "__main__":
    main()
