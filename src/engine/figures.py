"""Charts for the README and the reports, drawn from the saved results files.

uv run python -m engine.figures
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

from engine.paths import IMAGES, RESULTS

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#b9d5f6", "#6ea9ea", "#1f5fa8"]  # one hue, light to dark: voucher size

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "savefig.dpi": 200,
        "savefig.facecolor": "white",
    }
)


def load(name: str) -> Any:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def titled(ax: Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="semibold", pad=26)
    ax.text(0, 1.025, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom")


def save(fig: plt.Figure, name: str) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / f"{name}.png", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def euros(value: float, _: object = None) -> str:
    return f"€{value / 1000:,.0f}K" if value else "€0"


def simulator_budget() -> None:
    """Profit for every budget in the strong world, with the point where more stops paying."""
    data = load("simulator_gaps")
    run = next(r for r in data["runs"] if r["world"] == "strong" and r["seed"] == 0)
    curve = run["curve"]
    x = [c["budget"] for c in curve]
    value = np.array([c["profit"]["value"] for c in curve])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    low = [c["profit"]["low"] for c in curve]
    high = [c["profit"]["high"] for c in curve]
    ax.fill_between(x, low, high, color=BLUE, alpha=0.12, linewidth=0, label="95% interval")
    ax.plot(x, [c["best_profit"] for c in curve], color=AQUA, label="Best possible plan")
    ax.plot(x, [c["true_profit"] for c in curve], color=ORANGE, label="Engine, true profit")
    ax.plot(x, value, color=BLUE, label="Engine, estimated profit")
    stop = x[int(np.argmax(value))]
    ax.axvline(stop, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(
        stop + 900,
        1_000,
        f"More budget stops paying\nat about {euros(stop)}",
        color=INK,
        fontsize=9,
    )
    ax.xaxis.set_major_formatter(FuncFormatter(euros))
    ax.yaxis.set_major_formatter(FuncFormatter(euros))
    ax.set_xlabel("Budget")
    ax.grid(axis="x", visible=False)
    ax.set_xlim(0, max(x))
    titled(
        ax,
        "Profit rises with the budget, then stops",
        "Simulated shop, strong effects, 100,000 customers",
    )
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncols=4, fontsize=9)
    save(fig, "simulator_budget_curve")


def voucher_mix() -> None:
    """Which behaviour group receives which voucher."""
    data = load("simulator_gaps")
    run = next(r for r in data["runs"] if r["world"] == "strong" and r["seed"] == 0)
    order = ["persuadable", "lost cause", "sure thing", "sleeping dog"]
    rows = [run["mix"]["behaviour"][g] for g in order]
    fig, ax = plt.subplots(figsize=(8, 3))
    left = np.zeros(len(order))
    for level, (color, name) in enumerate(zip(RAMP, ("€5", "€10", "€15"), strict=True), start=1):
        share = np.array([100 * r[level] for r in rows])
        ax.barh(order, share, left=left, color=color, height=0.5, label=name, edgecolor="white")
        left += share
    for y, total in enumerate(left):
        ax.text(total + 0.4, y, f"{total:.0f}%", va="center", fontsize=9.5)
    ax.invert_yaxis()
    ax.set_yticks(range(4), [g.capitalize() + "s" for g in order], color=INK)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", visible=False)
    ax.spines["bottom"].set_visible(False)
    titled(
        ax,
        "Persuadables are the most likely to get a voucher",
        "Share of each group that receives a voucher, €20,000 budget, simulated shop",
    )
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncols=3, fontsize=9)
    save(fig, "voucher_mix")


def model_ranking() -> None:
    """Every ranking on one number: extra conversions kept at half of the voucher spend."""
    data = load("effect_models_validation")
    rows = [r for r in data["rows"] if r["ranking"] != "largest effect"]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.2))
    for y, r in enumerate(rows):
        k = r["kept_at_50"]
        plain = r["model"] in ("Random", "Purchase probability")
        color = MUTED if plain else BLUE
        ax.plot([100 * k["low"], 100 * k["high"]], [y, y], color=color, alpha=0.4, linewidth=3)
        ax.plot(100 * k["value"], y, "o", color=color, markersize=8)
    names = [
        r["model"] if r["learned_from"] == "nothing" else f"{r['model']}, from {r['learned_from']}s"
        for r in rows
    ]
    ax.set_yticks(range(len(rows)), names, color=INK)
    ax.invert_yaxis()
    ax.axvline(50, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Extra conversions kept at half of the voucher spend, with 95% interval")
    titled(
        ax,
        "How much each ranking keeps at half the spend",
        f"Criteo validation data, {data['customers']:,} customers, five seeds",
    )
    save(fig, "model_ranking")


def model_budget_curves() -> None:
    data = load("effect_models_validation")
    best = next(r for r in data["rows"] if r["ranking"] == "effect per voucher")
    likely = next(r for r in data["rows"] if r["ranking"] == "likely buyers")
    chance = next(r for r in data["rows"] if r["ranking"] == "random")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.linspace(0, 100, 101)
    for row, color, name in (
        (best, BLUE, f"Most effect per voucher ({best['model']})"),
        (likely, ORANGE, "Likely buyers first"),
        (chance, MUTED, "Random order"),
    ):
        ax.plot(x, 100 * np.array(row["curve"]), color=color, label=name)
    percent = FuncFormatter(lambda v, _: f"{v:.0f}%")
    ax.xaxis.set_major_formatter(percent)
    ax.yaxis.set_major_formatter(percent)
    ax.set_xlabel("Share of the full voucher spend")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", visible=False)
    titled(ax, "Extra conversions kept for every budget", "Criteo validation data, five seeds")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncols=3, fontsize=9)
    save(fig, "model_budget_curves")


def calibration() -> None:
    """Predicted against observed effect in ten groups, before and after calibration."""
    data = load("effect_models_validation")["calibration"]["DR-learner"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharex=True, sharey=True)
    for ax, stage in zip(axes, ("before", "after"), strict=True):
        groups = data[stage]["groups"]
        x = 100 * np.array([g["predicted"] for g in groups])
        y = 100 * np.array([g["observed"] for g in groups])
        spread = 100 * np.array(
            [[g["observed"] - g["low"], g["high"] - g["observed"]] for g in groups]
        )
        top = 1.05 * max(x.max(), y.max())
        ax.plot([0, top], [0, top], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
        ax.errorbar(x, y, spread.T, fmt="o", color=BLUE, ecolor=RAMP[0], elinewidth=3, markersize=7)
        inside = round(10 * data[stage]["share_inside_interval"])
        ax.set_title(
            f"{stage.capitalize()} calibration: {inside} of 10 agree", loc="left", fontsize=11
        )
        ax.set_xlabel("Predicted extra conversions (points)")
    axes[0].set_ylabel("Observed (points)")
    save(fig, "calibration")


def simulator_profit() -> None:
    """True profit of the profit-trained plan minus the two-step plan, in every world."""
    data = load("simulator_profit")
    names = {"strong": "Strong effects", "weak": "Weak effects"}
    names |= {"no_effect": "No effect", "noisy": "Noisy details, small test"}
    fig, ax = plt.subplots(figsize=(8, 5))
    ticks, labels = [], []
    for i, row in enumerate(data["table"]):
        y = i + i // 3
        d = row["difference"]
        color = AQUA if d["low"] > 0 else ORANGE if d["high"] < 0 else MUTED
        ax.plot([d["low"], d["high"]], [y, y], color=color, alpha=0.4, linewidth=3)
        ax.plot(d["value"], y, "o", color=color, markersize=8)
        ticks.append(y)
        labels.append(f"{names[row['world']]}, {row['spend']:.0%} spend")
    ax.axvline(0, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.set_yticks(ticks, labels, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{'−' if v < 0 else ''}€{abs(v):,.0f}")
    )
    ax.set_xlabel("Difference in true profit, with 95% interval over five simulated shops")
    titled(
        ax,
        "Profit-trained model minus two-step engine",
        "Right of zero, training for profit earns more. Grey: no clear difference",
    )
    save(fig, "simulator_profit")


def coupon_choice() -> None:
    """Personal choice, one treatment for everybody, and their difference, per cost scenario."""
    data = load("coupon_choice_hillstrom")
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), sharex=True, sharey=True)
    for ax, (scenario, r) in zip(axes, data["scenarios"].items(), strict=True):
        for y, (key, color) in enumerate((("personal", BLUE), ("single", ORANGE))):
            v = r[key]
            ax.plot([v["low"], v["high"]], [y, y], color=color, alpha=0.4, linewidth=3)
            ax.plot(v["value"], y, "o", color=color, markersize=8)
        ax.axvline(0, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
        cost = 100 * r["costs"]["sent"]
        ax.set_title(
            f"{scenario.capitalize()} cost: {cost:.0f}% of a visit", loc="left", fontsize=11
        )
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([0, 1], ["Personal choice", "Best single e-mail"], color=INK)
    axes[0].set_ylim(1.6, -0.6)
    axes[1].set_xlabel("Net extra visits per 1,000 customers, with 95% interval (assumed costs)")
    save(fig, "coupon_choice")


def final_curves() -> None:
    """The final test: every budget on the left, the difference of both approaches on the right."""
    data = load("criteo_profit_test")
    percent = FuncFormatter(lambda v, _: f"{v:.0f}%")
    x = np.linspace(0, 100, 101)
    fig, (ax, right) = plt.subplots(1, 2, figsize=(10, 4.6), width_ratios=[1.7, 1])
    for name, color, label in (
        ("profit", AQUA, "Profit-trained model"),
        ("two_step", BLUE, "Two-step engine"),
        ("likely_buyers", ORANGE, "Likely buyers first"),
        ("random", MUTED, "Random order"),
    ):
        ax.plot(x, 100 * np.array(data["curves"][name]), color=color, label=label)
    ax.axvline(50, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.xaxis.set_major_formatter(percent)
    ax.yaxis.set_major_formatter(percent)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the full voucher spend")
    ax.grid(axis="x", visible=False)
    titled(ax, "Extra sales kept for every budget", f"Final test, {data['customers']:,} customers")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncols=2, fontsize=9)
    for y, row in enumerate(data["table"]):
        d = row["profit_minus_two_step"]
        right.plot([100 * d["low"], 100 * d["high"]], [y, y], color=MUTED, alpha=0.4, linewidth=3)
        right.plot(100 * d["value"], y, "o", color=MUTED, markersize=8)
    right.axvline(0, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    right.set_yticks(range(3), [f"{r['spend']:.0%} spend" for r in data["table"]], color=INK)
    right.set_ylim(2.6, -0.6)
    right.grid(axis="y", visible=False)
    right.set_xlabel("Percentage points")
    titled(right, "No clear winner", "Profit-trained minus two-step, 95% interval")
    fig.tight_layout()
    save(fig, "final_test")


FIGURES = {
    "criteo_profit_test": [final_curves],
    "coupon_choice_hillstrom": [coupon_choice],
    "simulator_gaps": [simulator_budget, voucher_mix],
    "effect_models_validation": [model_ranking, model_budget_curves, calibration],
    "simulator_profit": [simulator_profit],
}


def main() -> None:
    for source, charts in FIGURES.items():
        if (RESULTS / f"{source}.json").exists():
            for chart in charts:
                chart()
                print("drew", chart.__name__)


if __name__ == "__main__":
    main()
