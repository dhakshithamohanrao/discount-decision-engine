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


FIGURES = {"simulator_gaps": [simulator_budget, voucher_mix]}


def main() -> None:
    for source, charts in FIGURES.items():
        if (RESULTS / f"{source}.json").exists():
            for chart in charts:
                chart()
                print("drew", chart.__name__)


if __name__ == "__main__":
    main()
