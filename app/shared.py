"""What all dashboard pages share: the shop, the settings and the current plan."""

from __future__ import annotations

import os

import numpy as np
import streamlit as st

from engine.optimize.planner import Plan
from engine.paths import ROOT
from engine.service import PlanRequest, PlanStore, Shop

APPROACHES = {"two_step": "Two-step", "profit_trained": "Profit-trained"}


@st.cache_resource(show_spinner="Training the models on the simulated test, about 15 seconds…")
def get_shop() -> Shop:
    size = int(os.environ.get("ENGINE_DEMO_CUSTOMERS", 0))
    return Shop(**({"customers": size, "experiment": 4 * size} if size else {}))


@st.cache_resource
def get_store() -> PlanStore:
    return PlanStore(os.environ.get("ENGINE_DB", str(ROOT / "plans.db")))


@st.cache_data(max_entries=200, show_spinner="Finding the best plan…")
def get_plan(request: PlanRequest, model_version: str) -> Plan:
    return get_shop().plan(request)


@st.cache_data(max_entries=30, show_spinner=False)
def get_curve(request: PlanRequest, model_version: str, top: float) -> list[dict[str, float]]:
    """Expected profit for budgets from zero to the cost of contacting everyone."""
    shop, rows = get_shop(), []
    for budget in np.linspace(0, top, 16):
        changed = PlanRequest(**(vars(request) | {"budget_eur": float(budget)}))
        found = shop.plan(changed, compare=False)
        rows.append(
            {
                "budget": round(float(budget)),
                "low": found.profit.low,
                "high": found.profit.high,
                "profit": found.profit.value,
            }
        )
    return rows


def settings() -> PlanRequest:
    """The sidebar. It stays the same on every page, so all pages describe one plan."""
    shop = get_shop()
    top = int(np.ceil(shop.full_budget() / 1000) * 1000)
    with st.sidebar:
        st.header("Your rules")
        budget = st.slider(
            "Budget (€)",
            0,
            top,
            20_000 if top > 40_000 else top // 4,
            step=max(top // 150, 1) if top < 20_000 else 500,
            format="€%,d",
            key="budget",
            help="Expected voucher and message costs never go above this.",
        )
        change = st.slider(
            "Margin per order, change (%)",
            -50,
            50,
            0,
            step=5,
            key="margin",
            help=f"Today an order earns €{shop.margin_eur.mean():.2f} on average.",
        )
        vouchers = st.pills(
            "Voucher values",
            shop.levels_eur,
            default=shop.levels_eur,
            selection_mode="multi",
            format_func=lambda v: f"€{v:g}",
            key="vouchers",
            help="Only these values were tested, so only these can be planned.",
        )
        limit = st.number_input(
            "Most customers to contact",
            min_value=1,
            max_value=shop.customers,
            value=None,
            placeholder="No limit",
            key="limit",
        )
        control = st.slider(
            "Random control group (%)",
            5,
            30,
            10,
            key="control",
            help="These customers get nothing, so that you can measure the real effect later.",
        )
        approach = st.segmented_control(
            "Model",
            list(APPROACHES),
            default="two_step",
            format_func=APPROACHES.get,
            key="approach",
            help="Two-step predicts purchases first and then optimizes. The profit-trained model "
            "learns extra margin per euro directly. Its first use takes about 15 seconds.",
        )
        st.caption(
            f"Data layer: simulated. {shop.customers:,} invented customers, no real people. "
            f"Model {shop.model_version}."
        )
    if not vouchers:
        st.info("Choose at least one voucher value on the left.", icon=":material/info:")
        st.stop()
    return PlanRequest(
        budget_eur=float(budget),
        margin_factor=1 + change / 100,
        vouchers_eur=tuple(sorted(vouchers)),
        max_contacts=limit,
        control_share=control / 100,
        approach=approach or "two_step",
    )


def current() -> tuple[Shop, PlanRequest, Plan]:
    shop = get_shop()
    request: PlanRequest = st.session_state["request"]
    return shop, request, get_plan(request, shop.model_version)


def euro(value: float) -> str:
    return f"−€{-value:,.0f}" if round(value) < 0 else f"€{abs(value):,.0f}"


def interval(low: float, high: float) -> str:
    return f"95% interval: {euro(low)} to {euro(high)}"
