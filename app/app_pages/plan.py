import pandas as pd
import streamlit as st
from shared import current, euro, get_curve, get_store, interval

shop, request, plan = current()

st.title("Voucher plan")
if plan.recommended:
    st.success(
        f"Send {plan.solution.contacts:,} vouchers. Expected extra profit: "
        f"{euro(plan.profit.value)} after all costs.",
        title="Recommended",
        icon=":material/check_circle:",
    )
else:
    st.warning(plan.reason, title="Send nothing", icon=":material/block:")

counts = [int((plan.level == j + 1).sum()) for j in range(len(shop.levels_eur))]
with st.container(horizontal=True):
    st.metric(
        "Expected profit" if plan.recommended else "Measured profit of the best plan found",
        euro(plan.profit.value),
        interval(plan.profit.low, plan.profit.high),
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    st.metric(
        "Expected cost",
        euro(plan.cost),
        f"of {euro(request.budget_eur)} budget",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    st.metric(
        "Vouchers",
        f"{sum(counts):,}",
        ", ".join(f"{n:,} × €{v:g}" for v, n in zip(shop.levels_eur, counts, strict=True) if n)
        or "none",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    st.metric(
        "Control group",
        f"{int(plan.held_back.sum()):,}",
        "get nothing, chosen at random",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )

st.subheader("Approve and export")
rules_key = repr(request)
saved = st.session_state.get("saved", {})
if plan.solution.contacts == 0 or not plan.recommended:
    st.caption("There is nothing to approve while the recommendation is to send nothing.")
elif saved.get("rules") != rules_key:
    row = {"horizontal": True, "vertical_alignment": "bottom"}
    with st.form("approve", border=False), st.container(**row):
        name = st.text_input("Your name", max_chars=100, width=300)
        pressed = st.form_submit_button("Approve this plan", type="primary")
    if pressed and not name.strip():
        st.error("Enter your name. A plan needs a person who takes responsibility.")
    elif pressed:
        store = get_store()
        plan_id = store.save(shop, request, plan)
        store.approve(plan_id, name)
        st.session_state["saved"] = {"rules": rules_key, "id": plan_id}
        st.rerun()
else:
    record = get_store().get(saved["id"])
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"Approved by **{record['approved_by']}**, plan `{record['id']}`.")
        st.download_button(
            "Download customer list (CSV)",
            get_store().export(saved["id"], shop.levels_eur),
            f"plan_{saved['id']}.csv",
            "text/csv",
            icon=":material/download:",
        )

st.subheader("What would another budget bring?")
top = max(shop.full_budget(), request.budget_eur)
with st.skeleton(height=360):
    curve = pd.DataFrame(get_curve(request, shop.model_version, top))
    curve["interval"] = curve["high"] - curve["low"]
    best = curve.loc[curve["profit"].idxmax()]
    money = {"type": "value", "axisLabel": {"formatter": "euro"}}
    chart = {
        "tooltip": {"trigger": "axis", "valueFormatter": "euro"},
        "grid": {"left": 70, "right": 30, "top": 30, "bottom": 50},
        "dataset": {"source": curve},
        "xAxis": money
        | {"name": "Budget", "nameLocation": "middle", "nameGap": 32, "max": round(top)},
        "yAxis": money,
        "series": [
            {
                "type": "line",
                "name": "Low end",
                "encode": {"x": "budget", "y": "low"},
                "stack": "band",
                "stackStrategy": "all",
                "symbol": "none",
                "lineStyle": {"opacity": 0},
                "tooltip": {"show": False},
            },
            {
                "type": "line",
                "name": "95% interval",
                "encode": {"x": "budget", "y": "interval"},
                "stack": "band",
                "stackStrategy": "all",
                "symbol": "none",
                "lineStyle": {"opacity": 0},
                "areaStyle": {"opacity": 0.15, "color": "#257de0"},
                "tooltip": {"show": False},
            },
            {
                "type": "line",
                "name": "Expected profit",
                "encode": {"x": "budget", "y": "profit"},
                "symbol": "none",
                "color": "#257de0",
                "lineStyle": {"width": 2},
                "markLine": {
                    "symbol": "none",
                    "label": {"formatter": "Your budget"},
                    "data": [{"xAxis": request.budget_eur}],
                },
            },
        ],
    }
    st.echarts_chart(
        chart,
        height=360,
        alt=f"Expected profit is highest, {euro(best['profit'])}, at a budget of about "
        f"{euro(best['budget'])}",
    )
if best["profit"] > 0:
    st.caption(
        f"The shaded area is the 95% interval. Profit peaks at a budget of about "
        f"{euro(best['budget'])}. Above that, more budget does not add profit."
    )
