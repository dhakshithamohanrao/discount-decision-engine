import pandas as pd
import streamlit as st
from shared import current

from engine.service import explain, groups_by

shop, request, plan = current()

st.title("Why these customers?")
st.markdown(
    "A voucher is worth sending only if it brings more margin than it costs. Customers who would "
    "buy anyway also redeem it, so they cost money and add nothing."
)
reasons = pd.DataFrame(
    [{"Reason": k, "Customers": v["customers"]} for k, v in explain(shop, request, plan).items()]
)
reasons = reasons[reasons["Customers"] > 0]
st.subheader("What each customer gets, and why")
if not plan.recommended:
    st.caption("The recommendation is to send nothing, so nobody receives a voucher in this plan.")
st.echarts_chart(
    {
        "tooltip": {"valueFormatter": "localized"},
        "grid": {"left": 330, "right": 70, "top": 10, "bottom": 10},
        "dataset": {"source": reasons},
        "xAxis": {"type": "value", "show": False},
        "yAxis": {
            "type": "category",
            "inverse": True,
            "axisLabel": {"width": 310, "overflow": "break"},
        },
        "series": [
            {
                "type": "bar",
                "encode": {"x": "Customers", "y": "Reason"},
                "barMaxWidth": 22,
                "label": {"show": True, "position": "right", "formatter": "localized"},
            }
        ],
    },
    height=60 + 38 * len(reasons),
    alt=f"Most common reason: {reasons.sort_values('Customers').iloc[-1]['Reason']}",
)

st.subheader("Who receives which voucher")
labels = {
    "past_voucher_share": "Past voucher use",
    "basket_eur": "Basket size",
    "orders_per_year": "Orders per year",
    "recency_days": "Days since last order",
    "email_open_rate": "E-mails opened",
    "margin_rate": "Margin rate",
}
feature = st.segmented_control(
    "Group customers by",
    list(labels),
    default="past_voucher_share",
    format_func=labels.get,
    required=True,
)
percent = feature in ("past_voucher_share", "email_open_rate", "margin_rate")


def edge(v: float) -> str:
    if percent:
        return f"{100 * v:.0f}%"
    return f"€{v:.0f}" if feature == "basket_eur" else f"{v:.1f}" if v < 10 else f"{v:.0f}"


groups = pd.DataFrame(groups_by(shop, plan, feature))
groups.insert(
    0,
    "Group",
    [f"{edge(a)} to {edge(b)}" for a, b in zip(groups["from"], groups["to"], strict=True)],
)
vouchers = [f"€{v:g}" for v in shop.levels_eur]
st.echarts_chart(
    {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {"left": 60, "right": 20, "top": 40, "bottom": 40},
        "dataset": {"source": groups[["Group", *vouchers]]},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
        "series": [
            {
                "type": "bar",
                "name": v,
                "stack": "all",
                "encode": {"x": "Group", "y": v},
                "color": shade,
                "barMaxWidth": 48,
            }
            for v, shade in zip(vouchers, ("#9cc4f2", "#4a90e2", "#1f5fa8"), strict=False)
        ],
    },
    height=300,
    alt=f"Share of customers with a voucher by {labels[feature].lower()}",
)
st.dataframe(
    groups[["Group", "customers", "buys_without", "extra_with_smallest", *vouchers]],
    hide_index=True,
    column_config={
        "customers": st.column_config.NumberColumn("Customers", format="localized"),
        "buys_without": st.column_config.NumberColumn("Buy without a voucher", format="percent"),
        "extra_with_smallest": st.column_config.NumberColumn(
            f"Extra buyers with {vouchers[0]}", format="percent"
        ),
        **{v: st.column_config.NumberColumn(f"Get {v}", format="percent") for v in vouchers},
    },
    alt="Purchase chance, voucher effect and voucher shares per customer group",
)
st.caption("The purchase chances are predictions from the models, not observed values.")
