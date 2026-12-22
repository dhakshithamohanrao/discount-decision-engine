import altair as alt
import pandas as pd
import streamlit as st
from shared import current, euro

shop, request, plan = current()

st.title("Compare with simple alternatives")
names = {
    "random": "Random customers",
    "likely buyers": "Likely buyers",
    "everyone": "Everyone",
    "no voucher": "No voucher",
}
rows = [
    {
        "Plan": "Engine",
        "Vouchers": int((plan.level > 0).sum()),
        "Cost": plan.cost,
        "Expected profit": plan.profit.value if plan.recommended else 0.0,
        "Low": plan.profit.low if plan.recommended else 0.0,
        "High": plan.profit.high if plan.recommended else 0.0,
        "Within budget": True,
    }
]
for a in plan.alternatives:
    rows.append(
        {
            "Plan": names[a.name],
            "Vouchers": a.contacts,
            "Cost": a.cost,
            "Expected profit": a.profit.value,
            "Low": a.profit.low,
            "High": a.profit.high,
            "Within budget": a.within_budget,
        }
    )
table = pd.DataFrame(rows).round(0)
rival = table.iloc[1:].sort_values("Expected profit", ascending=False).iloc[0]
st.markdown(
    f"The engine expects **{euro(rows[0]['Expected profit'])}**. The best simple alternative is "
    f"**{rival['Plan'].lower()}** with {euro(rival['Expected profit'])}."
)

order = list(table["Plan"])
base = alt.Chart(table).encode(y=alt.Y("Plan:N", sort=order, title=None))
money = alt.Axis(format="$,.0f", labelExpr="replace(datum.label, '$', '€')")
tips = [
    alt.Tooltip("Plan:N"),
    alt.Tooltip("Expected profit:Q", format=",.0f"),
    alt.Tooltip("Low:Q", format=",.0f"),
    alt.Tooltip("High:Q", format=",.0f"),
]
color = alt.condition(alt.datum.Plan == "Engine", alt.value("#257de0"), alt.value("#8a8a8a"))
line = base.mark_rule(strokeWidth=3, opacity=0.5).encode(
    x=alt.X("Low:Q", title="Expected profit, with 95% interval", axis=money),
    x2="High:Q",
    color=color,
    tooltip=tips,
)
dot = base.mark_circle(size=140, opacity=1).encode(x="Expected profit:Q", color=color, tooltip=tips)
zero = (
    alt.Chart(pd.DataFrame({"x": [0]}))
    .mark_rule(strokeDash=[6, 4], color="#8a8a8a")
    .encode(x="x:Q")
)
st.altair_chart(
    zero + line + dot,
    height=260,
    alt=f"The engine's expected profit is {euro(rows[0]['Expected profit'])}, against "
    f"{euro(rival['Expected profit'])} for the best simple alternative",
)
st.dataframe(
    table,
    hide_index=True,
    column_config={
        "Vouchers": st.column_config.NumberColumn(format="localized"),
        **{
            c: st.column_config.NumberColumn(format="€%,d")
            for c in ("Cost", "Expected profit", "Low", "High")
        },
    },
    alt="Vouchers, cost and expected profit for the engine and four alternatives",
)
st.caption(
    "Every alternative uses the single voucher value that earns most when all customers get the "
    "same one. Likely buyers are the customers with the highest chance to buy without a voucher. "
    "Everyone ignores the budget, so check the last column."
)
