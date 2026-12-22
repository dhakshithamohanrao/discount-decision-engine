import streamlit as st
from shared import current

from engine.experiment.power import detectable_change, sample_size

shop, request, plan = current()

st.title("Design a live test")
st.markdown(
    "Before a full launch, compare customers who follow the plan with a random control group. "
    "This page shows how many customers that needs."
)
chosen = plan.solution.level > 0
default_rate = float(
    shop.probabilities[chosen, 0].mean() if chosen.any() else shop.probabilities[:, 0].mean()
)
left, right = st.columns(2)
with left:
    rate = st.number_input(
        "Purchase rate without a voucher (%)",
        0.05,
        90.0,
        round(100 * default_rate, 2),
        step=0.1,
        help="The starting value is the prediction for customers in your plan.",
    )
    change = st.slider("Smallest relative increase worth finding (%)", 2, 100, 10)
with right:
    control = st.slider("Share in the control group (%)", 5, 50, 50)
    power = st.segmented_control(
        "Chance to find it if it is real",
        [80, 90, 95],
        default=80,
        format_func="{}%".format,
        required=True,
    )
options = {"control_share": control / 100, "power": power / 100}
try:
    size = sample_size(rate / 100, change / 100, **options)
except ValueError:
    st.error("That increase would push the purchase rate above 100%. Choose a smaller one.")
    st.stop()
with st.container(horizontal=True):
    st.metric("Customers needed", f"{size.total:,}", border=True)
    st.metric("With the plan", f"{size.treated:,}", border=True)
    st.metric("Control group", f"{size.control:,}", border=True)
st.markdown(
    f"The test looks for a change from **{rate:.2f}%** to **{rate * (1 + change / 100):.2f}%**. "
    "Decide the size before the start, and do not stop early because the numbers look good."
)
worth = int(chosen.sum())
if worth:
    share = request.control_share
    total = int(worth / (1 - share))
    try:
        smallest = detectable_change(rate / 100, total, control_share=share, power=power / 100)
        st.info(
            f"Your current plan contacts {worth:,} customers and holds back {share:.0%}. "
            f"With that size, only an increase of {smallest:.0%} or more would be found reliably.",
            icon=":material/straighten:",
        )
    except ValueError:
        st.info(
            "Your current plan is too small to measure any effect.", icon=":material/straighten:"
        )
if control < 50:
    st.caption(
        "A smaller control group costs less profit, but the test needs more customers in total."
    )
