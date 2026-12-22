import math

import numpy as np
import pandas as pd
import streamlit as st

from quantrisk import charts, frontier
from views import shared

ds = shared.load()
shared.header("Efficient frontier", "What mix of these assets gave the best return for its risk?", ds)
k = ds.prices.shape[1]
if k < 2:
    st.info("Add at least two assets in the sidebar to build a portfolio.")
    st.stop()

left, right = st.columns(2)
floor = math.ceil(100 / k / 5) * 5  # the smallest cap, in steps of 5, that can still add up to 100%
# Kept outside the widget so the Monte Carlo page can use the same cap.
saved = min(max(st.session_state.get("cap", 100), floor), 100)
cap_pct = left.slider("Maximum weight per asset (%)", floor, 100, saved, 5) if floor < 100 else 100
st.session_state["cap"] = cap_pct
cap = cap_pct / 100
split = right.slider("Share of history used to choose weights in the out-of-sample test (%)", 40, 80, 60, 5) / 100


@st.cache_data(max_entries=50, show_spinner="Optimising…")
def solve(returns, rf, cap):
    mu, cov = frontier.annualise(returns)
    return (
        mu,
        cov,
        frontier.random_portfolios(mu, cov, rf, cap=cap),
        frontier.frontier(mu, cov, cap=cap),
        frontier.max_sharpe(mu, cov, rf, cap),
        frontier.min_vol(mu, cov, cap),
    )


rf = ds.mean_rate
try:
    mu, cov, cloud, front, w_ms, w_mv = solve(ds.returns, rf, cap)
    table, growth, _ = frontier.out_of_sample(ds.returns, ds.rate, split, cap)
except (RuntimeError, ValueError) as err:
    st.error(f"Could not optimise this set of assets. {err}")
    st.stop()

if frontier.highest_return(mu, cap) <= rf:
    st.warning(
        "No allowed mix beat the risk-free rate in this period, so the max-Sharpe portfolio has no useful meaning here."
    )

held = pd.DataFrame(
    {"Max Sharpe": w_ms, "Min volatility": w_mv, "Equal weight": np.full(k, 1 / k)},
    index=mu.index,
)
points = {name: frontier.stats(held[name].values, mu, cov, rf) for name in held}

for column, (name, (ret, vol, sharpe)) in zip(st.columns(3), points.items(), strict=True):
    column.metric(f"{name}: Sharpe", f"{sharpe:.2f}")
    column.caption(f"Return {ret:.1%}, volatility {vol:.1%}")
st.caption(
    "In-sample: the optimiser is graded here on the same history it learned from. The fair test is further down."
)

assets = pd.DataFrame({"Vol": np.sqrt(np.diag(cov)), "Return": mu})
shared.show(charts.efficient_frontier(cloud, front, assets, points, ds.theme), "frontier")
if len(cloud) > charts.CLOUD_SHOWN:
    st.caption(f"Showing {charts.CLOUD_SHOWN:,} of {len(cloud):,} random portfolios.")
shared.show(charts.weights(held, ds.theme), "weights")

with st.expander("Table: weights and comparison with random search"):
    st.dataframe(held.style.format("{:.1%}"))
    if len(cloud):
        st.write(
            f"The best of {len(cloud):,} random portfolios scored a Sharpe of {cloud['Sharpe'].max():.3f}. "
            f"The optimiser scored {points['Max Sharpe'][2]:.3f}."
        )
    else:
        st.write("No random portfolio met this weight cap, so only the optimiser's results are shown.")

st.subheader("Out-of-sample test")
cut = growth.index[0]
best, bench = (table.loc[name, "Out-of-sample Sharpe"] for name in ("Max Sharpe", "Equal weight"))
verdict = "beat" if best > bench else "did not beat"
st.markdown(
    f"Weights were chosen using data before {cut:%d %b %Y} and graded on what came after. "
    f"The max-Sharpe portfolio **{verdict}** equal weight: {best:.2f} against {bench:.2f}."
)
st.dataframe(
    table,
    column_config={
        "In-sample Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "Out-of-sample Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "Out-of-sample return": st.column_config.NumberColumn(format="percent"),
        "Out-of-sample max drawdown": st.column_config.NumberColumn(format="percent"),
    },
)
portfolio_colors = dict(zip(growth, ds.theme["series"], strict=False))
shared.show(
    charts.lines(growth, portfolio_colors, ds.theme, "Growth of 1 invested after the weights were chosen", reference=1),
    "oos",
)

with st.expander("How to read this, and what can mislead you"):
    st.markdown(
        """
- **Optimisers amplify luck.** They favour assets whose average return happened to be high in this sample.
- **Past average return is used as expected return.** That is a strong assumption, not a forecast.
- **Expected return is arithmetic** (daily average × 252), so do not quote it as growth achieved.
- **One split is one experiment.** Move the split slider and see whether the verdict holds.
- **No trading costs or taxes.** The test rebalances daily to fixed weights for free.
"""
    )
