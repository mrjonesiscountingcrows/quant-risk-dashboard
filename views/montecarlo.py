import numpy as np
import pandas as pd
import streamlit as st

from quantrisk import charts, frontier, metrics, montecarlo
from views import shared

SEED = 42
PORTFOLIO, EQUAL = "Max-Sharpe portfolio", "Equal-weight portfolio"

ds = shared.load()
shared.header("Monte Carlo", "What range of prices is plausible from here?", ds)

tickers = list(ds.prices)
a, b, c, d = st.columns(4)
target = a.selectbox("Simulate", tickers + ([PORTFOLIO, EQUAL] if len(tickers) > 1 else []))
horizon = b.select_slider("Trading days ahead", [21, 63, 126, 252, 504], 252)
drift_mode = c.selectbox("Drift", ["Historical", "Risk-free rate", "Custom"])
shocks = d.selectbox("Daily shocks", ["Normal (GBM)", "Fat-tailed (Student-t)"])
n_paths = 10_000
df = 5 if shocks.startswith("Fat") else None

drift = None
if drift_mode == "Risk-free rate":
    drift = float(ds.rate.iloc[-1])
elif drift_mode == "Custom":
    drift = c.number_input("Annual drift (%)", -50.0, 100.0, 5.0, 1.0) / 100


@st.cache_data(max_entries=10, show_spinner="Simulating…")
def simulate_asset(s0, mu, sigma, days, df):
    return montecarlo.simulate(s0, mu, sigma, days, n_paths, SEED, df)


@st.cache_data(max_entries=10, show_spinner="Simulating…")
def simulate_mix(prices, weights, days, df, drift):
    return montecarlo.simulate_portfolio(prices, weights, days, n_paths, SEED, df, drift)


if target in tickers:
    history = ds.prices[target]
    name = target
else:
    k = len(tickers)
    if target == PORTFOLIO:
        cap = max(st.session_state.get("cap", 100) / 100, 1 / k)
        mu, cov = frontier.annualise(ds.returns)
        try:
            weights = frontier.max_sharpe(mu, cov, ds.mean_rate, cap)
        except RuntimeError as err:
            st.error(str(err))
            st.stop()
    else:
        weights = np.full(k, 1 / k)
    held = ", ".join(f"{t} {w:.0%}" for t, w in zip(tickers, weights, strict=True) if w > 0.005)
    st.caption(f"Holds {held}. Scaled to 100 today, bought once and not rebalanced in the simulation.")
    history = metrics.equity_curve(ds.returns @ weights)
    history = history / history.iloc[-1] * 100
    name = target

mu_hat, sigma = montecarlo.estimate(history)
error = montecarlo.drift_standard_error(sigma, len(history) - 1)
s0 = float(history.iloc[-1])
if target in tickers:
    paths = simulate_asset(s0, mu_hat if drift is None else drift, sigma, horizon, df)
else:
    paths = simulate_mix(ds.prices, tuple(weights), horizon, df, drift)
result = montecarlo.summary(paths, s0)

st.markdown(
    f"From {s0:,.2f} today, 90% of simulated paths end between **{result['5th pct']:,.2f}** and "
    f"**{result['95th pct']:,.2f}** after {horizon} trading days."
)
cells = [
    ("Chance of a loss", result["P(end below start)"]),
    ("Chance of 20%+ loss", result["P(end down 20%+)"]),
    ("Chance of 20%+ gain", result["P(end up 20%+)"]),
    ("Value at Risk (95%)", result["VaR 95%"]),
    ("Expected shortfall (95%)", result["Expected shortfall 95%"]),
]
for column, (label, value) in zip(st.columns(5), cells, strict=True):
    column.metric(label, f"{value:.1%}")

title = f"{name}: {n_paths:,} simulated paths"
shared.show(charts.fan(history.iloc[-252:], paths, montecarlo.bands(paths), ds.theme, title), "fan")

left, right = st.columns(2)
with left:
    shared.show(charts.end_distribution(paths[:, -1], s0, result["5th pct"], ds.theme), "ends")
with right:
    st.subheader("How sure is the centre?")
    st.markdown(
        f"Historical drift is **{mu_hat:.1%}** a year, with a standard error of **{error:.1%}**. "
        f"Volatility is **{sigma:.1%}**."
    )
    if abs(mu_hat) < 2 * error:
        st.markdown(
            "The drift is less than two standard errors from zero, so this history cannot tell it apart from no "
            "drift at all. Trust the width of the band more than its middle, and try other drift settings."
        )
    else:
        st.markdown("The drift is more than two standard errors from zero, but past drift is still a weak forecast.")
    with st.expander("Table: simulated end prices", expanded=True):
        keys = ["Start price", "5th pct", "Median", "Mean", "95th pct"]
        st.dataframe(pd.DataFrame({"Price": [f"{result[key]:,.2f}" for key in keys]}, index=keys))

with st.expander("How to read this, and what can mislead you"):
    st.markdown(
        f"""
- **Value at Risk** is the loss that 5% of paths exceed by the end date. **Expected shortfall** is the average loss in
  those paths. A negative value means even that outcome is a gain.
- **Volatility is held constant.** Real markets have calm and stormy periods.
- **Normal shocks understate crashes.** The fat-tailed option uses Student-t shocks with 5 degrees of freedom and the
  same volatility. Its effect is clearest over short horizons.
- **No jumps** from earnings or news.
- **Fixed random seed ({SEED})**, so the same settings always give the same numbers.
"""
    )
