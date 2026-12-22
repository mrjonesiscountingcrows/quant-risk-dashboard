import streamlit as st

from quantrisk import charts, export, metrics
from views import shared

ds = shared.load()
shared.header("Risk-adjusted return", "Which asset paid the most for the risk it took?", ds)

card = metrics.scorecard(ds.prices, ds.rate)
ranked = card.dropna(subset=["Sharpe"])

if len(ranked) > 1:
    top_return, top_sharpe = card["Ann. return"].idxmax(), ranked.index[0]
    if top_return == top_sharpe:
        story = f"**{top_sharpe}** ranked first on both return and Sharpe."
    else:
        story = (
            f"**{top_return}** had the highest return ({card.loc[top_return, 'Ann. return']:.1%} a year) but ranked "
            f"#{card.loc[top_return, 'Sharpe rank']} on Sharpe. **{top_sharpe}** ranked first on Sharpe, with a worst "
            f"fall of {abs(card.loc[top_sharpe, 'Max drawdown']):.0%} against "
            f"{abs(card.loc[top_return, 'Max drawdown']):.0%}."
        )
    if ranked["Sharpe low"].iloc[0] < ranked["Sharpe high"].iloc[1]:
        story += " The top two confidence intervals overlap, so this history cannot firmly separate them."
    st.markdown(story)

percent, ratio = st.column_config.NumberColumn(format="percent"), st.column_config.NumberColumn(format="%.2f")
st.dataframe(
    card,
    column_config={
        **{c: percent for c in ("Ann. return", "Ann. vol", "Max drawdown")},
        **{c: ratio for c in ("Sharpe", "Sharpe low", "Sharpe high", "Sortino", "Calmar")},
    },
)

left, right = st.columns(2)
with left:
    shared.show(charts.sharpe_ranking(card, ds.theme), "ranking")
with right:
    shared.show(charts.risk_return(card, ds.theme), "risk_return")

growth = metrics.equity_curve(ds.returns)
shared.show(charts.lines(growth, ds.colors, ds.theme, "Growth of 1 invested", reference=1), "growth")
shared.show(
    charts.lines(metrics.drawdown_series(ds.returns), ds.colors, ds.theme, "Fall from the previous peak", percent=True),
    "drawdown",
)
rolling = metrics.rolling_sharpe(ds.returns, ds.rate)
if len(rolling) > 1:
    shared.show(charts.lines(rolling, ds.colors, ds.theme, "Sharpe over the trailing year", reference=0), "rolling")
else:
    st.info("Choose more than one year of history to see how the Sharpe ratio changes over time.")

with st.expander("Export to Excel"):
    include = st.checkbox("Include daily returns", help="Leave this off for files you plan to publish.")
    assumptions = {
        "Data source": ds.source,
        "Period": ds.period,
        "Daily returns": len(ds.returns),
        "Risk-free rate": ds.rate_label,
        "Trading days per year": 252,
        "Note": "Educational, not investment advice",
    }
    if ds.synthetic:
        assumptions["Warning"] = "SYNTHETIC DATA: not real assets or prices"
    st.download_button(
        "Download scorecard",
        export.scorecard_xlsx(card, assumptions, ds.returns if include else None),
        file_name="scorecard_synthetic.xlsx" if ds.synthetic else "scorecard.xlsx",
        icon=":material/download:",
    )

with st.expander("How to read this, and what can mislead you"):
    st.markdown(
        """
- **Sharpe** is average return above the risk-free rate, divided by volatility. **Sortino** only counts downside moves.
- **Annual return** here is compound growth. The efficient frontier page uses the arithmetic average, which is higher.
- **Short samples are noisy.** With five years of data the 95% interval on a Sharpe ratio is close to ±0.9.
- **The interval assumes independent daily returns.** Real returns cluster, so the true uncertainty is wider.
- **The window matters.** Choose it before looking at the ranking, then check that another window agrees.
- **Test enough tickers and one will look good by luck.**
"""
    )
