"""Entry point: shared sidebar and navigation. Run with: uv run streamlit run app.py"""

import streamlit as st

from views import shared

st.set_page_config(page_title="Quant Risk Dashboard", layout="wide")

page = st.navigation(
    [
        st.Page("views/sharpe.py", title="Risk-adjusted return", icon=":material/leaderboard:", default=True),
        st.Page("views/frontier.py", title="Efficient frontier", icon=":material/scatter_plot:"),
        st.Page("views/montecarlo.py", title="Monte Carlo", icon=":material/query_stats:"),
    ]
)
shared.sidebar()
page.run()
st.divider()
st.caption("Educational project, not investment advice. Past performance does not predict future results.")
