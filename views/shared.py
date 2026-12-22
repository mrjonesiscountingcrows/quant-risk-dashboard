"""Sidebar controls and the data every page uses."""

import datetime as dt
import os
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from quantrisk import charts, data, metrics
from quantrisk.synthetic import NAMES, synthetic_prices

SYNTHETIC = "Synthetic demo"
PERIODS = {"1 year": 1, "3 years": 3, "5 years": 5, "10 years": 10, "Custom": None}
DEFAULT_TICKERS = "SPY, TLT, AAPL, KO, JNJ"


@dataclass
class Dataset:
    prices: pd.DataFrame
    returns: pd.DataFrame
    rate: pd.Series  # annual risk-free rate on each return date
    rate_label: str
    source: str
    notes: list[str]
    theme: dict
    colors: dict  # ticker -> hue

    @property
    def mean_rate(self):
        return float(self.rate.mean())

    @property
    def period(self):
        return f"{self.prices.index[0]:%d %b %Y} to {self.prices.index[-1]:%d %b %Y}"

    @property
    def synthetic(self):
        return self.source == SYNTHETIC


def setting(name):
    """Read a setting from the environment, then from .streamlit/secrets.toml."""
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets.get(name)
    except FileNotFoundError as err:  # Streamlit raises this for a missing file and for one it cannot parse
        if "parsing" in str(err):
            st.error('Cannot read .streamlit/secrets.toml. Put quotes around text values: EODHD_API_KEY = "your-key"')
            st.stop()
        return None


def is_local():
    """LOCAL_MODE unlocks sources licensed for personal use only. Never set it on a public deployment."""
    return str(setting("LOCAL_MODE")).lower() in ("1", "true")


def sources():
    if is_local():
        return [data.YAHOO, data.EODHD, SYNTHETIC]
    return [SYNTHETIC, data.EODHD]


def sidebar():
    with st.sidebar:
        st.header("Data")
        source = st.selectbox("Source", sources(), key="source")
        if source == SYNTHETIC:
            st.multiselect("Fictional assets", NAMES, default=NAMES, key="fictional")
            st.caption("Invented prices, so you can explore without a key.")
        else:
            st.text_input(
                "Tickers",
                DEFAULT_TICKERS,
                key="tickers",
                help=f"Up to {data.MAX_TICKERS}, separated by commas. "
                "For non-US listings add the exchange, for example VOD.LSE on EODHD or VOD.L on Yahoo.",
            )
            period = st.selectbox("Period", list(PERIODS), index=2, key="period")
            if period == "Custom":
                yesterday = dt.date.today() - dt.timedelta(days=1)
                st.date_input(
                    "Dates",
                    (yesterday.replace(year=yesterday.year - 5, day=1), yesterday),
                    min_value=dt.date(1990, 1, 1),
                    max_value=yesterday,
                    key="dates",
                )
            if source == data.EODHD and not (is_local() and setting("EODHD_API_KEY")):
                st.text_input(
                    "Your EODHD API key",
                    type="password",
                    key="api_key",
                    help="Used only for your own requests in this session. It is not saved to disk.",
                )
        st.header("Risk-free rate")
        # Invented prices have no real dates, so real Treasury rates would be meaningless beside them.
        choices = ["Fixed"] if source == SYNTHETIC else ["3-month Treasury", "Fixed"]
        if st.radio("Rate", choices, key="rate_mode", label_visibility="collapsed") == "Fixed":
            st.number_input("Annual rate (%)", 0.0, 20.0, 4.0, 0.25, key="fixed_rate")
        else:
            st.caption("Uses the rate on each date, not one rate for the whole period.")


@st.cache_data(ttl=6 * 3600, max_entries=50, show_spinner="Loading prices…")
def _prices(tickers, start, end, source, api_key):  # the key is part of the cache key: users never share data
    return data.load_prices(tickers, start, end, source, api_key)


@st.cache_data(ttl=6 * 3600, max_entries=50, show_spinner="Loading Treasury rates…")
def _risk_free(start, end):
    return data.load_risk_free(start, end)


def _dates():
    end = dt.date.today() - dt.timedelta(days=1)  # today's bar may be unfinished
    years = PERIODS[st.session_state["period"]]
    if years:
        return (pd.Timestamp(end) - pd.DateOffset(years=years)).date(), end
    picked = st.session_state["dates"]
    if len(picked) != 2:
        st.info("Pick an end date to continue.")
        st.stop()
    return picked


def _colors(tickers, theme):
    """Give each ticker a hue and keep it when other tickers come and go."""
    slots = {t: s for t, s in st.session_state.get("slots", {}).items() if t in tickers}
    free = [i for i in range(data.MAX_TICKERS) if i not in slots.values()]
    for t in tickers:
        if t not in slots:
            slots[t] = free.pop(0)
    st.session_state["slots"] = slots
    return {t: theme["series"][slots[t]] for t in tickers}


def load():
    """The dataset chosen in the sidebar. Shows a message and stops the page if it cannot be loaded."""
    state = st.session_state
    source = state["source"]
    try:
        if source == SYNTHETIC:
            picked = [n for n in NAMES if n in state["fictional"]]
            if not picked:
                raise data.DataError("Choose at least one fictional asset in the sidebar.")
            prices = data.Prices(synthetic_prices()[picked], SYNTHETIC)
        else:
            tickers = data.parse_tickers(state["tickers"])
            key = None
            if source == data.EODHD:
                key = (setting("EODHD_API_KEY") if is_local() else None) or state.get("api_key", "").strip()
            start, end = _dates()
            prices = _prices(tuple(tickers), start, end, source, key)
        returns = metrics.daily_returns(prices.frame)
        if state["rate_mode"] == "Fixed":
            fixed = state["fixed_rate"] / 100
            rate, label = pd.Series(fixed, index=returns.index), f"{fixed:.2%} fixed"
        else:
            rf = _risk_free(prices.frame.index[0].date(), prices.frame.index[-1].date())
            rate = data.align_rate(rf.rate, returns.index)
            label = f"{rf.source}, average {rate.mean():.2%}, latest {rate.iloc[-1]:.2%}"
    except data.DataError as err:
        st.error(str(err))
        st.stop()
    t = charts.DARK
    return Dataset(prices.frame, returns, rate, label, source, prices.notes, t, _colors(list(prices.frame), t))


def header(title, question, ds):
    st.title(title)
    st.write(question)
    if ds.synthetic:
        st.warning("Synthetic data: these assets and prices are invented.", icon=":material/science:")
    st.caption(f"{ds.source} · {ds.period} · {len(ds.returns):,} daily returns · Risk-free: {ds.rate_label}")
    for note in ds.notes:
        st.info(note)


def show(fig, key):
    """Draw a figure with its title as page text, which wraps on narrow screens where a Plotly title would not."""
    st.markdown(f"**{fig.layout.title.text}**")
    fig.update_layout(title_text=None, margin_t=30 if fig.layout.showlegend else 10)
    st.plotly_chart(fig, theme=None, key=key, config={"displaylogo": False})
