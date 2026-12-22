"""Runs every page headlessly. Network calls are faked with synthetic prices renamed to real-looking tickers."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from quantrisk import data as D
from quantrisk.synthetic import synthetic_prices

PAGES = ["views/sharpe.py", "views/frontier.py", "views/montecarlo.py"]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    import streamlit as st

    st.cache_data.clear()
    monkeypatch.setenv("LOCAL_MODE", "0")
    monkeypatch.setenv("EODHD_API_KEY", "")


def start(page=PAGES[0]):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    if page != PAGES[0]:
        app.switch_page(page).run()
    assert not app.exception
    return app


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_and_labels_synthetic_data(page):
    app = start(page)
    assert "invented" in app.warning[0].value and not app.error


@pytest.mark.parametrize("page", PAGES)
def test_page_survives_one_asset_and_none(page):
    app = start(page)
    app.sidebar.multiselect(key="fictional").set_value(["STEADY"]).run()
    assert not app.exception and not app.error
    app.sidebar.multiselect(key="fictional").set_value([]).run()
    assert not app.exception and "at least one" in app.error[0].value


def test_public_mode_hides_yahoo_and_ignores_a_stored_key(monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "owner-key")
    app = start()
    box = app.sidebar.selectbox(key="source")
    assert D.YAHOO not in box.options
    box.set_value(D.EODHD).run()
    assert "API key" in app.error[0].value  # the owner's key was not used


@pytest.mark.parametrize("page", PAGES)
def test_live_tickers_in_local_mode(monkeypatch, page):
    seen = {}

    def fake(tickers, start, end, source, api_key=None):
        seen.update(tickers=tickers, source=source, key=api_key)
        px = synthetic_prices().iloc[:, : len(tickers)]
        return D.Prices(px.set_axis(list(tickers), axis=1), source, ["a note about the data"])

    monkeypatch.setenv("LOCAL_MODE", "1")
    monkeypatch.setenv("EODHD_API_KEY", "owner-key")
    monkeypatch.setattr(D, "load_prices", fake)
    rate = pd.Series(0.03, index=synthetic_prices().index)
    monkeypatch.setattr(D, "load_risk_free", lambda *a: D.RiskFree(rate, "fake rate"))
    app = start(page)
    app.sidebar.selectbox(key="source").set_value(D.EODHD).run()
    app.sidebar.text_input(key="tickers").set_value("msft, ko").run()
    assert not app.exception and not app.error
    assert seen == {"tickers": ("MSFT", "KO"), "source": D.EODHD, "key": "owner-key"}
    assert app.info[0].value == "a note about the data"


def test_monte_carlo_options():
    app = start(PAGES[2])
    boxes = {b.label: b for b in app.main.selectbox}
    boxes["Simulate"].set_value("Max-Sharpe portfolio")
    boxes["Drift"].set_value("Custom")
    boxes["Daily shocks"].set_value("Fat-tailed (Student-t)")
    app.run()
    assert not app.exception and not app.error


def test_weight_cap_reaches_monte_carlo():
    app = start(PAGES[1])
    app.main.slider[0].set_value(30).run()
    app.switch_page(PAGES[2]).run()
    next(b for b in app.main.selectbox if b.label == "Simulate").set_value("Max-Sharpe portfolio").run()
    holds = next(c.value for c in app.caption if c.value.startswith("Holds"))
    assert "30%" in holds and "51%" not in holds


def test_unreadable_secrets_file_is_explained(monkeypatch):
    from views import shared

    class Broken:
        def get(self, name):
            raise FileNotFoundError("Error parsing secrets file")

    monkeypatch.delenv("LOCAL_MODE")
    monkeypatch.setattr(shared.st, "secrets", Broken())
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception and "quotes" in app.error[0].value
