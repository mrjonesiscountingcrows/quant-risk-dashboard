"""Data-layer tests. The network is always faked, so these run offline and use no API quota."""

import io

import numpy as np
import openpyxl
import pandas as pd
import pytest
import requests

from quantrisk import data as D
from quantrisk import metrics as M
from quantrisk.export import scorecard_xlsx
from quantrisk.synthetic import synthetic_prices

KEY = "secret-key-123"


class Reply:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status
        self.text = body if isinstance(body, str) else ""

    def json(self):
        if isinstance(self.body, str):
            raise ValueError("not json")
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for url ?api_token={KEY}")


def rows(n, start="2024-01-01"):
    dates = pd.bdate_range(start, periods=n)
    # Raw close differs from adjusted close, so using the wrong field would be caught.
    return [{"date": str(d.date()), "close": 999.0, "adjusted_close": 100.0 + i} for i, d in enumerate(dates)]


def test_parse_tickers():
    assert D.parse_tickers(" aapl, MSFT aapl;brk.b ") == ["AAPL", "MSFT", "BRK.B"]


@pytest.mark.parametrize("text", ["", " , ", "A B C D E F G H I", "AAPL/../x", "AA?PL"])
def test_bad_ticker_input_is_rejected(text):
    with pytest.raises(D.DataError):
        D.parse_tickers(text)


@pytest.mark.parametrize("given,symbol", [("AAPL", "AAPL.US"), ("BRK.B", "BRK-B.US"), ("VOD.LSE", "VOD.LSE")])
def test_eodhd_symbol(given, symbol):
    assert D.eodhd_symbol(given) == symbol


def test_eodhd_uses_adjusted_close(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: Reply(rows(80)))
    got = D.load_prices(["AAPL", "KO"], "2024-01-01", "2024-06-01", D.EODHD, KEY)
    assert list(got.frame) == ["AAPL", "KO"] and got.frame["AAPL"].iloc[0] == 100.0 and got.notes == []


@pytest.mark.parametrize("status", [401, 402, 403, 429, 500])
def test_eodhd_errors_never_show_the_key(monkeypatch, status):
    monkeypatch.setattr(requests, "get", lambda *a, **k: Reply("denied", status))
    with pytest.raises(D.DataError) as err:
        D.load_prices(["AAPL"], "2024-01-01", "2024-06-01", D.EODHD, KEY)
    assert KEY not in str(err.value) and err.value.__suppress_context__ | (err.value.__context__ is None)


def test_connection_failure_never_shows_the_key(monkeypatch):
    def fail(*a, **k):
        raise requests.ConnectionError(f"failed: ?api_token={KEY}")

    monkeypatch.setattr(requests, "get", fail)
    with pytest.raises(D.DataError) as err:
        D.load_prices(["AAPL"], "2024-01-01", "2024-06-01", D.EODHD, KEY)
    assert KEY not in str(err.value) and err.value.__suppress_context__


def test_unknown_ticker_is_named(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda url, **k: Reply([], 404) if "NOPE" in url else Reply(rows(80)))
    with pytest.raises(D.DataError, match="NOPE"):
        D.load_prices(["AAPL", "NOPE"], "2024-01-01", "2024-06-01", D.EODHD, KEY)


def series(n, start, name):
    return pd.Series(np.linspace(100, 120, n), index=pd.bdate_range(start, periods=n), name=name)


def test_short_history_trims_and_says_so():
    raw = pd.concat([series(300, "2023-01-02", "OLD"), series(100, "2023-10-09", "NEW")], axis=1)
    got = D.clean(raw, "test")
    assert got.frame.index[0] == pd.Timestamp("2023-10-09") and "NEW has no prices before" in got.notes[0]


def test_delisted_ticker_is_not_filled_forward():
    raw = pd.concat([series(300, "2023-01-02", "LIVE"), series(150, "2023-01-02", "GONE")], axis=1)
    got = D.clean(raw, "test")
    assert len(got.frame) == 150 and "GONE has no prices after" in got.notes[0]


def test_holiday_gap_is_filled():
    raw = pd.concat([series(100, "2023-01-02", "A"), series(100, "2023-01-02", "B")], axis=1)
    raw.iloc[50, 1] = np.nan
    got = D.clean(raw, "test").frame
    assert got.notna().all().all() and got.iloc[50, 1] == got.iloc[49, 1]


def test_too_little_history_is_an_error():
    with pytest.raises(D.DataError, match="Only 20 days"):
        D.clean(series(20, "2023-01-02", "A").to_frame(), "test")


def test_suspicious_jump_is_flagged():
    raw = series(100, "2023-01-02", "A").to_frame()
    raw.iloc[50:] *= 10  # looks like a missed split
    assert "Check it is not a data error" in D.clean(raw, "test").notes[0]


def test_risk_free_falls_back_to_treasury(monkeypatch):
    def get(url, **k):
        if "fred" in url:
            raise requests.Timeout
        return Reply('Date,"13 WEEKS COUPON EQUIVALENT"\n01/03/2024,5.40\n01/02/2024,5.30\n')

    monkeypatch.setattr(requests, "get", get)
    got = D.load_risk_free("2024-01-02", "2024-01-05")
    assert "Treasury.gov" in got.source and got.rate.tolist() == pytest.approx([0.053, 0.054])


def test_align_rate_never_uses_a_future_rate():
    rate = pd.Series([0.05, 0.04], index=pd.to_datetime(["2024-01-02", "2024-01-10"]))
    got = D.align_rate(rate, pd.bdate_range("2024-01-03", "2024-01-11"))
    assert got.loc["2024-01-09"] == 0.05 and got.loc["2024-01-10"] == 0.04


def test_excel_export_holds_no_daily_returns_unless_asked():
    px = synthetic_prices()
    card = M.scorecard(px)
    book = openpyxl.load_workbook(io.BytesIO(scorecard_xlsx(card, {"Source": "Synthetic"})))
    assert book.sheetnames == ["Scorecard", "Assumptions"]
    assert book["Scorecard"]["A2"].value == "STEADY"
    full = openpyxl.load_workbook(io.BytesIO(scorecard_xlsx(card, {}, M.daily_returns(px))))
    assert "Daily returns" in full.sheetnames


def test_plan_history_limit_does_not_blame_a_ticker():
    raw = pd.concat([series(200, "2023-01-02", "A"), series(200, "2023-01-02", "B")], axis=1)
    notes = D.clean(raw, "EODHD", start="2019-01-02").notes
    assert len(notes) == 1 and "for any ticker" in notes[0]
