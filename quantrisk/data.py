"""Adjusted daily closes from EODHD or Yahoo Finance, plus the 3-month Treasury rate.

Problems are raised as DataError with a message a dashboard user can act on. API keys travel in
request URLs, so network exceptions are never passed through: their text would reveal the key.
"""

import io
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pandas as pd
import requests

EODHD = "EODHD"
YAHOO = "Yahoo Finance"
MAX_TICKERS = 8
MIN_ROWS = 60
TIMEOUT = 15


class DataError(Exception):
    """A data problem with a message that is safe and useful to show."""


@dataclass
class Prices:
    frame: pd.DataFrame  # one column per ticker, no gaps
    source: str
    notes: list[str] = field(default_factory=list)  # things the reader should know about the data


@dataclass
class RiskFree:
    rate: pd.Series  # annual rate as a decimal, by date
    source: str


def parse_tickers(text):
    """Split on commas or spaces, upper-case, drop repeats, keep order."""
    tickers = list(dict.fromkeys(t.upper() for t in re.split(r"[\s,;]+", text) if t))
    if not tickers:
        raise DataError("Enter at least one ticker, for example: SPY, TLT, AAPL.")
    if len(tickers) > MAX_TICKERS:
        raise DataError(f"Enter at most {MAX_TICKERS} tickers. You entered {len(tickers)}.")
    bad = [t for t in tickers if not re.fullmatch(r"[A-Z0-9^][A-Z0-9.\-=]{0,14}", t)]
    if bad:
        raise DataError(f"Not a valid ticker: {', '.join(bad)}.")
    return tickers


def _dash_share_class(ticker):
    """BRK.B -> BRK-B. Both providers write US share classes with a dash."""
    return re.sub(r"\.([ABC])$", r"-\1", ticker)


def eodhd_symbol(ticker):
    """EODHD wants CODE.EXCHANGE; assume US when no exchange is given."""
    t = _dash_share_class(ticker)
    return t if "." in t else f"{t}.US"


def _fetch_eodhd_one(ticker, start, end, api_key):
    params = {"api_token": api_key, "fmt": "json", "from": str(start), "to": str(end)}
    try:
        resp = requests.get(f"https://eodhd.com/api/eod/{eodhd_symbol(ticker)}", params=params, timeout=TIMEOUT)
    except requests.RequestException:
        raise DataError(f"Could not reach EODHD for {ticker}. Check your connection and try again.") from None
    if resp.status_code in (401, 403):
        raise DataError(f"EODHD refused the request for {ticker}. Check the API key and that your plan covers it.")
    if resp.status_code in (402, 429):
        raise DataError("Your EODHD request limit is used up. Try again later.")
    if resp.status_code == 404:
        return pd.Series(dtype=float, name=ticker)
    try:
        resp.raise_for_status()
        rows = resp.json()
        return pd.Series(
            [row["adjusted_close"] for row in rows],
            index=pd.to_datetime([row["date"] for row in rows]),
            name=ticker,
            dtype=float,
        )
    except (requests.RequestException, ValueError, KeyError, TypeError):
        raise DataError(f"EODHD sent an unexpected reply for {ticker} (HTTP {resp.status_code}).") from None


def _fetch_eodhd(tickers, start, end, api_key):
    if not api_key:
        raise DataError("Enter an EODHD API key to load real prices.")
    with ThreadPoolExecutor(MAX_TICKERS) as pool:
        columns = list(pool.map(lambda t: _fetch_eodhd_one(t, start, end, api_key), tickers))
    return pd.concat(columns, axis=1)


def _fetch_yahoo(tickers, start, end):
    import yfinance as yf

    symbols = {_dash_share_class(t): t for t in tickers}
    try:
        raw = yf.download(
            list(symbols),
            start=str(start),
            end=str(pd.Timestamp(end).date() + pd.Timedelta(days=1)),  # Yahoo's end date is exclusive
            auto_adjust=True,
            progress=False,
            multi_level_index=True,
        )
    except Exception as err:  # yfinance raises many types; all mean the same thing to the reader
        raise DataError(f"Yahoo Finance request failed ({type(err).__name__}). Try again later.") from None
    if raw is None or raw.empty:
        raise DataError("Yahoo Finance returned nothing. Check the tickers, or wait: it limits frequent requests.")
    close = raw["Close"].rename(columns=symbols)
    close.index = pd.DatetimeIndex(close.index).tz_localize(None)
    return close.reindex(columns=tickers)


def clean(raw, source, start=None):
    """Align dates and fill holidays, and say what was trimmed. Never extends a series past its last price."""
    raw = raw.sort_index()
    raw = raw[~raw.index.duplicated(keep="last")].where(lambda x: x > 0)
    missing = [t for t in raw if raw[t].notna().sum() == 0]
    if missing:
        raise DataError(f"No prices found for {', '.join(missing)}. Check the spelling, exchange and dates.")

    notes = []
    first = {t: raw[t].first_valid_index() for t in raw}
    last = {t: raw[t].last_valid_index() for t in raw}
    begin, finish = max(first.values()), min(last.values())
    if finish < max(last.values()) - pd.Timedelta(days=7):
        ended = min(last, key=last.get)
        notes.append(f"{ended} has no prices after {finish:%d %b %Y}, so every ticker stops there.")
    asked = pd.Timestamp(start) if start is not None else min(first.values())
    limited = min(first.values()) > asked + pd.Timedelta(days=10) and len(first) > 1
    if limited and max(first.values()) - min(first.values()) < pd.Timedelta(days=7):
        # Every ticker starting late, together, points to the data plan rather than to any one ticker.
        notes.append(
            f"{source} returned no prices before {begin:%d %b %Y} for any ticker. "
            "Your data plan may limit how far back you can go."
        )
    elif begin > asked + pd.Timedelta(days=10):
        newest = max(first, key=first.get)
        notes.append(f"{newest} has no prices before {begin:%d %b %Y}, so every ticker starts there.")

    frame = raw.loc[begin:finish].ffill()
    if len(frame) < MIN_ROWS:
        raise DataError(
            f"Only {len(frame)} days of shared history. At least {MIN_ROWS} are needed: "
            "choose a longer period or remove the newest ticker."
        )
    jumps = frame.pct_change(fill_method=None).abs()
    for t in frame:
        if jumps[t].max() > 0.5:
            day = jumps[t].idxmax()
            notes.append(f"{t} moved {jumps[t].max():.0%} on {day:%d %b %Y}. Check it is not a data error.")
    return Prices(frame, source, notes)


def load_prices(tickers, start, end, source, api_key=None):
    """Clean adjusted closes for the tickers from the chosen source."""
    if source == EODHD:
        raw = _fetch_eodhd(tickers, start, end, api_key)
    elif source == YAHOO:
        raw = _fetch_yahoo(tickers, start, end)
    else:
        raise DataError(f"Unknown data source: {source}.")
    return clean(raw, source, start)


def _fred(start, end):
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    resp = requests.get(url, params={"id": "DGS3MO", "cosd": str(start), "coed": str(end)}, timeout=TIMEOUT)
    resp.raise_for_status()
    t = pd.read_csv(io.StringIO(resp.text), index_col=0, parse_dates=True)
    return pd.to_numeric(t["DGS3MO"], errors="coerce")


def _treasury(start, end):
    def year(y):
        url = (
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{y}/all"
        )
        params = {"type": "daily_treasury_bill_rates", "field_tdr_date_value": y, "_format": "csv"}
        resp = requests.get(url, params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        t = pd.read_csv(io.StringIO(resp.text), index_col="Date", parse_dates=True)
        return pd.to_numeric(t["13 WEEKS COUPON EQUIVALENT"], errors="coerce")

    with ThreadPoolExecutor(4) as pool:
        years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
        return pd.concat(list(pool.map(year, years))).sort_index().loc[str(start) : str(end)]


def load_risk_free(start, end):
    """Daily 3-month Treasury rate: FRED first, Treasury.gov if FRED is down."""
    begin = (pd.Timestamp(start) - pd.Timedelta(days=10)).date()  # so the first price date has a rate behind it
    for fetch, source in ((_fred, "FRED DGS3MO"), (_treasury, "Treasury.gov 13-week bill")):
        try:
            rate = fetch(begin, end).dropna() / 100
        except (requests.RequestException, ValueError, KeyError):
            continue
        rate = rate[~rate.index.duplicated(keep="last")]
        if not rate.empty:
            return RiskFree(rate, source)
    raise DataError("Could not load Treasury rates from FRED or Treasury.gov. Switch to a fixed rate.")


def align_rate(rate, dates):
    """The latest rate known on each date. Dates before the first rate use the first rate."""
    return rate.reindex(rate.index.union(dates)).ffill().bfill().reindex(dates)
