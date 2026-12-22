"""Cross-check EODHD against Yahoo Finance over the same dates and risk-free rate.

Run: uv run python scripts/compare_sources.py SPY TLT AAPL KO JNJ
Reads EODHD_API_KEY from the environment or .streamlit/secrets.toml. Prints only; saves nothing,
because both sources are licensed for personal use.
"""

import datetime as dt
import os
import sys
import tomllib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from quantrisk import data, metrics  # noqa: E402


def api_key():
    secrets = ROOT / ".streamlit" / "secrets.toml"
    try:
        saved = tomllib.loads(secrets.read_text()) if secrets.exists() else {}
    except tomllib.TOMLDecodeError:
        raise data.DataError("Cannot read .streamlit/secrets.toml. Put quotes around the key.") from None
    return os.environ.get("EODHD_API_KEY") or saved.get("EODHD_API_KEY", "")


def main():
    tickers = data.parse_tickers(" ".join(sys.argv[1:]) or "SPY TLT AAPL KO JNJ")
    end = dt.date.today() - dt.timedelta(days=1)
    start = (pd.Timestamp(end) - pd.DateOffset(years=5)).date()
    loaded = {s: data.load_prices(tickers, start, end, s, api_key()) for s in (data.EODHD, data.YAHOO)}
    for source, prices in loaded.items():
        for note in prices.notes:
            print(f"{source}: {note}")

    a, b = (p.frame for p in loaded.values())
    dates = a.index.intersection(b.index)
    print(f"{len(dates)} shared dates, {dates[0].date()} to {dates[-1].date()}.", end=" ")
    print(f"Only in EODHD: {len(a.index.difference(dates))}. Only in Yahoo: {len(b.index.difference(dates))}.")
    ra, rb = metrics.daily_returns(a.loc[dates]), metrics.daily_returns(b.loc[dates])
    rf = data.load_risk_free(start, end)
    rate = data.align_rate(rf.rate, ra.index)
    print(f"Risk-free: {rf.source}, average {rate.mean():.2%}\n")

    gap = (ra - rb).abs()
    table = pd.DataFrame(
        {
            "Sharpe EODHD": metrics.sharpe(ra, rate),
            "Sharpe Yahoo": metrics.sharpe(rb, rate),
            "Return EODHD %": metrics.annual_return(ra) * 100,
            "Return Yahoo %": metrics.annual_return(rb) * 100,
            "Largest daily gap %": gap.max() * 100,
            "On": gap.idxmax().dt.date,
            "Days over 0.1% apart": (gap > 0.001).sum(),
        }
    )
    print(table.round(3).to_string())


if __name__ == "__main__":
    try:
        main()
    except data.DataError as err:
        sys.exit(str(err))
