"""Return and risk metrics. Pure functions: no network, no plotting.

Every function accepts a Series (one asset) or a DataFrame (one column per asset).
`rf` is always an ANNUAL rate as a decimal: either one number, or a Series of
daily-observed annual rates that shares the returns' dates.
"""

import numpy as np
import pandas as pd

from quantrisk import TRADING_DAYS


def daily_returns(prices):
    """Simple daily returns: today's price / yesterday's price - 1."""
    return prices.pct_change(fill_method=None).dropna()


def excess_returns(r, rf=0.0):
    """Daily return minus that day's share of the annual risk-free rate."""
    if isinstance(rf, pd.Series):
        daily = rf.reindex(r.index) / TRADING_DAYS
        if daily.isna().any():
            raise ValueError("The risk-free series does not cover every return date.")
        return r.sub(daily, axis=0)
    return r - rf / TRADING_DAYS


def annual_return(r):
    """Compound annual growth rate implied by the daily returns."""
    return (1 + r).prod() ** (TRADING_DAYS / len(r)) - 1


def annual_vol(r):
    """Daily standard deviation scaled by sqrt(252)."""
    return r.std(ddof=1) * np.sqrt(TRADING_DAYS)


def sharpe(r, rf=0.0):
    """Annualised Sharpe: mean excess return / standard deviation of excess return."""
    ex = excess_returns(r, rf)
    return ex.mean() / ex.std(ddof=1) * np.sqrt(TRADING_DAYS)


def sharpe_standard_error(r, rf=0.0):
    """Standard error of the annualised Sharpe (Lo, 2002), assuming independent daily returns."""
    daily = sharpe(r, rf) / np.sqrt(TRADING_DAYS)
    return np.sqrt((1 + 0.5 * daily**2) / len(r)) * np.sqrt(TRADING_DAYS)


def rolling_sharpe(r, rf=0.0, window=TRADING_DAYS):
    """Sharpe over a trailing window, to show how unstable a single number is."""
    ex = excess_returns(r, rf)
    roll = ex.rolling(window)
    return (roll.mean() / roll.std(ddof=1) * np.sqrt(TRADING_DAYS)).dropna(how="all")


def sortino(r, rf=0.0):
    """Like Sharpe, but the denominator only counts returns below the risk-free rate."""
    ex = excess_returns(r, rf)
    downside = np.sqrt((ex.clip(upper=0.0) ** 2).mean())
    return ex.mean() / downside * np.sqrt(TRADING_DAYS)


def equity_curve(r):
    """Growth of 1 unit invested."""
    return (1 + r).cumprod()


def drawdown_series(r):
    """Fall from the previous peak, as a negative fraction. The peak includes the starting value of 1."""
    eq = equity_curve(r)
    return eq / eq.cummax().clip(lower=1.0) - 1


def max_drawdown(r):
    """Worst peak-to-trough fall over the whole period (zero or negative)."""
    return drawdown_series(r).min()


def calmar(r):
    """Compound annual return divided by the size of the worst drawdown."""
    return annual_return(r) / abs(max_drawdown(r))


def scorecard(prices, rf=0.04):
    """One row per ticker, ranked by Sharpe, with the return rank beside it."""
    r = daily_returns(prices)
    s, se = sharpe(r, rf), sharpe_standard_error(r, rf)
    t = pd.DataFrame(
        {
            "Ann. return": annual_return(r),
            "Ann. vol": annual_vol(r),
            "Sharpe": s,
            "Sharpe low": s - 1.96 * se,
            "Sharpe high": s + 1.96 * se,
            "Sortino": sortino(r, rf),
            "Max drawdown": max_drawdown(r),
            "Calmar": calmar(r),
        }
    )
    # Flat prices give 0/0; keep the row but leave its ratios blank and unranked.
    t = t.replace([np.inf, -np.inf], np.nan)
    t["Return rank"] = t["Ann. return"].rank(ascending=False, method="min").astype("Int64")
    t["Sharpe rank"] = t["Sharpe"].rank(ascending=False, method="min").astype("Int64")
    return t.sort_values("Sharpe", ascending=False)
