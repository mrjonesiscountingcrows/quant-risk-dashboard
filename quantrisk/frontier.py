"""Mean-variance portfolios: random cloud, SLSQP optimiser, frontier and out-of-sample test.

All portfolios are long-only and fully invested. `cap` is the maximum weight per asset.
Portfolio maths uses ARITHMETIC annual returns (daily mean x 252), not compound growth.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quantrisk import TRADING_DAYS, metrics


def annualise(r):
    """Annual expected return vector and annual covariance matrix from daily returns."""
    return r.mean() * TRADING_DAYS, r.cov() * TRADING_DAYS


def stats(w, mu, cov, rf=0.04):
    """Return, volatility and Sharpe of one weight vector."""
    ret = float(np.dot(w, mu))
    vol = float(np.sqrt(w @ np.asarray(cov) @ w))
    return ret, vol, (ret - rf) / vol


def random_portfolios(mu, cov, rf=0.04, n=20_000, seed=1, cap=1.0):
    """Uniform long-only random weights, scored in one vectorised step. Draws above the cap are dropped."""
    w = np.random.default_rng(seed).dirichlet(np.ones(len(mu)), n)
    w = w[w.max(axis=1) <= cap + 1e-12]
    ret = w @ mu.values
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov.values, w))  # w' Cov w for every row at once
    out = pd.DataFrame(w, columns=mu.index)
    out["Return"], out["Vol"], out["Sharpe"] = ret, vol, (ret - rf) / vol
    return out


def _solve(objective, gradient, k, cap=1.0, target=None, start=None):
    """Minimise over long-only weights that sum to 1. `target` is an optional (asset returns, portfolio return)."""
    if cap * k < 1 - 1e-9:
        raise ValueError(f"A {cap:.0%} cap on {k} assets cannot add up to 100%. Raise the cap.")
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(k)}]
    if target is not None:
        mu, wanted = target
        cons.append({"type": "eq", "fun": lambda w: w @ mu - wanted, "jac": lambda w: mu})
    equal = np.full(k, 1 / k)
    # Near an exact solution SLSQP can stop with a line-search error, so retry with a looser tolerance.
    for x0, ftol in ((equal if start is None else start, 1e-10), (equal, 1e-8), (equal, 1e-6)):
        res = minimize(
            objective,
            x0,
            jac=gradient,
            method="SLSQP",
            bounds=[(0, min(cap, 1.0))] * k,
            constraints=cons,
            options={"maxiter": 500, "ftol": ftol},
        )
        if res.success:
            w = np.clip(res.x, 0, None)
            return w / w.sum()
    raise RuntimeError(f"The optimiser did not converge: {res.message}")


def max_sharpe(mu, cov, rf=0.04, cap=1.0):
    """The tangency portfolio. Only meaningful when at least one asset beats the risk-free rate."""
    c, excess = cov.values, mu.values - rf

    def objective(w):
        return -(w @ excess) / np.sqrt(w @ c @ w)

    def gradient(w):
        vol = np.sqrt(w @ c @ w)
        return -excess / vol + (w @ excess) * (c @ w) / vol**3

    # Sharpe has a single peak only where returns beat the risk-free rate, so also start from the
    # highest-return portfolio, which is in that region whenever any allowed portfolio is.
    starts = (None, _highest_return_weights(mu, min(cap, 1.0)))
    return min((_solve(objective, gradient, len(mu), cap, start=x0) for x0 in starts), key=objective)


def _variance(cov):
    """Portfolio variance and its gradient, scaled by average asset variance so solver tolerances suit any asset."""
    c = cov.values / np.trace(cov.values) * len(cov)
    return lambda w: w @ c @ w, lambda w: 2 * c @ w


def min_vol(mu, cov, cap=1.0):
    """The minimum-variance portfolio."""
    return _solve(*_variance(cov), len(mu), cap)


def _highest_return_weights(mu, cap):
    """Fill the highest-return assets up to the cap until 100% is invested."""
    w, left = np.zeros(len(mu)), 1.0
    for i in np.argsort(mu.values)[::-1]:
        w[i] = min(cap, left)
        left -= w[i]
    return w


def highest_return(mu, cap=1.0):
    """Best reachable return under the cap."""
    return float(_highest_return_weights(mu, cap) @ mu.values)


def frontier(mu, cov, points=40, cap=1.0):
    """Lowest volatility for each target return, from the min-vol portfolio to the highest return."""
    w = min_vol(mu, cov, cap)
    lo, hi = stats(w, mu, cov)[0], highest_return(mu, cap)
    rows = []
    for wanted in np.linspace(lo, lo + (hi - lo) * 0.999, points):
        w = _solve(*_variance(cov), len(mu), cap, (mu.values, wanted), start=w)
        rows.append((wanted, stats(w, mu, cov)[1]))
    return pd.DataFrame(rows, columns=["Return", "Vol"])


def out_of_sample(r, rf=0.04, split=0.6, cap=1.0):
    """Choose weights on the first part of the history, then grade them on the rest.

    Weights are held fixed and rebalanced daily, before costs. Equal weight is the benchmark:
    it needs no estimates, so beating it is the test of whether optimising added anything.
    """
    cut = int(len(r) * split)
    train, test = r.iloc[:cut], r.iloc[cut:]

    def rate(part):
        return rf.reindex(part.index) if isinstance(rf, pd.Series) else rf

    mu, cov = annualise(train)
    weights = {
        "Max Sharpe": max_sharpe(mu, cov, float(np.mean(rate(train))), cap),
        "Min volatility": min_vol(mu, cov, cap),
        "Equal weight": np.full(len(mu), 1 / len(mu)),
    }
    rows = {}
    for name, w in weights.items():
        rows[name] = {
            "In-sample Sharpe": metrics.sharpe(train @ w, rate(train)),
            "Out-of-sample Sharpe": metrics.sharpe(test @ w, rate(test)),
            "Out-of-sample return": metrics.annual_return(test @ w),
            "Out-of-sample max drawdown": metrics.max_drawdown(test @ w),
        }
    growth = pd.DataFrame({name: metrics.equity_curve(test @ w) for name, w in weights.items()})
    return pd.DataFrame(rows).T, growth, pd.DataFrame(weights, index=r.columns)
