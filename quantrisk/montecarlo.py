"""Monte Carlo price simulation with Geometric Brownian Motion, optionally with fat-tailed shocks."""

import numpy as np

from quantrisk import TRADING_DAYS


def log_returns(prices):
    """Log of today's price over yesterday's. Log returns add across days."""
    return np.log(prices / prices.shift(1)).dropna()


def estimate(prices):
    """Annual drift mu and volatility sigma from log returns.

    Under GBM the mean log return per year is mu - sigma^2/2, so mu = mean_log*252 + sigma^2/2.
    """
    lr = log_returns(prices)
    sigma = float(lr.std(ddof=1) * np.sqrt(TRADING_DAYS))
    return float(lr.mean() * TRADING_DAYS + 0.5 * sigma**2), sigma


def drift_standard_error(sigma, n_returns):
    """Roughly sigma / sqrt(years of data)."""
    return sigma / np.sqrt(n_returns / TRADING_DAYS)


def _fat_tail_scale(rng, shape, df):
    """Multiplier that turns normal shocks into Student-t shocks with the SAME variance."""
    if df <= 2:
        raise ValueError("Student-t shocks need more than 2 degrees of freedom to have a finite variance.")
    return np.sqrt((df - 2) / rng.chisquare(df, shape))


def simulate(s0, mu, sigma, days, n_paths, seed=None, df=None):
    """All paths at once. Returns (n_paths, days + 1); the first column is s0.

    df=None draws normal shocks (GBM). A number draws Student-t shocks with that many degrees of freedom.
    """
    dt = 1 / TRADING_DAYS
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, days))
    if df is not None:
        z *= _fat_tail_scale(rng, z.shape, df)
    steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    paths = s0 * np.exp(np.cumsum(steps, axis=1))
    return np.hstack([np.full((n_paths, 1), float(s0)), paths])


def simulate_portfolio(prices, weights, days, n_paths, seed=None, df=None, drift=None, s0=100.0):
    """Buy-and-hold portfolio of correlated assets. Returns (n_paths, days + 1) starting at s0.

    Asset shocks share the historical covariance of log returns. `drift` replaces every asset's
    estimated annual drift when given. Works day by day so memory does not grow with asset count.
    """
    lr = log_returns(prices)
    cov = np.atleast_2d(lr.cov().values)  # daily
    mean = lr.mean().values if drift is None else drift / TRADING_DAYS - 0.5 * np.diag(cov)
    vals, vecs = np.linalg.eigh(cov)  # a matrix square root that tolerates near-duplicate assets
    root = vecs * np.sqrt(np.clip(vals, 0, None))
    rng = np.random.default_rng(seed)
    level = np.zeros((n_paths, len(weights)))
    out = np.empty((n_paths, days + 1))
    out[:, 0] = s0
    for day in range(1, days + 1):
        z = rng.standard_normal(level.shape)
        if df is not None:
            z *= _fat_tail_scale(rng, (n_paths, 1), df)  # one draw per day: crashes hit all assets together
        level += mean + z @ root.T
        out[:, day] = s0 * (np.exp(level) @ np.asarray(weights))
    return out


def bands(paths, q=(5, 50, 95)):
    """Percentiles across paths at every day. Rows follow q."""
    return np.percentile(paths, q, axis=0)


def summary(paths, s0):
    """End-of-horizon prices, probabilities, Value at Risk and expected shortfall."""
    end = paths[:, -1]
    p5 = np.percentile(end, 5)
    return {
        "Start price": float(s0),
        "5th pct": float(p5),
        "Median": float(np.median(end)),
        "Mean": float(end.mean()),
        "95th pct": float(np.percentile(end, 95)),
        "P(end below start)": float((end < s0).mean()),
        "P(end down 20%+)": float((end < 0.8 * s0).mean()),
        "P(end up 20%+)": float((end > 1.2 * s0).mean()),
        "VaR 95%": float(1 - p5 / s0),
        "Expected shortfall 95%": float(1 - end[end <= p5].mean() / s0),
    }
