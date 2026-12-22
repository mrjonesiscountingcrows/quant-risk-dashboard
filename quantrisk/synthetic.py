"""Invented prices for tests and the public demo. NEVER present these as market data."""

import numpy as np
import pandas as pd

NAMES = ["ROCKET", "STEADY", "CYCLIC", "DEFENS", "FLAT"]


def synthetic_prices(seed=11, days=1260):
    """Five fictional assets with correlated random returns (same generator as the build guide)."""
    mu = np.array([0.22, 0.10, 0.13, 0.07, 0.03])  # annual drift (invented)
    vol = np.array([0.45, 0.12, 0.28, 0.15, 0.05])  # annual volatility (invented)
    corr = np.array(
        [
            [1.0, 0.2, 0.6, 0.2, 0.0],
            [0.2, 1.0, 0.3, 0.5, 0.1],
            [0.6, 0.3, 1.0, 0.3, 0.0],
            [0.2, 0.5, 0.3, 1.0, 0.1],
            [0.0, 0.1, 0.0, 0.1, 1.0],
        ]
    )
    cov_d = np.outer(vol, vol) * corr / 252
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(mu / 252 - 0.5 * vol**2 / 252, cov_d, size=days)
    idx = pd.bdate_range(end="2026-12-04", periods=days)
    return pd.DataFrame(100 * np.exp(np.cumsum(z, axis=0)), index=idx, columns=NAMES)
