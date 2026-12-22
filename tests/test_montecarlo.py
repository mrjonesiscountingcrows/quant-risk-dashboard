import numpy as np
import pandas as pd
import pytest

from quantrisk import montecarlo as G
from quantrisk.synthetic import synthetic_prices

PX = synthetic_prices()


# ---- The guide's seven Project 3 checks ----
def test_paths_shape_start_and_positive():
    p = G.simulate(100, 0.08, 0.2, 50, 300, seed=1)
    assert p.shape == (300, 51) and (p[:, 0] == 100).all() and (p > 0).all()


@pytest.mark.parametrize("df", [None, 4])
def test_seed_reproducible(df):
    a, b = (G.simulate(100, 0.08, 0.2, 30, 50, seed=5, df=df) for _ in range(2))
    assert np.array_equal(a, b)


def test_zero_volatility_is_deterministic():
    p = G.simulate(100, 0.10, 0.0, 252, 3, seed=0)
    assert p[:, -1] == pytest.approx(100 * np.exp(0.10), rel=1e-9)


def test_terminal_mean_matches_theory():
    p = G.simulate(100, 0.08, 0.20, 252, 20_000, seed=2)
    assert p[:, -1].mean() == pytest.approx(100 * np.exp(0.08), rel=0.01)


def test_terminal_median_matches_theory():
    p = G.simulate(100, 0.08, 0.20, 252, 20_000, seed=3)
    assert np.median(p[:, -1]) == pytest.approx(100 * np.exp(0.08 - 0.5 * 0.2**2), rel=0.01)


def test_percentile_bands_are_ordered():
    b = G.bands(G.simulate(100, 0.08, 0.25, 100, 5000, seed=4))
    assert (b[0, 1:] < b[1, 1:]).all() and (b[1, 1:] < b[2, 1:]).all()


def test_volatility_is_recovered():
    p = pd.Series(G.simulate(100, 0.08, 0.25, 252 * 20, 1, seed=6)[0])
    assert G.estimate(p)[1] == pytest.approx(0.25, rel=0.05)


# ---- The guide's printed offline results ----
def test_matches_guide_output():
    px = PX["CYCLIC"]
    mu, sigma = G.estimate(px)
    s0 = float(px.iloc[-1])
    assert (mu, sigma) == pytest.approx((0.069, 0.284), abs=0.00051)
    assert G.drift_standard_error(sigma, len(px)) == pytest.approx(0.127, abs=0.00051)
    s = G.summary(G.simulate(s0, mu, sigma, 252, 10_000, seed=42), s0)
    got = [s[k] for k in ("Start price", "5th pct", "Median", "Mean", "95th pct")]
    assert got == pytest.approx([113.043, 73.018, 116.441, 121.402, 186.645], abs=0.00051)
    probs = [s[k] for k in ("P(end below start)", "P(end down 20%+)", "P(end up 20%+)")]
    assert probs == pytest.approx([0.459, 0.186, 0.296], abs=0.00051)


# ---- Additions ----
def test_fat_tails_keep_variance_but_add_extremes():
    def steps(df):
        return np.diff(np.log(G.simulate(100, 0.0, 0.2, 252, 4000, seed=7, df=df)), axis=1).ravel()

    normal, fat = steps(None), steps(5)
    assert fat.std() == pytest.approx(normal.std(), rel=0.02)
    limit = 4 * normal.std()
    assert (np.abs(fat) > limit).mean() > 10 * (np.abs(normal) > limit).mean()


def test_var_and_shortfall_by_hand():
    end = np.arange(1.0, 101.0)  # 1..100, start 100: 5th percentile is 5.95, tail is 1..5 with mean 3
    s = G.summary(np.column_stack([np.full(100, 100.0), end]), 100.0)
    assert s["VaR 95%"] == pytest.approx(1 - 0.0595)
    assert s["Expected shortfall 95%"] == pytest.approx(0.97)


def test_portfolio_of_one_asset_matches_single_asset_theory():
    mu, sigma = G.estimate(PX["STEADY"])
    p = G.simulate_portfolio(PX[["STEADY"]], [1.0], 252, 20_000, seed=8)
    assert p[:, -1].mean() == pytest.approx(100 * np.exp(mu), rel=0.01)
    assert np.log(p[:, -1] / 100).std() == pytest.approx(sigma, rel=0.02)


def test_portfolio_keeps_historical_correlation():
    # A 50/50 one-day variance depends on the correlation, so it checks the shocks are linked.
    px = PX[["ROCKET", "CYCLIC"]]
    p = G.simulate_portfolio(px, [0.5, 0.5], 1, 200_000, seed=9)
    w = np.array([0.5, 0.5])
    assert np.log(p[:, 1] / 100).std() == pytest.approx(np.sqrt(w @ G.log_returns(px).cov().values @ w), rel=0.02)


def test_portfolio_drift_override():
    p = G.simulate_portfolio(PX, np.full(5, 0.2), 252, 20_000, seed=10, drift=0.05)
    assert p[:, -1].mean() == pytest.approx(100 * np.exp(0.05), rel=0.01)
