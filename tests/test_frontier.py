import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from quantrisk import frontier as FR
from quantrisk import metrics as M
from quantrisk.synthetic import synthetic_prices

R = M.daily_returns(synthetic_prices())
MU, COV = FR.annualise(R)


# ---- The guide's six Project 2 checks ----
def test_two_asset_variance_by_hand():
    cov = pd.DataFrame([[0.04, 0.006], [0.006, 0.01]])
    _, vol, _ = FR.stats(np.array([0.5, 0.5]), pd.Series([0.1, 0.06]), cov)
    assert vol**2 == pytest.approx(0.25 * 0.04 + 0.25 * 0.01 + 2 * 0.25 * 0.006)


def test_random_weights_sum_to_one():
    cloud = FR.random_portfolios(MU, COV, n=500)
    assert np.allclose(cloud[MU.index].sum(axis=1), 1) and (cloud[MU.index].values >= 0).all()


@pytest.mark.parametrize("cap", [1.0, 0.4])
def test_optimiser_beats_every_random_portfolio(cap):
    cloud = FR.random_portfolios(MU, COV, n=5000, cap=cap)
    assert FR.stats(FR.max_sharpe(MU, COV, cap=cap), MU, COV)[2] >= cloud.Sharpe.max() - 1e-9


@pytest.mark.parametrize("cap", [1.0, 0.4])
def test_min_vol_is_lowest_volatility(cap):
    cloud = FR.random_portfolios(MU, COV, n=5000, cap=cap)
    assert FR.stats(FR.min_vol(MU, COV, cap), MU, COV)[1] <= cloud.Vol.min() + 1e-9


@pytest.mark.parametrize("cap", [1.0, 0.4, 0.2])
def test_optimal_weights_are_valid(cap):
    w = FR.max_sharpe(MU, COV, cap=cap)
    assert w.sum() == pytest.approx(1) and (w >= 0).all() and (w <= cap + 1e-6).all()


@pytest.mark.parametrize("cap", [1.0, 0.4])
def test_frontier_vol_rises_with_return(cap):
    assert FR.frontier(MU, COV, points=15, cap=cap).Vol.is_monotonic_increasing


# ---- The guide's printed offline results ----
def test_matches_guide_output():
    best = FR.random_portfolios(MU, COV).Sharpe.max()
    w_ms, w_mv = FR.max_sharpe(MU, COV), FR.min_vol(MU, COV)
    assert best == pytest.approx(0.902, abs=0.00051)
    assert FR.stats(w_ms, MU, COV) == pytest.approx((0.102, 0.067, 0.921), abs=0.00051)
    assert FR.stats(np.full(5, 0.2), MU, COV) == pytest.approx((0.116, 0.154, 0.493), abs=0.00051)
    assert w_ms == pytest.approx([0.04, 0.44, 0, 0, 0.51], abs=0.0055)
    assert w_mv == pytest.approx([0, 0.08, 0.02, 0.04, 0.86], abs=0.0055)


def test_min_vol_improves_on_guide_solver():
    # The guide prints Sharpe 0.592 for this portfolio. Its solver minimises raw variance (about 0.002), which is
    # small beside SciPy's default tolerance, so it stops early. Rescaling the objective finds lower variance.
    guide = minimize(
        lambda w: w @ COV.values @ w,
        np.full(5, 0.2),
        method="SLSQP",
        bounds=[(0, 1)] * 5,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
    ).x
    assert FR.stats(guide, MU, COV) == pytest.approx((0.068, 0.047, 0.592), abs=0.00051)
    assert FR.stats(FR.min_vol(MU, COV), MU, COV)[1] < FR.stats(guide, MU, COV)[1]


# ---- Additions ----
def test_unconstrained_case_matches_closed_form():
    # Two uncorrelated assets: tangency weights are proportional to excess return / variance.
    mu, cov = pd.Series([0.10, 0.07]), pd.DataFrame([[0.04, 0.0], [0.0, 0.01]])
    raw = np.array([0.06 / 0.04, 0.03 / 0.01])
    assert FR.max_sharpe(mu, cov, 0.04) == pytest.approx(raw / raw.sum(), abs=1e-4)
    assert FR.min_vol(mu, cov) == pytest.approx([0.2, 0.8], abs=1e-4)


def test_impossible_cap_is_explained():
    with pytest.raises(ValueError, match="Raise the cap"):
        FR.max_sharpe(MU, COV, cap=0.1)


def test_single_asset_works():
    mu, cov = MU[["STEADY"]], COV.loc[["STEADY"], ["STEADY"]]
    assert FR.max_sharpe(mu, cov) == pytest.approx([1.0])


def test_out_of_sample_weights_never_see_the_test_period():
    table, growth, w = FR.out_of_sample(R, 0.04, split=0.6)
    cut = int(len(R) * 0.6)
    tampered = R.copy()
    tampered.iloc[cut:] = tampered.iloc[cut:] * -3
    pd.testing.assert_frame_equal(w, FR.out_of_sample(tampered, 0.04, split=0.6)[2])
    assert growth.index[0] == R.index[cut]
    assert table.loc["Equal weight", "Out-of-sample Sharpe"] == pytest.approx(M.sharpe(R.iloc[cut:].mean(axis=1), 0.04))


@pytest.mark.parametrize("seed", range(8))
def test_optimiser_is_reliable_on_random_assets(seed):
    rng = np.random.default_rng(seed)
    for _ in range(6):
        k = int(rng.integers(2, 9))
        shared = rng.normal(0, 0.008, (400, 1)) * rng.uniform(0, 1.5, k)
        noise = rng.normal(0, rng.uniform(0.002, 0.04, k), (400, k))
        mu, cov = FR.annualise(pd.DataFrame(rng.normal(0.0004, 0.0006, k) + shared + noise))
        cap = 1.0 if rng.random() < 0.5 else 0.6
        assert len(FR.frontier(mu, cov, points=20, cap=cap)) == 20
        if FR.highest_return(mu, cap) > 0.04:
            cloud = FR.random_portfolios(mu, cov, n=2000, cap=cap)
            best = FR.stats(FR.max_sharpe(mu, cov, cap=cap), mu, cov)[2]
            assert best >= cloud.Sharpe.max() - 1e-6
