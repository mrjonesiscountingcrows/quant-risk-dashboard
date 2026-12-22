import numpy as np
import pandas as pd
import pytest

from quantrisk import metrics as M
from quantrisk.synthetic import synthetic_prices

PX = synthetic_prices()


# ---- The guide's eight Project 1 checks ----
def test_sharpe_matches_hand_calc():
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.004])
    # Worked by hand: mean 0.0058; squared deviations sum to 0.0003728; /4 = 0.0000932
    assert M.sharpe(r) == pytest.approx(0.0058 / 0.0000932**0.5 * 252**0.5)


def test_sharpe_subtracts_risk_free():
    r = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 500))
    assert M.sharpe(r, rf=0.05) < M.sharpe(r, rf=0.0)


def test_sortino_ignores_upside_volatility():
    base = pd.Series([0.01, -0.01] * 100)
    spiky = base.where(base < 0, 0.03)  # bigger gains, identical losses
    assert M.sortino(spiky) > M.sortino(base)


def test_max_drawdown_hand_case():
    r = pd.Series([0.10, -0.20, 0.05])  # 1 -> 1.1 -> 0.88 -> 0.924
    assert M.max_drawdown(r) == pytest.approx(0.88 / 1.1 - 1)


def test_drawdown_counts_loss_from_day_one():
    assert M.max_drawdown(pd.Series([-0.10, 0.02])) == pytest.approx(-0.10)


def test_drawdown_never_positive():
    assert (M.drawdown_series(M.daily_returns(PX)) <= 1e-12).all().all()


def test_annual_return_of_constant_growth():
    assert M.annual_return(pd.Series([0.0005] * 252)) == pytest.approx(1.0005**252 - 1)


def test_scorecard_ranks_are_a_permutation():
    t = M.scorecard(PX, 0.04)
    assert sorted(t["Sharpe rank"]) == list(range(1, len(t) + 1))
    assert t["Sharpe"].is_monotonic_decreasing


# ---- The guide's printed offline scorecard ----
GUIDE = {
    "STEADY": (0.137, 0.117, 0.816, 1.205, -0.117, 1.171, 2, 1),
    "ROCKET": (0.139, 0.456, 0.425, 0.624, -0.470, 0.296, 1, 2),
    "FLAT": (0.061, 0.049, 0.420, 0.602, -0.041, 1.511, 4, 3),
    "DEFENS": (0.072, 0.152, 0.268, 0.384, -0.261, 0.275, 3, 4),
    "CYCLIC": (0.029, 0.284, 0.101, 0.143, -0.440, 0.066, 5, 5),
}


def test_scorecard_matches_guide_output():
    cols = ["Ann. return", "Ann. vol", "Sharpe", "Sortino", "Max drawdown", "Calmar", "Return rank", "Sharpe rank"]
    t = M.scorecard(PX, 0.04)
    assert list(t.index) == list(GUIDE)
    for name, expected in GUIDE.items():
        assert t.loc[name, cols].astype(float).values == pytest.approx(expected, abs=0.00051)


# ---- Additions ----
def test_constant_risk_free_series_equals_scalar():
    r = M.daily_returns(PX)
    pd.testing.assert_series_equal(M.sharpe(r, pd.Series(0.04, index=r.index)), M.sharpe(r, 0.04))


def test_risk_free_series_must_cover_dates():
    r = M.daily_returns(PX)
    with pytest.raises(ValueError, match="cover"):
        M.sharpe(r, pd.Series(0.04, index=r.index[:-5]))


def test_sharpe_standard_error_matches_simulation():
    rng = np.random.default_rng(3)
    r = pd.DataFrame(rng.normal(0.0005, 0.01, (1260, 3000)))
    assert M.sharpe(r).std() == pytest.approx(M.sharpe_standard_error(r).mean(), rel=0.05)


def test_rolling_sharpe_last_value_is_the_trailing_window():
    r = M.daily_returns(PX)
    pd.testing.assert_series_equal(M.rolling_sharpe(r, 0.04).iloc[-1], M.sharpe(r.iloc[-252:], 0.04), check_names=False)


def test_flat_asset_is_kept_but_unranked():
    px = PX[["STEADY", "FLAT"]].assign(FLAT=100.0)
    t = M.scorecard(px, 0.0)
    assert pd.isna(t.loc["FLAT", "Sharpe"]) and pd.isna(t.loc["FLAT", "Sharpe rank"])
