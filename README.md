# Quant Risk Dashboard

[![Tests](https://github.com/mrjonesiscountingcrows/quant-risk-dashboard/actions/workflows/tests.yml/badge.svg)](https://github.com/mrjonesiscountingcrows/quant-risk-dashboard/actions/workflows/tests.yml)

Type in stock tickers and see how well each paid for its risk, what mix of them worked best, and what range of prices is plausible next.

| Page | Question | Method |
|---|---|---|
| **Risk-adjusted return** | Which asset paid the most for its risk? | Sharpe with confidence intervals, Sortino, drawdown, Calmar, rolling Sharpe |
| **Efficient frontier** | What mix gave the best return for its risk? | 20,000 random portfolios, SLSQP optimiser, weight cap, out-of-sample test against equal weight |
| **Monte Carlo** | What range of prices is plausible? | Geometric Brownian Motion or fat-tailed shocks, loss probabilities, VaR, expected shortfall, correlated portfolios |

*Educational project, not investment advice.*

## What it looks like

These screenshots use **synthetic data**: the assets and prices are invented.

![Efficient frontier page with synthetic data](docs/frontier_synthetic.jpg)

| Risk-adjusted return | Monte Carlo |
|---|---|
| ![Risk-adjusted return page with synthetic data](docs/sharpe_synthetic.jpg) | ![Monte Carlo page with synthetic data](docs/montecarlo_synthetic.jpg) |

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streamlit run app.py
```

It opens with synthetic data: five invented assets, so no key is needed.

### Use real tickers

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, which git ignores. `LOCAL_MODE = true` turns on Yahoo Finance. Add an EODHD key, in quotes, to use EODHD as well. Some EODHD plans return only the last year of prices.

To compare the two sources, run `uv run python scripts/compare_sources.py SPY AAPL`.

**Do not set either value on a public deployment.** Yahoo data and personal EODHD plans are for personal use only. Without `LOCAL_MODE`, the app offers only synthetic data and a box where visitors can enter their own EODHD key.

## Tests

```bash
uv run pytest -n 6
```

The tests run offline. They cover:

- **Known answers:** hand calculations, closed-form results, and the printed results in the build guide this project started from.
- **Optimiser:** it must match or beat random search on many random sets of assets.
- **Out-of-sample test:** changing the later data must not change the chosen weights.
- **Data:** bad tickers, short histories, delisted stocks and provider errors, with API keys kept out of every message.
- **Pages:** each one runs in both public and local mode.

## Assumptions

| Assumption | Value |
|---|---|
| Prices | Daily closes adjusted for splits and dividends, up to yesterday |
| Trading days per year | 252 |
| Risk-free rate | 3-month Treasury on each date (FRED `DGS3MO`, or Treasury.gov if FRED is down). Synthetic data uses a fixed rate, 4% by default |
| Portfolios | Long-only, fully invested, no trading costs |
| Simulation | 10,000 paths, seed 42. Fat tails use Student-t shocks with 5 degrees of freedom |

## Limitations

- Five years of data gives a noisy Sharpe ratio: the 95% interval is close to ±0.9.
- The optimiser treats past average returns as expected returns, which amplifies luck.
- Simulated volatility is constant, and there are no price jumps.
- Returns are in each listing's own currency, with no conversion.

## Layout

```
app.py          entry point and navigation
views/          the three pages and the shared sidebar
quantrisk/      maths, data loading, charts and Excel export (maths has no network or UI code)
scripts/        cross-check of EODHD against Yahoo Finance
tests/          offline tests
prompts/        how AI was used to build this
```

## Credits

The project idea, core formulas and 21 of the tests come from *3 Quant Finance Projects for Your Resume: Complete Build Guide* by nishantaqc. The dashboard, data layer, confidence intervals, out-of-sample test, weight cap, fat tails, tail-risk measures and portfolio simulation were added here.
