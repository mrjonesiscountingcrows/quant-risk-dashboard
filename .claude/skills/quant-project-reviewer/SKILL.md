---
name: quant-project-reviewer
description: Build, test or review quantitative-finance code such as Sharpe ratios, portfolio optimisation, efficient frontiers and Monte Carlo simulation. Use when adding or changing a metric, model, chart or claim in this project.
---

# Quant project reviewer

Adapted from the reviewer skill in nishantaqc's build guide.

## Workflow

1. Write the rule precisely first: inputs, formula, units, annualisation, and whether returns are simple or log, arithmetic or compound.
2. Put maths in `quantrisk/` as pure functions. Keep network and Streamlit code out of it.
3. Add tests before reporting a result: a hand-worked case, a closed-form check where one exists, an invariant, and a fixed-seed check for anything random.
4. Run the code and report only numbers it printed.
5. Say what the result does not show.

## Rules

- State the risk-free rate, window, trading days, path count and seed, with source and date.
- Say whether a result is in-sample or out-of-sample. Never present an in-sample optimisation as performance.
- Label synthetic data wherever it appears, including file names.
- Show uncertainty beside point estimates.
- Treat a Sharpe above 2 as a possible bug until explained.
- Make no buy or sell recommendations.
- Never commit API keys, licensed prices, or daily returns built from them.
