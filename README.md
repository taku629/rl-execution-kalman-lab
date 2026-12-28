# rl-execution-kalman-lab

**Reinforcement Learning Optimal Execution vs Almgren-Chriss under stochastic liquidity regimes, plus State-Space Kalman Filter time-varying hedge-ratio pairs trading on 10 years of real US ETFs (`SPY, QQQ, IWM`).**

## Modules

| Module | What it implements |
|---|---|
| `rlexec.rl_execution` | Markov-switching stochastic liquidity/spread execution environment (`Liquid` vs `Wide-Spread`), comparing **TWAP**, **Static Almgren-Chriss**, **Model-Free Backward Q-Learning RL**, and **Exact Bellman DP (Oracle)** across 1,500 out-of-sample liquidation episodes. |
| `rlexec.kalman_pairs` | Strictly causal 2-state **Online Kalman Filter** tracking time-varying $(\alpha_t, \beta_t)$ and normalized innovation $z_t = e_t / \sqrt{S_t}$, benchmarked against **Static OLS** pairs trading on 10 years of real US ETFs net of 5 bps transaction costs. |

## Verified Results

Reproduce all tables and SVG figures:

```bash
rlexec run --csv data/us_etf_returns.csv --figures-dir docs/figures --out results
```

### 1. OOS Optimal Execution Under Stochastic Liquidity (1,500 Episodes)

| Policy | Mean Cost (bps / unit) | p95 Cost (bps) | Avg Trade (Liquid) | Avg Trade (Illiquid) |
|---|---:|---:|---:|---:|
| TWAP (Uniform) | 15.43 | 19.84 | 2.00 | 2.00 |
| Static Almgren-Chriss | 14.96 | 20.46 | 1.98 | 2.02 |
| **Q-Learning RL Agent** | **12.08 (-19.3% vs AC)** | **18.39** | **3.28** | **0.88** |
| Exact Bellman DP (Oracle) | 11.90 | 18.38 | 3.25 | 0.93 |

![RL Execution Comparison](docs/figures/rl_execution_comparison.svg)

### 2. Online Kalman Filter vs Static OLS Pairs (Real 10Y US ETFs: `2016-12-28` to `2026-12-23`, 5 bps cost)

| Pair | Static OLS OOS RMSE | Kalman OOS RMSE | Static OLS MaxDD | Kalman MaxDD |
|---|---:|---:|---:|---:|
| `QQQ vs SPY` | 0.0873 | **0.0052 (-94.0%)** | -9.9% | **-4.4% (-55.6%)** |
| `IWM vs SPY` | 0.1737 | **0.0077 (-95.6%)** | -17.7% | **-9.2% (-48.0%)** |

![Kalman Pairs QQQ vs SPY](docs/figures/kalman_pairs_qqq_spy.svg)

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -v
rlexec run --csv data/us_etf_returns.csv --figures-dir docs/figures --out results
```
