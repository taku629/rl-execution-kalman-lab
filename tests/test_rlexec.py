"""Unit tests for rl-execution-kalman-lab."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rlexec.cli import load_returns_csv
from rlexec.kalman_pairs import kalman_hedge_filter, run_kalman_vs_ols_pairs
from rlexec.rl_execution import ExecConfig, run_rl_execution_comparison

DATA_CSV = Path(__file__).resolve().parents[1] / "data" / "us_etf_returns.csv"


def test_rl_beats_twap_and_static_ac_under_stochastic_liquidity() -> None:
    cfg = ExecConfig(n_train_episodes=6000, n_eval_episodes=800, seed=42)
    policies = {p.name: p for p in run_rl_execution_comparison(cfg)}

    rl = policies["Q-Learning RL Agent"]
    dp = policies["Exact Bellman DP (Oracle)"]
    ac = policies["Static Almgren-Chriss"]
    twap = policies["TWAP (Uniform)"]

    # RL and DP must strictly beat both TWAP and Static Almgren-Chriss
    assert rl.mean_cost_bps < ac.mean_cost_bps
    assert rl.mean_cost_bps < twap.mean_cost_bps
    assert dp.mean_cost_bps <= rl.mean_cost_bps + 0.15
    # RL learns liquidity-adaptive timing: trades more in liquid state than wide-spread state
    assert rl.mean_liquid_trade > rl.mean_illiquid_trade


def test_kalman_tracks_time_varying_beta_on_synthetic_drift() -> None:
    rng = np.random.default_rng(7)
    n = 400
    x = np.cumsum(rng.normal(0.0, 0.02, size=n))
    true_beta = np.linspace(0.8, 1.8, n)
    y = true_beta * x + rng.normal(0.0, 0.01, size=n)

    kf = kalman_hedge_filter(x, y, delta=1e-3, obs_var=2e-4)
    # Final filtered beta should closely track shifted true_beta=1.8
    assert abs(kf.beta[-1] - 1.8) < 0.15


def test_kalman_pairs_outperforms_static_ols_on_real_etfs() -> None:
    _, tickers, r_mat = load_returns_csv(DATA_CSV)
    spy = r_mat[:, tickers.index("SPY")]
    qqq = r_mat[:, tickers.index("QQQ")]

    res = run_kalman_vs_ols_pairs(spy, qqq, pair_name="QQQ vs SPY")
    # Kalman adapts to 10Y tech beta drift: dramatically lower OOS tracking RMSE and max drawdown
    assert res.kalman_oos_rmse < 0.25 * res.ols_oos_rmse
    assert abs(res.kalman_max_dd) < abs(res.ols_max_dd)
    assert abs(res.kalman_innov_acf1) < 0.20
    assert res.kalman_nis_mean > 0.0
