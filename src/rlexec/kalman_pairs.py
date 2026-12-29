"""State-Space Kalman Filter Time-Varying Hedge-Ratio Pairs Trading on Real US ETFs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KalmanFilterOutput:
    alpha: np.ndarray  # filtered intercept alpha_t
    beta: np.ndarray  # filtered time-varying hedge ratio beta_t
    innovation: np.ndarray  # 1-step-ahead prediction error e_t
    z_score: np.ndarray  # causal normalized innovation z_t = e_t / sqrt(S_t)


@dataclass(frozen=True)
class PairsComparisonResult:
    pair_name: str
    kalman_out: KalmanFilterOutput
    ols_beta: float
    ols_oos_rmse: float
    kalman_oos_rmse: float
    ols_sharpe: float
    ols_max_dd: float
    ols_equity: np.ndarray
    kalman_sharpe: float
    kalman_max_dd: float
    kalman_equity: np.ndarray
    kalman_nis_mean: float
    kalman_innov_acf1: float


def kalman_hedge_filter(
    log_x: np.ndarray,
    log_y: np.ndarray,
    delta: float = 1e-4,
    obs_var: float = 1e-3,
) -> KalmanFilterOutput:
    """Online 2-state Kalman Filter for y_t = alpha_t + beta_t * x_t + eps_t.

    Strictly causal: z_score[t] uses ONLY prior estimate theta_{t|t-1}.
    """
    x = np.asarray(log_x, dtype=float)
    y = np.asarray(log_y, dtype=float)
    n = len(x)

    theta = np.array([0.0, 1.0], dtype=float)
    p_cov = np.eye(2, dtype=float) * 1.0
    q_cov = (delta / max(1.0 - delta, 1e-9)) * np.eye(2, dtype=float)

    alpha_arr = np.zeros(n, dtype=float)
    beta_arr = np.zeros(n, dtype=float)
    innov_arr = np.zeros(n, dtype=float)
    z_arr = np.zeros(n, dtype=float)

    for t in range(n):
        # Predict
        p_pred = p_cov + q_cov
        h = np.array([1.0, x[t]], dtype=float)
        y_hat = float(h @ theta)
        e_t = float(y[t] - y_hat)
        s_t = float(h @ p_pred @ h + obs_var)

        innov_arr[t] = e_t
        z_arr[t] = e_t / float(np.sqrt(max(s_t, 1e-12)))

        # Update
        k_gain = (p_pred @ h) / max(s_t, 1e-12)
        theta = theta + k_gain * e_t
        p_cov = p_pred - np.outer(k_gain, h) @ p_pred

        alpha_arr[t] = theta[0]
        beta_arr[t] = theta[1]

    return KalmanFilterOutput(
        alpha=alpha_arr,
        beta=beta_arr,
        innovation=innov_arr,
        z_score=z_arr,
    )


def _sim_pairs(
    rx: np.ndarray,
    ry: np.ndarray,
    z: np.ndarray,
    beta: np.ndarray,
    start: int,
    entry_z: float = 1.5,
    exit_z: float = 0.25,
    cost_bps: float = 5.0,
) -> tuple[float, float, np.ndarray]:
    n = len(rx)
    cost = cost_bps * 1e-4
    pos = 0.0
    rets = np.zeros(n - start, dtype=float)

    for k, t in enumerate(range(start, n)):
        # Signal strictly from t-1
        zt = float(z[t - 1])
        new_pos = pos
        if pos == 0.0:
            if zt > entry_z:
                new_pos = -1.0  # short spread: short Y, long beta * X
            elif zt < -entry_z:
                new_pos = 1.0  # long spread: long Y, short beta * X
        elif (pos > 0.0 and zt > -exit_z) or (pos < 0.0 and zt < exit_z):
            new_pos = 0.0

        b_t = float(np.clip(beta[t - 1], 0.2, 3.0))
        norm = 1.0 + abs(b_t)
        spread_r = (ry[t] - b_t * rx[t]) / norm
        tc = abs(new_pos - pos) * cost
        rets[k] = new_pos * spread_r - tc
        pos = new_pos

    eq = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(eq)
    max_dd = float(np.min(eq / peak - 1.0))
    vol = float(np.std(rets, ddof=1) * np.sqrt(252.0))
    sharpe = float((np.mean(rets) * 252.0) / max(vol, 1e-12))
    return sharpe, max_dd, eq


def run_kalman_vs_ols_pairs(
    rx: np.ndarray,
    ry: np.ndarray,
    pair_name: str,
    train_window: int = 250,
) -> PairsComparisonResult:
    """Compare Static OLS vs Online Kalman Filter pairs trading out-of-sample (5 bps cost)."""
    log_x = np.cumsum(rx)
    log_y = np.cumsum(ry)

    # 1. Static OLS fit strictly on initial train_window
    x_tr = log_x[:train_window]
    y_tr = log_y[:train_window]
    a_mat = np.column_stack([np.ones_like(x_tr), x_tr])
    ols_alpha, ols_beta = [float(v) for v in np.linalg.lstsq(a_mat, y_tr, rcond=None)[0]]
    ols_spread = log_y - (ols_alpha + ols_beta * log_x)
    tr_mu = float(np.mean(ols_spread[:train_window]))
    tr_sd = float(np.std(ols_spread[:train_window], ddof=1)) + 1e-8
    ols_z = (ols_spread - tr_mu) / tr_sd
    ols_sr, ols_dd, ols_eq = _sim_pairs(
        rx, ry, ols_z, np.full_like(rx, ols_beta), start=train_window
    )

    # 2. Online Kalman Filter (calibrates obs_var causally on train_window residual variance)
    tr_innov_var = float(np.var(np.diff(ols_spread[:train_window]), ddof=1))
    kf = kalman_hedge_filter(log_x, log_y, delta=1e-4, obs_var=max(tr_innov_var, 1e-5))
    kf_sr, kf_dd, kf_eq = _sim_pairs(rx, ry, kf.z_score, kf.beta, start=train_window, entry_z=1.2, exit_z=0.2)

    ols_oos_rmse = float(np.sqrt(np.mean(ols_spread[train_window:] ** 2)))
    kf_oos_rmse = float(np.sqrt(np.mean(kf.innovation[train_window:] ** 2)))
    z_oos = kf.z_score[train_window:]
    nis_mean = float(np.mean(z_oos * z_oos))
    zc = z_oos - float(np.mean(z_oos))
    innov_acf1 = float(np.dot(zc[:-1], zc[1:]) / max(float(np.dot(zc, zc)), 1e-12))

    return PairsComparisonResult(
        pair_name=pair_name,
        kalman_out=kf,
        ols_beta=ols_beta,
        ols_oos_rmse=ols_oos_rmse,
        kalman_oos_rmse=kf_oos_rmse,
        ols_sharpe=ols_sr,
        ols_max_dd=ols_dd,
        ols_equity=ols_eq,
        kalman_sharpe=kf_sr,
        kalman_max_dd=kf_dd,
        kalman_equity=kf_eq,
        kalman_nis_mean=nis_mean,
        kalman_innov_acf1=innov_acf1,
    )
