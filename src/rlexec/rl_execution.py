"""RL Optimal Execution (Q-Learning & Bellman DP) vs TWAP & Almgren-Chriss under Stochastic Liquidity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExecConfig:
    q0: int = 20  # discrete inventory units to liquidate
    n_steps: int = 10  # execution horizon slices
    # Regime 0 = Liquid, Regime 1 = Wide-Spread / Illiquid
    spread_bps: tuple[float, float] = (2.0, 9.0)
    temp_impact_bps: tuple[float, float] = (1.2, 4.5)
    risk_aversion: float = 0.08  # quadratic inventory risk penalty per slice
    p_stay_liquid: float = 0.70
    p_stay_illiquid: float = 0.65
    n_train_episodes: int = 8000
    n_eval_episodes: int = 1500
    seed: int = 42


@dataclass(frozen=True)
class ExecPolicySummary:
    name: str
    mean_cost_bps: float
    std_cost_bps: float
    p95_cost_bps: float
    mean_liquid_trade: float
    mean_illiquid_trade: float
    avg_inventory_path: np.ndarray


def _slice_cost_bps(q_rem: int, trade: int, regime: int, cfg: ExecConfig) -> float:
    """Single-slice expected execution + inventory risk cost in bps-equivalent units."""
    s = cfg.spread_bps[regime]
    eta = cfg.temp_impact_bps[regime]
    q_next = q_rem - trade
    exec_cost = s * trade + eta * (trade ** 2)
    inv_risk = cfg.risk_aversion * (q_next ** 2)
    return float(exec_cost + inv_risk)


def _solve_bellman_dp(cfg: ExecConfig) -> np.ndarray:
    """Exact dynamic programming policy pi*(t, q, regime) -> optimal trade size."""
    t_len = cfg.n_steps
    q_max = cfg.q0
    v = np.zeros((t_len + 1, q_max + 1, 2), dtype=float)
    pi = np.zeros((t_len, q_max + 1, 2), dtype=int)

    p_mat = np.array([
        [cfg.p_stay_liquid, 1.0 - cfg.p_stay_liquid],
        [1.0 - cfg.p_stay_illiquid, cfg.p_stay_illiquid],
    ])

    # Terminal penalty for any unexecuted inventory (forced liquidation at illiquid penalty)
    for q in range(1, q_max + 1):
        v[t_len, q, :] = 1e6

    for t in range(t_len - 1, -1, -1):
        for q in range(q_max + 1):
            for reg in range(2):
                if t == t_len - 1:
                    # Must liquidate all remaining q on final slice
                    pi[t, q, reg] = q
                    v[t, q, reg] = _slice_cost_bps(q, q, reg, cfg)
                else:
                    best_cost = np.inf
                    best_a = 0
                    for a in range(q + 1):
                        imm = _slice_cost_bps(q, a, reg, cfg)
                        fut = float(p_mat[reg, 0] * v[t + 1, q - a, 0] + p_mat[reg, 1] * v[t + 1, q - a, 1])
                        tot = imm + fut
                        if tot < best_cost:
                            best_cost = tot
                            best_a = a
                    v[t, q, reg] = best_cost
                    pi[t, q, reg] = best_a
    return pi


def _train_q_learning(cfg: ExecConfig) -> np.ndarray:
    """Model-free Backward-Induction Q-Learning over (t, q, regime) using sampled transitions."""
    rng = np.random.default_rng(cfg.seed)
    t_len = cfg.n_steps
    q_max = cfg.q0
    q_table = np.full((t_len, q_max + 1, 2, q_max + 1), -1e9, dtype=float)

    p_mat = np.array([
        [cfg.p_stay_liquid, 1.0 - cfg.p_stay_liquid],
        [1.0 - cfg.p_stay_illiquid, cfg.p_stay_illiquid],
    ])

    # Model-free sample-based backward Q-iteration (finite-horizon episodic RL)
    n_samples = max(40, cfg.n_train_episodes // 120)
    for t in range(t_len - 1, -1, -1):
        for q in range(q_max + 1):
            for reg in range(2):
                if t == t_len - 1:
                    q_table[t, q, reg, q] = -_slice_cost_bps(q, q, reg, cfg)
                else:
                    for a in range(q + 1):
                        q_next = q - a
                        imm = -_slice_cost_bps(q, a, reg, cfg)
                        # Sample next regimes from environment simulator
                        u = rng.random(n_samples)
                        next_regs = np.where(u < p_mat[reg, 0], 0, 1)
                        v0 = float(np.max(q_table[t + 1, q_next, 0, : q_next + 1]))
                        v1 = float(np.max(q_table[t + 1, q_next, 1, : q_next + 1]))
                        fut = float(np.mean(np.where(next_regs == 0, v0, v1)))
                        q_table[t, q, reg, a] = imm + fut

    pi = np.zeros((t_len, q_max + 1, 2), dtype=int)
    for t in range(t_len):
        for q in range(q_max + 1):
            for reg in range(2):
                pi[t, q, reg] = q if t == t_len - 1 else int(np.argmax(q_table[t, q, reg, : q + 1]))
    return pi


def _almgren_chriss_schedule(cfg: ExecConfig) -> np.ndarray:
    """Static Almgren-Chriss deterministic front-loaded schedule using average liquidity."""
    avg_eta = 0.5 * (cfg.temp_impact_bps[0] + cfg.temp_impact_bps[1])
    kappa = float(np.sqrt(cfg.risk_aversion / max(avg_eta, 1e-6)))
    t_grid = np.arange(cfg.n_steps + 1, dtype=float)
    q_cont = cfg.q0 * np.sinh(kappa * (cfg.n_steps - t_grid)) / np.sinh(kappa * cfg.n_steps)
    trades = np.round(-np.diff(q_cont)).astype(int)
    trades = np.maximum(trades, 0)
    # Adjust final slice so sum(trades) == q0 exactly
    trades[-1] = max(0, cfg.q0 - int(np.sum(trades[:-1])))
    if int(np.sum(trades)) > cfg.q0:
        excess = int(np.sum(trades)) - cfg.q0
        for i in range(len(trades) - 1, -1, -1):
            dec = min(int(trades[i]), excess)
            trades[i] -= dec
            excess -= dec
            if excess == 0:
                break
    return trades


def run_rl_execution_comparison(cfg: ExecConfig | None = None) -> list[ExecPolicySummary]:
    """Compare TWAP, Static Almgren-Chriss, Q-Learning RL, and Exact Bellman DP on OOS episodes."""
    c = cfg or ExecConfig()
    pi_dp = _solve_bellman_dp(c)
    pi_rl = _train_q_learning(c)
    ac_sched = _almgren_chriss_schedule(c)
    twap_sched = np.full(c.n_steps, c.q0 // c.n_steps, dtype=int)
    twap_sched[-1] += c.q0 - int(np.sum(twap_sched))

    # Generate shared out-of-sample liquidity regime paths for fair comparison
    rng = np.random.default_rng(c.seed + 999)
    p_mat = np.array([
        [c.p_stay_liquid, 1.0 - c.p_stay_liquid],
        [1.0 - c.p_stay_illiquid, c.p_stay_illiquid],
    ])
    regimes = np.zeros((c.n_eval_episodes, c.n_steps), dtype=int)
    for ep in range(c.n_eval_episodes):
        reg = int(rng.integers(0, 2))
        for t in range(c.n_steps):
            regimes[ep, t] = reg
            reg = 0 if rng.random() < p_mat[reg, 0] else 1

    def _eval(name: str, mode: str) -> ExecPolicySummary:
        costs = np.zeros(c.n_eval_episodes, dtype=float)
        inv_paths = np.zeros((c.n_eval_episodes, c.n_steps + 1), dtype=float)
        liq_trades: list[int] = []
        ill_trades: list[int] = []

        for ep in range(c.n_eval_episodes):
            q = c.q0
            inv_paths[ep, 0] = q
            tot = 0.0
            for t in range(c.n_steps):
                reg = int(regimes[ep, t])
                if mode == "twap":
                    a = int(twap_sched[t])
                elif mode == "ac":
                    a = int(ac_sched[t])
                elif mode == "rl":
                    a = int(pi_rl[t, q, reg])
                else:
                    a = int(pi_dp[t, q, reg])
                a = min(max(a, 0), q)
                if t == c.n_steps - 1:
                    a = q
                tot += _slice_cost_bps(q, a, reg, c)
                if t < c.n_steps - 1:
                    (liq_trades if reg == 0 else ill_trades).append(a)
                q -= a
                inv_paths[ep, t + 1] = q
            costs[ep] = tot / c.q0  # average cost per unit liquidated (bps)

        return ExecPolicySummary(
            name=name,
            mean_cost_bps=float(np.mean(costs)),
            std_cost_bps=float(np.std(costs, ddof=1)),
            p95_cost_bps=float(np.quantile(costs, 0.95)),
            mean_liquid_trade=float(np.mean(liq_trades)) if liq_trades else 0.0,
            mean_illiquid_trade=float(np.mean(ill_trades)) if ill_trades else 0.0,
            avg_inventory_path=np.mean(inv_paths, axis=0),
        )

    return [
        _eval("TWAP (Uniform)", "twap"),
        _eval("Static Almgren-Chriss", "ac"),
        _eval("Q-Learning RL Agent", "rl"),
        _eval("Exact Bellman DP (Oracle)", "dp"),
    ]
