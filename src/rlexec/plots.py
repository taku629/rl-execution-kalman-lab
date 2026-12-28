"""SVG visualizations for rl-execution-kalman-lab."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rlexec.kalman_pairs import PairsComparisonResult
from rlexec.rl_execution import ExecPolicySummary


def plot_rl_execution_comparison(policies: list[ExecPolicySummary], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    names = [p.name.replace(" ", "\n") for p in policies]
    means = [p.mean_cost_bps for p in policies]
    cols = ["#95a5a6", "#d62728", "#1f77b4", "#2ca02c"]
    bars = ax1.bar(names, means, color=cols, width=0.55)
    for b, m in zip(bars, means, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, m + 0.15, f"{m:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylabel("Mean Execution + Risk Cost (bps / unit)")
    ax1.set_title("OOS Execution Cost Under Stochastic Liquidity (1,500 Episodes)")
    ax1.grid(axis="y", alpha=0.25)

    x = np.arange(len(policies))
    w = 0.35
    ax2.bar(x - w / 2, [p.mean_liquid_trade for p in policies], w, label="Liquid Regime Trade", color="#2ca02c")
    ax2.bar(x + w / 2, [p.mean_illiquid_trade for p in policies], w, label="Wide-Spread Regime Trade", color="#d62728")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8)
    ax2.set_ylabel("Mean Trade Size per Slice")
    ax2.set_title("Liquidity-Adaptive Execution Behavior")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def plot_kalman_pairs(res: PairsComparisonResult, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.6), gridspec_kw={"height_ratios": [1.5, 1.0]})

    ax1.plot(res.ols_equity, color="#d62728", lw=1.6, label=f"Static OLS Pairs (SR={res.ols_sharpe:+.2f}, MaxDD={res.ols_max_dd*100:.1f}%)")
    ax1.plot(res.kalman_equity, color="#1f77b4", lw=2.2, label=f"Kalman Filter Dynamic Pairs (SR={res.kalman_sharpe:+.2f}, MaxDD={res.kalman_max_dd*100:.1f}%)")
    ax1.set_title(f"Out-of-Sample Pairs Trading ({res.pair_name}, Real 10Y US ETFs, 5 bps cost)")
    ax1.set_ylabel("Growth of $1")
    ax1.legend(fontsize=8.5, loc="upper left")
    ax1.grid(alpha=0.25)

    ax2.plot(res.kalman_out.beta, color="#2ca02c", lw=1.5, label="Kalman Time-Varying Hedge Ratio beta_t")
    ax2.axhline(res.ols_beta, color="#d62728", ls="--", lw=1.3, label=f"Static OLS beta = {res.ols_beta:.3f}")
    ax2.set_xlabel("Trading Days")
    ax2.set_ylabel("Hedge Ratio beta_t")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
