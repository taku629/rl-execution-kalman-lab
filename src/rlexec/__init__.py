"""RL Optimal Execution & State-Space Kalman Filter Pairs Trading Lab."""

from rlexec.kalman_pairs import kalman_hedge_filter, run_kalman_vs_ols_pairs
from rlexec.rl_execution import ExecConfig, run_rl_execution_comparison

__all__ = [
    "ExecConfig",
    "run_rl_execution_comparison",
    "kalman_hedge_filter",
    "run_kalman_vs_ols_pairs",
]
