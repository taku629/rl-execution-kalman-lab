"""CLI entrypoint for rl-execution-kalman-lab."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rlexec.kalman_pairs import run_kalman_vs_ols_pairs
from rlexec.plots import plot_kalman_pairs, plot_rl_execution_comparison
from rlexec.rl_execution import ExecConfig, run_rl_execution_comparison


def load_returns_csv(csv_path: Path) -> tuple[list[str], list[str], np.ndarray]:
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        tickers = header[1:]
        dates: list[str] = []
        rows: list[list[float]] = []
        for row in reader:
            dates.append(row[0])
            rows.append([float(x) for x in row[1:]])
    return dates, tickers, np.asarray(rows, dtype=float)


def run_all(csv_path: Path, figures_dir: Path, out_dir: Path) -> None:
    dates, tickers, r_mat = load_returns_csv(csv_path)

    policies = run_rl_execution_comparison(ExecConfig())
    spy = r_mat[:, tickers.index("SPY")]
    qqq = r_mat[:, tickers.index("QQQ")]
    iwm = r_mat[:, tickers.index("IWM")]

    pair_qqq = run_kalman_vs_ols_pairs(spy, qqq, pair_name="QQQ vs SPY")
    pair_iwm = run_kalman_vs_ols_pairs(spy, iwm, pair_name="IWM vs SPY")

    plot_rl_execution_comparison(policies, figures_dir / "rl_execution_comparison.svg")
    plot_kalman_pairs(pair_qqq, figures_dir / "kalman_pairs_qqq_spy.svg")

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "date_range": f"{dates[0]}..{dates[-1]}",
        "rl_execution": [
            {
                "name": p.name,
                "mean_cost_bps": p.mean_cost_bps,
                "p95_cost_bps": p.p95_cost_bps,
                "mean_liquid_trade": p.mean_liquid_trade,
                "mean_illiquid_trade": p.mean_illiquid_trade,
            }
            for p in policies
        ],
        "kalman_pairs": [
            {
                "pair": pr.pair_name,
                "ols_beta": pr.ols_beta,
                "ols_oos_rmse": pr.ols_oos_rmse,
                "kalman_oos_rmse": pr.kalman_oos_rmse,
                "ols_sharpe": pr.ols_sharpe,
                "ols_max_dd": pr.ols_max_dd,
                "kalman_sharpe": pr.kalman_sharpe,
                "kalman_max_dd": pr.kalman_max_dd,
                "kalman_nis_mean": pr.kalman_nis_mean,
                "kalman_innov_acf1": pr.kalman_innov_acf1,
            }
            for pr in (pair_qqq, pair_iwm)
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== rl-execution-kalman-lab Summary ===")
    print("OOS Optimal Execution Under Stochastic Spread/Impact (1,500 episodes):")
    for p in policies:
        print(
            f"  - {p.name:26s}: MeanCost={p.mean_cost_bps:5.2f} bps | p95={p.p95_cost_bps:5.2f} bps | "
            f"AvgTrade(Liquid={p.mean_liquid_trade:.2f}, Illiquid={p.mean_illiquid_trade:.2f})"
        )
    print(f"Real 10Y US ETF Pairs Trading ({dates[0]}..{dates[-1]}, 5 bps cost):")
    for pr in (pair_qqq, pair_iwm):
        print(
            f"  - {pr.pair_name:10s}: Static OLS (RMSE={pr.ols_oos_rmse:.4f}, SR={pr.ols_sharpe:+.2f}, MaxDD={pr.ols_max_dd*100:.1f}%) vs "
            f"Kalman Filter (RMSE={pr.kalman_oos_rmse:.4f}, SR={pr.kalman_sharpe:+.2f}, MaxDD={pr.kalman_max_dd*100:.1f}%, "
            f"NIS={pr.kalman_nis_mean:.2f}, ACF1={pr.kalman_innov_acf1:+.3f})"
        )
    print(f"Saved 2 SVG figures to {figures_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rlexec")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Run RL Optimal Execution & Kalman Filter Pairs study")
    p_run.add_argument("--csv", type=Path, default=Path("data/us_etf_returns.csv"))
    p_run.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    p_run.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.cmd == "run":
        run_all(args.csv, args.figures_dir, args.out)


if __name__ == "__main__":
    main()
