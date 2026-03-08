#!/usr/bin/env python3
"""Sweep portfolio target position counts (e.g., 3/4/5) and compare results.

This script runs `portfolio_backtest_topn.py` repeatedly and aggregates the
summary outputs into one comparison table.

Usage:
  python sweep_portfolio_positions.py
  python sweep_portfolio_positions.py --positions 3,4,5 --objective sharpe_ratio
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


RESULT_DIR = Path("backtest_results")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep target portfolio positions and rank the outcomes."
    )
    parser.add_argument(
        "--positions",
        default="3,4,5",
        help="Comma-separated position counts to test (default: 3,4,5)",
    )
    parser.add_argument(
        "--strategy",
        default="rci_ma",
        choices=["sma_trend", "donchian_breakout", "rci_ma"],
        help="Signal strategy to use for portfolio runs",
    )
    parser.add_argument("--stocklist", default=None, help="Optional stock list filter")
    parser.add_argument(
        "--objective",
        default="sharpe_ratio",
        choices=["sharpe_ratio", "total_return", "cagr", "max_drawdown"],
        help="Metric used for ranking",
    )
    return parser.parse_args()


def parse_positions(raw: str) -> list[int]:
    out: list[int] = []
    for x in raw.split(","):
        x = x.strip()
        if not x:
            continue
        v = int(x)
        if v < 1:
            raise ValueError(f"Invalid position count: {v}")
        out.append(v)
    if not out:
        raise ValueError("No valid positions provided")
    return out


def run_one(position_count: int, strategy: str, stocklist: str | None) -> Path:
    cmd = [
        sys.executable,
        "portfolio_backtest_topn.py",
        "--target-positions",
        str(position_count),
        "--strategy",
        strategy,
    ]
    if stocklist:
        cmd.extend(["--stocklist", stocklist])

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"Backtest failed for target-positions={position_count}")

    summary_path = RESULT_DIR / f"portfolio_top{position_count}_{strategy}_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Expected summary not found: {summary_path}")
    return summary_path


def main() -> int:
    args = parse_args()

    try:
        positions = parse_positions(args.positions)
    except ValueError as exc:
        print(exc)
        return 1

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[pd.DataFrame] = []
    for p in positions:
        print(f"Running portfolio backtest for target-positions={p}...")
        summary_path = run_one(p, args.strategy, args.stocklist)
        df = pd.read_csv(summary_path)
        rows.append(df)

    merged = pd.concat(rows, ignore_index=True)

    ascending = args.objective == "max_drawdown"
    ranked = merged.sort_values(args.objective, ascending=ascending).reset_index(drop=True)

    out_path = RESULT_DIR / f"portfolio_position_sweep_{args.strategy}.csv"
    ranked.to_csv(out_path, index=False)

    best = ranked.iloc[0]
    print("\nSweep finished")
    print(f"Output: {out_path}")
    print(
        "Best setting | "
        f"target_positions={int(best['target_positions'])}, "
        f"Sharpe={best['sharpe_ratio']:.3f}, "
        f"TotalRet={best['total_return']:.2%}, "
        f"CAGR={best['cagr']:.2%}, "
        f"MaxDD={best['max_drawdown']:.2%}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
