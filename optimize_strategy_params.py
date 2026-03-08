#!/usr/bin/env python3
"""Grid-search optimizer for backtest strategy parameters.

Focus: optimize RCI period and MA durations (plus related thresholds) for the
`rci_ma` strategy on local OHLCV CSV files.

Outputs:
- backtest_results/optimization_rci_ma.csv
- backtest_results/optimization_rci_ma_top20.csv

Usage examples:
  python optimize_strategy_params.py
  python optimize_strategy_params.py --stocklist stocklist.txt
  python optimize_strategy_params.py --objective sharpe --topn 30
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import backtest_tushare_strategy as bt


RESULT_DIR = Path("backtest_results")


def parse_int_list(raw: str) -> list[int]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    return [int(v) for v in values]


def parse_float_list(raw: str) -> list[float]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    return [float(v) for v in values]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize strategy parameters by grid search on local CSV backtests."
    )
    parser.add_argument("--data-dir", default="data", help="Data folder (default: data)")
    parser.add_argument(
        "--stocklist",
        default=None,
        help="Optional stocklist file (one ticker per line) to limit optimization scope",
    )
    parser.add_argument("--initial-cash", type=float, default=100000.0)
    parser.add_argument("--commission-rate", type=float, default=0.003)
    parser.add_argument("--min-commission", type=float, default=5.0)

    parser.add_argument("--strategy", default="rci_ma", choices=["rci_ma"])
    parser.add_argument("--fast-ma-list", default="10,20,30")
    parser.add_argument("--slow-ma-list", default="40,60,90")
    parser.add_argument("--vol-ma-list", default="10,20")
    parser.add_argument("--rci-period-list", default="6,9,12,18")
    parser.add_argument("--rci-entry-list", default="0,20,40")
    parser.add_argument("--rci-exit-list", default="-60,-40,-20")

    parser.add_argument(
        "--objective",
        choices=["sharpe", "total_return", "cagr", "max_drawdown"],
        default="sharpe",
        help="Metric to rank parameter combinations",
    )
    parser.add_argument("--topn", type=int, default=20, help="How many top rows to output")
    return parser.parse_args()


def build_combinations(args: argparse.Namespace) -> list[dict[str, float | int | str]]:
    fast_list = parse_int_list(args.fast_ma_list)
    slow_list = parse_int_list(args.slow_ma_list)
    vol_list = parse_int_list(args.vol_ma_list)
    rci_period_list = parse_int_list(args.rci_period_list)
    rci_entry_list = parse_float_list(args.rci_entry_list)
    rci_exit_list = parse_float_list(args.rci_exit_list)

    combos: list[dict[str, float | int | str]] = []
    for fast_ma, slow_ma, vol_ma, rci_period, rci_entry, rci_exit in itertools.product(
        fast_list,
        slow_list,
        vol_list,
        rci_period_list,
        rci_entry_list,
        rci_exit_list,
    ):
        if fast_ma >= slow_ma:
            continue
        if rci_entry <= rci_exit:
            continue
        combos.append(
            {
                "strategy": args.strategy,
                "fast_ma": fast_ma,
                "slow_ma": slow_ma,
                "vol_ma": vol_ma,
                "rci_period": rci_period,
                "rci_entry": rci_entry,
                "rci_exit": rci_exit,
                "breakout_window": 55,
                "exit_window": 20,
            }
        )
    return combos


def objective_sort_key(objective: str) -> tuple[str, bool]:
    if objective == "max_drawdown":
        # Larger max_drawdown is better because values are negative; -0.10 > -0.40.
        return "avg_max_drawdown", False
    if objective == "total_return":
        return "avg_total_return", False
    if objective == "cagr":
        return "avg_cagr", False
    return "avg_sharpe", False


def run_combo(
    combo: dict[str, float | int | str],
    targets: dict[str, Path],
    args: argparse.Namespace,
) -> dict[str, float | int | str]:
    metrics_rows: list[dict[str, float]] = []

    bt_args = SimpleNamespace(
        data_dir=args.data_dir,
        stocklist=args.stocklist,
        initial_cash=args.initial_cash,
        commission_rate=args.commission_rate,
        min_commission=args.min_commission,
        strategy=combo["strategy"],
        fast_ma=int(combo["fast_ma"]),
        slow_ma=int(combo["slow_ma"]),
        vol_ma=int(combo["vol_ma"]),
        breakout_window=int(combo["breakout_window"]),
        exit_window=int(combo["exit_window"]),
        rci_period=int(combo["rci_period"]),
        rci_entry=float(combo["rci_entry"]),
        rci_exit=float(combo["rci_exit"]),
        plot=False,
    )

    failures = 0
    for ticker, csv_path in targets.items():
        try:
            m, _, _ = bt.backtest_one(ticker, csv_path, bt_args)
            metrics_rows.append(
                {
                    "sharpe": m.sharpe_ratio,
                    "total_return": m.total_return,
                    "cagr": m.cagr,
                    "max_drawdown": m.max_drawdown,
                    "num_trades": float(m.num_trades),
                }
            )
        except Exception:
            failures += 1

    if not metrics_rows:
        return {
            **combo,
            "tested_symbols": len(targets),
            "success_symbols": 0,
            "failed_symbols": failures,
            "avg_sharpe": float("nan"),
            "avg_total_return": float("nan"),
            "avg_cagr": float("nan"),
            "avg_max_drawdown": float("nan"),
            "avg_num_trades": float("nan"),
            "score": float("nan"),
        }

    df = pd.DataFrame(metrics_rows)
    avg_sharpe = float(df["sharpe"].replace([np.inf, -np.inf], np.nan).dropna().mean())
    avg_total_return = float(df["total_return"].mean())
    avg_cagr = float(df["cagr"].replace([np.inf, -np.inf], np.nan).dropna().mean())
    avg_max_drawdown = float(df["max_drawdown"].mean())
    avg_num_trades = float(df["num_trades"].mean())

    return {
        **combo,
        "tested_symbols": len(targets),
        "success_symbols": len(metrics_rows),
        "failed_symbols": failures,
        "avg_sharpe": avg_sharpe,
        "avg_total_return": avg_total_return,
        "avg_cagr": avg_cagr,
        "avg_max_drawdown": avg_max_drawdown,
        "avg_num_trades": avg_num_trades,
        "score": avg_sharpe,
    }


def main() -> int:
    args = parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return 1

    stock_filter = None
    if args.stocklist:
        try:
            stock_filter = bt.load_stocklist(Path(args.stocklist))
        except ValueError as exc:
            print(exc)
            return 1

    targets = bt.find_csv_targets(data_dir, stock_filter)
    if not targets:
        print("No CSV files found for optimization")
        return 1

    combos = build_combinations(args)
    if not combos:
        print("No valid parameter combinations after constraints")
        return 1

    print(f"Target symbols: {len(targets)}")
    print(f"Total parameter combinations: {len(combos)}")

    rows: list[dict[str, float | int | str]] = []
    for idx, combo in enumerate(combos, start=1):
        row = run_combo(combo, targets, args)
        rows.append(row)
        if idx % 20 == 0 or idx == len(combos):
            print(f"Progress: {idx}/{len(combos)} combinations completed")

    df = pd.DataFrame(rows)

    sort_col, ascending = objective_sort_key(args.objective)
    df = df.sort_values(by=sort_col, ascending=ascending, na_position="last").reset_index(drop=True)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    full_out = RESULT_DIR / f"optimization_{args.strategy}.csv"
    top_out = RESULT_DIR / f"optimization_{args.strategy}_top{args.topn}.csv"

    df.to_csv(full_out, index=False)
    df.head(args.topn).to_csv(top_out, index=False)

    best = df.iloc[0]
    print("\nOptimization finished")
    print(f"Full results: {full_out}")
    print(f"Top results:  {top_out}")
    print(
        "Best combo | "
        f"fast_ma={best['fast_ma']}, slow_ma={best['slow_ma']}, vol_ma={best['vol_ma']}, "
        f"rci_period={best['rci_period']}, rci_entry={best['rci_entry']}, rci_exit={best['rci_exit']}"
    )
    print(
        "Best avg metrics | "
        f"Sharpe={best['avg_sharpe']:.3f}, TotalRet={best['avg_total_return']:.2%}, "
        f"CAGR={best['avg_cagr']:.2%}, MaxDD={best['avg_max_drawdown']:.2%}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
