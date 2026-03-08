#!/usr/bin/env python3
"""Portfolio backtest with limited concurrent holdings (Top-N selection).

Purpose:
- Instead of investing in all stocks, hold only a small set (e.g., 3 to 5)
  at any time.
- Reuse strategy signals from backtest_tushare_strategy.py.

Default strategy parameters are aligned with the optimized RCI+MA result.

Usage examples:
  python portfolio_backtest_topn.py --target-positions 5
  python portfolio_backtest_topn.py --target-positions 3 --stocklist stocklist.txt
    python portfolio_backtest_topn.py --target-positions 5 --rebalance monthly
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import backtest_tushare_strategy as bt


RESULT_DIR = Path("backtest_results")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest a portfolio that holds only Top-N stocks concurrently."
    )
    parser.add_argument("--data-dir", default="data", help="Directory with OHLCV CSV files")
    parser.add_argument("--stocklist", default=None, help="Optional stock list filter")

    parser.add_argument("--initial-cash", type=float, default=500000.0)
    parser.add_argument("--commission-rate", type=float, default=0.003)
    parser.add_argument("--min-commission", type=float, default=5.0)

    parser.add_argument(
        "--target-positions",
        type=int,
        default=5,
        help="Maximum concurrent holdings, recommended 3-5 (default: 5)",
    )
    parser.add_argument(
        "--rebalance",
        choices=["daily", "weekly", "monthly"],
        default="daily",
        help="Entry rebalance frequency (default: daily)",
    )

    parser.add_argument(
        "--strategy",
        choices=["sma_trend", "donchian_breakout", "rci_ma"],
        default="rci_ma",
        help="Signal strategy for stock selection (default: rci_ma)",
    )
    parser.add_argument("--fast-ma", type=int, default=30)
    parser.add_argument("--slow-ma", type=int, default=60)
    parser.add_argument("--vol-ma", type=int, default=20)
    parser.add_argument("--breakout-window", type=int, default=55)
    parser.add_argument("--exit-window", type=int, default=20)
    parser.add_argument("--rci-period", type=int, default=12)
    parser.add_argument("--rci-entry", type=float, default=20.0)
    parser.add_argument("--rci-exit", type=float, default=-40.0)

    return parser.parse_args()


def score_row(row: pd.Series, strategy: str) -> float:
    if strategy == "rci_ma":
        rci = float(row.get("rci", 0.0))
        ma_fast = float(row.get("ma_fast", np.nan))
        ma_slow = float(row.get("ma_slow", np.nan))
        if np.isnan(ma_fast) or np.isnan(ma_slow):
            return -1e9
        return rci + 100.0 * (ma_fast / ma_slow - 1.0)

    if strategy == "donchian_breakout":
        close = float(row.get("close", np.nan))
        donchian_high = float(row.get("donchian_high", np.nan))
        if np.isnan(close) or np.isnan(donchian_high) or donchian_high <= 0:
            return -1e9
        return close / donchian_high

    ma_fast = float(row.get("ma_fast", np.nan))
    ma_slow = float(row.get("ma_slow", np.nan))
    close = float(row.get("close", np.nan))
    if np.isnan(ma_fast) or np.isnan(ma_slow) or np.isnan(close) or close <= 0:
        return -1e9
    return (ma_fast - ma_slow) / close


def load_signal_table(
    ticker: str,
    csv_path: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    raw_df = pd.read_csv(csv_path)
    signal_args = SimpleNamespace(
        strategy=args.strategy,
        fast_ma=args.fast_ma,
        slow_ma=args.slow_ma,
        vol_ma=args.vol_ma,
        breakout_window=args.breakout_window,
        exit_window=args.exit_window,
        rci_period=args.rci_period,
        rci_entry=args.rci_entry,
        rci_exit=args.rci_exit,
    )
    df = bt.prepare_dataframe(raw_df, signal_args)
    df = df[[c for c in df.columns if c in {
        "trade_date", "close", "entry_signal", "exit_signal", "ma_fast", "ma_slow", "rci", "donchian_high"
    }]].copy()
    df["ticker"] = ticker
    df["score"] = df.apply(lambda r: score_row(r, args.strategy), axis=1)
    return df


def get_union_dates(signal_tables: dict[str, pd.DataFrame]) -> list[str]:
    dates = set()
    for df in signal_tables.values():
        dates.update(df["trade_date"].astype(str).tolist())
    return sorted(dates)


def rebalance_key(trade_date: str, mode: str) -> str:
    if mode == "daily":
        return trade_date

    d = dt.datetime.strptime(trade_date, "%Y%m%d").date()
    if mode == "weekly":
        year, week, _ = d.isocalendar()
        return f"{year}-W{week:02d}"
    return f"{d.year}-{d.month:02d}"


def main() -> int:
    args = parse_args()

    if args.target_positions < 1:
        print("--target-positions must be >= 1")
        return 1
    if args.target_positions > 5:
        print("Tip: you asked for 3-5 positions; current value is > 5")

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
        print("No CSV files found for portfolio backtest")
        return 1

    signal_tables: dict[str, pd.DataFrame] = {}
    signal_lookup: dict[str, dict[str, pd.Series]] = {}

    for ticker, csv_path in targets.items():
        try:
            table = load_signal_table(ticker, csv_path, args)
        except Exception as exc:  # noqa: BLE001
            print(f"[SKIP] {ticker}: {exc}")
            continue
        signal_tables[ticker] = table
        signal_lookup[ticker] = {str(r["trade_date"]): r for _, r in table.iterrows()}

    if not signal_tables:
        print("No valid signal tables produced")
        return 1

    all_dates = get_union_dates(signal_tables)

    cash = float(args.initial_cash)
    holdings: dict[str, int] = {}
    holding_buy_date: dict[str, str] = {}
    last_price: dict[str, float] = {}

    trade_rows: list[dict[str, float | str | int]] = []
    equity_rows: list[dict[str, float | str | int]] = []
    total_fees = 0.0

    last_rebalance_key = ""

    for trade_date in all_dates:
        current_key = rebalance_key(trade_date, args.rebalance)
        is_rebalance_day = current_key != last_rebalance_key
        if is_rebalance_day:
            last_rebalance_key = current_key

        # Update last price from available data for mark-to-market.
        for ticker in signal_tables:
            row = signal_lookup[ticker].get(trade_date)
            if row is not None:
                last_price[ticker] = float(row["close"])

        # Exit positions first.
        for ticker in list(holdings.keys()):
            row = signal_lookup[ticker].get(trade_date)
            if row is None:
                continue
            if holding_buy_date.get(ticker) == trade_date:
                # T+1: shares bought today cannot be sold today.
                continue
            if bool(row.get("exit_signal", False)):
                qty = holdings[ticker]
                price = float(row["close"])
                notional = qty * price
                fee = bt.compute_commission(notional, args.commission_rate, args.min_commission)
                cash += notional - fee
                total_fees += fee
                del holdings[ticker]
                if ticker in holding_buy_date:
                    del holding_buy_date[ticker]

                trade_rows.append(
                    {
                        "trade_date": trade_date,
                        "ticker": ticker,
                        "side": "SELL",
                        "price": price,
                        "quantity": qty,
                        "notional": notional,
                        "fee": fee,
                        "cash_after": cash,
                    }
                )

        # Entry candidates only on rebalance days to reduce turnover.
        if is_rebalance_day and len(holdings) < args.target_positions:
            candidates: list[tuple[str, float, float]] = []
            for ticker in signal_tables:
                if ticker in holdings:
                    continue
                row = signal_lookup[ticker].get(trade_date)
                if row is None:
                    continue
                if bool(row.get("entry_signal", False)):
                    candidates.append((ticker, float(row["score"]), float(row["close"])))

            candidates.sort(key=lambda x: x[1], reverse=True)

            for ticker, _, price in candidates:
                if len(holdings) >= args.target_positions:
                    break

                # Equal-slot budgeting across max positions.
                free_slots = max(args.target_positions - len(holdings), 1)
                budget = cash / free_slots
                qty = bt.affordable_buy_quantity(
                    budget,
                    price,
                    args.commission_rate,
                    args.min_commission,
                )
                if qty <= 0:
                    continue

                notional = qty * price
                fee = bt.compute_commission(notional, args.commission_rate, args.min_commission)
                cost = notional + fee
                if cost > cash:
                    continue

                cash -= cost
                total_fees += fee
                holdings[ticker] = holdings.get(ticker, 0) + qty
                holding_buy_date[ticker] = trade_date

                trade_rows.append(
                    {
                        "trade_date": trade_date,
                        "ticker": ticker,
                        "side": "BUY",
                        "price": price,
                        "quantity": qty,
                        "notional": notional,
                        "fee": fee,
                        "cash_after": cash,
                    }
                )

        holdings_value = 0.0
        for ticker, qty in holdings.items():
            px = last_price.get(ticker)
            if px is not None:
                holdings_value += qty * px

        equity_rows.append(
            {
                "trade_date": trade_date,
                "cash": cash,
                "holdings_value": holdings_value,
                "equity": cash + holdings_value,
                "positions": len(holdings),
            }
        )

    equity_df = pd.DataFrame(equity_rows)
    equity_df["daily_return"] = equity_df["equity"].pct_change().replace([np.inf, -np.inf], np.nan)

    final_value = float(equity_df.iloc[-1]["equity"])
    total_return = final_value / args.initial_cash - 1.0
    sharpe = bt.safe_sharpe(equity_df["daily_return"])
    cagr = bt.safe_cagr(float(args.initial_cash), final_value, len(equity_df))
    maxdd = bt.max_drawdown(equity_df["equity"])

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"portfolio_top{args.target_positions}_{args.strategy}_{args.rebalance}"
    equity_out = RESULT_DIR / f"{suffix}_equity.csv"
    trades_out = RESULT_DIR / f"{suffix}_trades.csv"
    summary_out = RESULT_DIR / f"{suffix}_summary.csv"

    equity_df.to_csv(equity_out, index=False)
    pd.DataFrame(trade_rows).to_csv(trades_out, index=False)

    summary_df = pd.DataFrame(
        [
            {
                "strategy": args.strategy,
                "target_positions": args.target_positions,
                "rebalance": args.rebalance,
                "initial_cash": args.initial_cash,
                "final_value": final_value,
                "total_return": total_return,
                "cagr": cagr,
                "sharpe_ratio": sharpe,
                "max_drawdown": maxdd,
                "total_fees": total_fees,
                "num_trades": len(trade_rows),
                "avg_positions": float(equity_df["positions"].mean()),
                "max_positions": int(equity_df["positions"].max()),
            }
        ]
    )
    summary_df.to_csv(summary_out, index=False)

    print("Portfolio backtest finished")
    print(f"Strategy: {args.strategy}")
    print(f"Target positions: {args.target_positions}")
    print(f"Rebalance: {args.rebalance}")
    print(f"Final value: {final_value:.2f}")
    print(f"Total return: {total_return:.2%}")
    print(f"Sharpe ratio: {sharpe:.3f}")
    print(f"Max drawdown: {maxdd:.2%}")
    print(f"Total fees: {total_fees:.2f}")
    print(f"Outputs: {summary_out}, {equity_out}, {trades_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
