#!/usr/bin/env python3
"""Generate daily BUY/SELL suggestions from strategy signals.

This script is designed for daily operation:
- Reads local OHLCV CSV files.
- Computes latest strategy signals.
- Applies China A-share constraints:
  - BUY quantity must be integer lots of 100 shares.
  - T+1: position bought today cannot be sold today.
  - Commission per trade: max(notional * 0.3%, 5 CNY)
- Produces actionable suggestions with price and quantity.

Example:
  python generate_daily_trade_suggestions.py \
    --stocklist stocklist_top5.txt \
    --positions-file positions_current.csv \
    --available-cash 200000 \
        --target-positions 5 \
        --write-next-positions
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import backtest_tushare_strategy as bt


RESULT_DIR = Path("backtest_results")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate daily trading suggestions (BUY/SELL with price and quantity)."
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--stocklist", default="stocklist_top5.txt")
    parser.add_argument(
        "--positions-file",
        default=None,
        help="Optional current positions CSV: ticker,quantity,buy_date",
    )
    parser.add_argument(
        "--available-cash",
        type=float,
        default=500000.0,
        help="Available cash before today's trades",
    )
    parser.add_argument("--target-positions", type=int, default=5)
    parser.add_argument(
        "--as-of-date",
        default=None,
        help="Use signal date YYYYMMDD. Default: latest common available date",
    )
    parser.add_argument(
        "--positions-source",
        choices=["file", "backtest"],
        default="file",
        help="How to initialize current positions: file or backtest trade ledgers",
    )
    parser.add_argument(
        "--backtest-tag",
        default="rci_ma_bt",
        help="Backtest trade file tag used by positions-source=backtest (trades_<TICKER>_<TAG>.csv)",
    )

    parser.add_argument(
        "--strategy",
        choices=["sma_trend", "donchian_breakout", "rci_ma"],
        default="rci_ma",
    )
    parser.add_argument("--fast-ma", type=int, default=30)
    parser.add_argument("--slow-ma", type=int, default=60)
    parser.add_argument("--vol-ma", type=int, default=20)
    parser.add_argument("--breakout-window", type=int, default=55)
    parser.add_argument("--exit-window", type=int, default=20)
    parser.add_argument("--rci-period", type=int, default=12)
    parser.add_argument("--rci-entry", type=float, default=20.0)
    parser.add_argument("--rci-exit", type=float, default=-40.0)

    parser.add_argument("--commission-rate", type=float, default=0.003)
    parser.add_argument("--min-commission", type=float, default=5.0)
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path. Default: backtest_results/daily_suggestions_<DATE>.csv",
    )
    parser.add_argument(
        "--include-hold",
        action="store_true",
        help="Include HOLD rows in output",
    )
    parser.add_argument(
        "--write-next-positions",
        action="store_true",
        help="Write updated position state for next run",
    )
    parser.add_argument(
        "--next-positions-output",
        default="positions_next.csv",
        help="Output CSV for updated positions (default: positions_next.csv)",
    )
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


def load_positions(path: Path | None) -> dict[str, dict[str, str | int]]:
    if path is None or not path.exists():
        return {}

    df = pd.read_csv(path)
    required = {"ticker", "quantity"}
    if not required.issubset(df.columns):
        raise ValueError("positions file must contain columns: ticker, quantity")

    out: dict[str, dict[str, str | int]] = {}
    for _, row in df.iterrows():
        ticker = str(row["ticker"]).upper().strip()
        qty = int(row["quantity"])
        if qty <= 0:
            continue
        buy_date = str(row["buy_date"]) if "buy_date" in df.columns and pd.notna(row.get("buy_date")) else ""
        buy_date = buy_date.replace("-", "")
        out[ticker] = {"quantity": qty, "buy_date": buy_date}
    return out


def load_latest_signal_for_ticker(
    ticker: str,
    csv_path: Path,
    args: argparse.Namespace,
    as_of_date: str | None,
) -> dict[str, float | str | bool] | None:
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
    if df.empty:
        return None

    if as_of_date:
        df = df[df["trade_date"].astype(str) <= as_of_date]
        if df.empty:
            return None

    row = df.iloc[-1]
    return {
        "ticker": ticker,
        "trade_date": str(row["trade_date"]),
        "close": float(row["close"]),
        "entry_signal": bool(row["entry_signal"]),
        "exit_signal": bool(row["exit_signal"]),
        "score": score_row(row, args.strategy),
    }


def load_signal_frame_for_ticker(
    ticker: str,
    csv_path: Path,
    args: argparse.Namespace,
    as_of_date: str | None,
) -> pd.DataFrame | None:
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
    if df.empty:
        return None

    if as_of_date:
        df = df[df["trade_date"].astype(str) <= as_of_date]
        if df.empty:
            return None

    df = df.copy()
    df["ticker"] = ticker
    df["score"] = df.apply(lambda row: score_row(row, args.strategy), axis=1)
    keep_cols = ["ticker", "trade_date", "close", "entry_signal", "exit_signal", "score"]
    return df[keep_cols]


def load_positions_from_backtest(
    tickers: list[str],
    result_dir: Path,
    backtest_tag: str,
    as_of_date: str,
) -> dict[str, dict[str, str | int]]:
    positions: dict[str, dict[str, str | int]] = {}
    for ticker in tickers:
        trades_path = result_dir / f"trades_{ticker}_{backtest_tag}.csv"
        if not trades_path.exists():
            continue

        try:
            trades_df = pd.read_csv(trades_path)
        except Exception:
            continue

        if trades_df.empty or "side" not in trades_df.columns or "trade_date" not in trades_df.columns:
            continue

        trades_df = trades_df.copy()
        trades_df["trade_date"] = trades_df["trade_date"].astype(str).str.replace("-", "", regex=False)
        trades_df = trades_df[trades_df["trade_date"] <= as_of_date]
        if trades_df.empty:
            continue

        last_row = trades_df.iloc[-1]
        side = str(last_row["side"]).upper().strip()
        if side != "BUY":
            continue

        qty = int(last_row.get("quantity", 0))
        if qty <= 0:
            continue

        positions[ticker] = {
            "quantity": qty,
            "buy_date": str(last_row["trade_date"]),
        }

    return positions


def build_output_path(args: argparse.Namespace, signal_date: str) -> Path:
    if args.output:
        return Path(args.output)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    return RESULT_DIR / f"daily_suggestions_{signal_date}.csv"


def write_next_positions(path: Path, positions: dict[str, dict[str, str | int]]) -> None:
    rows = []
    for ticker, pos in sorted(positions.items()):
        qty = int(pos.get("quantity", 0))
        if qty <= 0:
            continue
        rows.append(
            {
                "ticker": ticker,
                "quantity": qty,
                "buy_date": str(pos.get("buy_date", "")),
            }
        )

    out_df = pd.DataFrame(rows, columns=["ticker", "quantity", "buy_date"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(path, index=False)


def main() -> int:
    args = parse_args()

    if args.target_positions < 1:
        print("--target-positions must be >= 1")
        return 1

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return 1

    stock_filter = None
    if args.stocklist:
        stock_filter = bt.load_stocklist(Path(args.stocklist))

    targets = bt.find_csv_targets(data_dir, stock_filter)
    if not targets:
        print("No CSV files found")
        return 1

    # Build signal frame per ticker.
    signal_frames: dict[str, pd.DataFrame] = {}
    for ticker, csv_path in targets.items():
        frame = load_signal_frame_for_ticker(ticker, csv_path, args, args.as_of_date)
        if frame is not None:
            signal_frames[ticker] = frame

    if not signal_frames:
        print("No signal rows available for selected date/universe")
        return 1

    if args.as_of_date:
        signal_date = args.as_of_date
    else:
        # Align on latest common available date across selected tickers.
        latest_dates = [str(frame.iloc[-1]["trade_date"]) for frame in signal_frames.values()]
        signal_date = min(latest_dates)

    # Build latest signal snapshot per ticker at signal_date.
    signal_rows: dict[str, dict[str, float | str | bool]] = {}
    for ticker, frame in signal_frames.items():
        row_df = frame[frame["trade_date"].astype(str) <= signal_date]
        if row_df.empty:
            continue
        row = row_df.iloc[-1]
        signal_rows[ticker] = {
            "ticker": ticker,
            "trade_date": str(row["trade_date"]),
            "close": float(row["close"]),
            "entry_signal": bool(row["entry_signal"]),
            "exit_signal": bool(row["exit_signal"]),
            "score": float(row["score"]),
        }

    if not signal_rows:
        print("No signal rows available for selected signal date")
        return 1

    if args.positions_source == "backtest":
        positions = load_positions_from_backtest(
            tickers=sorted(signal_rows.keys()),
            result_dir=RESULT_DIR,
            backtest_tag=str(args.backtest_tag),
            as_of_date=str(signal_date),
        )
    else:
        try:
            positions = load_positions(Path(args.positions_file) if args.positions_file else None)
        except ValueError as exc:
            print(exc)
            return 1

    cash = float(args.available_cash)
    suggestions: list[dict[str, float | int | str]] = []

    # First process SELL decisions from current holdings.
    active_positions = {k: v.copy() for k, v in positions.items()}
    for ticker, pos in list(active_positions.items()):
        row = signal_rows.get(ticker)
        if row is None:
            continue

        qty = int(pos["quantity"])
        buy_date = str(pos.get("buy_date", ""))
        price = float(row["close"])
        exit_signal = bool(row["exit_signal"])

        if exit_signal and buy_date != signal_date:
            notional = qty * price
            fee = bt.compute_commission(notional, args.commission_rate, args.min_commission)
            cash_change = notional - fee
            cash += cash_change
            del active_positions[ticker]
            action = "SELL"
            note = "Exit signal and T+1 satisfied"
        elif exit_signal and buy_date == signal_date:
            notional = 0.0
            fee = 0.0
            cash_change = 0.0
            action = "HOLD"
            note = "Exit signal but blocked by T+1"
        else:
            notional = 0.0
            fee = 0.0
            cash_change = 0.0
            action = "HOLD"
            note = "No exit signal"

        if action != "HOLD" or args.include_hold:
            suggestions.append(
                {
                    "trade_date": signal_date,
                    "ticker": ticker,
                    "action": action,
                    "suggested_price": price,
                    "suggested_quantity": qty if action == "SELL" else 0,
                    "est_notional": notional,
                    "est_fee": fee,
                    "cash_impact": cash_change,
                    "cash_after": cash,
                    "score": float(row["score"]),
                    "note": note,
                }
            )

    # Then process BUY candidates.
    slots = max(args.target_positions - len(active_positions), 0)
    candidates: list[tuple[str, float, float]] = []
    for ticker, row in signal_rows.items():
        if ticker in active_positions:
            continue
        if bool(row["entry_signal"]):
            candidates.append((ticker, float(row["score"]), float(row["close"])))

    candidates.sort(key=lambda x: x[1], reverse=True)

    for ticker, score, price in candidates:
        if slots <= 0:
            break

        budget = cash / slots
        qty = bt.affordable_buy_quantity(budget, price, args.commission_rate, args.min_commission)
        if qty <= 0:
            continue

        notional = qty * price
        fee = bt.compute_commission(notional, args.commission_rate, args.min_commission)
        cost = notional + fee
        if cost > cash:
            continue

        cash -= cost
        active_positions[ticker] = {"quantity": qty, "buy_date": signal_date}
        slots -= 1

        suggestions.append(
            {
                "trade_date": signal_date,
                "ticker": ticker,
                "action": "BUY",
                "suggested_price": price,
                "suggested_quantity": qty,
                "est_notional": notional,
                "est_fee": fee,
                "cash_impact": -cost,
                "cash_after": cash,
                "score": score,
                "note": "Entry signal",
            }
        )

    # Optional HOLD rows for remaining symbols.
    if args.include_hold:
        existing_tickers = {str(r["ticker"]) for r in suggestions}
        for ticker, row in signal_rows.items():
            if ticker in existing_tickers:
                continue
            suggestions.append(
                {
                    "trade_date": signal_date,
                    "ticker": ticker,
                    "action": "HOLD",
                    "suggested_price": float(row["close"]),
                    "suggested_quantity": 0,
                    "est_notional": 0.0,
                    "est_fee": 0.0,
                    "cash_impact": 0.0,
                    "cash_after": cash,
                    "score": float(row["score"]),
                    "note": "No actionable signal",
                }
            )

    out_df = pd.DataFrame(suggestions)
    if out_df.empty:
        buy_count = 0
        sell_count = 0
        out_path = None
    else:
        out_df = out_df.sort_values(by=["action", "score"], ascending=[True, False]).reset_index(drop=True)
        out_path = build_output_path(args, signal_date)
        out_df.to_csv(out_path, index=False)
        buy_count = int((out_df["action"] == "BUY").sum())
        sell_count = int((out_df["action"] == "SELL").sum())

    next_pos_path = None
    if args.write_next_positions:
        next_pos_path = Path(args.next_positions_output)
        write_next_positions(next_pos_path, active_positions)

    print("Daily suggestion generated")
    print(f"Signal date: {signal_date}")
    print(f"Positions source: {args.positions_source}")
    print(f"BUY count: {buy_count}")
    print(f"SELL count: {sell_count}")
    print(f"Ending cash (estimated): {cash:.2f}")
    if out_path is not None:
        print(f"Output: {out_path}")
    else:
        print("Output: no BUY/SELL suggestions generated")
    if next_pos_path is not None:
        print(f"Next positions file: {next_pos_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
