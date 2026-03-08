#!/usr/bin/env python3
"""Backtest a daily OHLCV trading strategy on local Tushare CSV files.

Trading rules implemented:
- Buy quantity must be an integer multiple of 100 shares.
- Sell quantity can be any positive amount up to current holdings.
- Transaction fee per trade:
  commission = max(0.3% * notional, 5 CNY)

Strategies:
- `sma_trend` (default):
- Enter long when: close > SMA(20) and SMA(20) > SMA(60) and vol > VOL_SMA(20)
- Exit long when: close < SMA(20) or SMA(20) < SMA(60)

- `donchian_breakout`:
- Enter long when: close breaks above prior N-day high and vol > VOL_SMA(20)
- Exit long when: close breaks below prior M-day low

- `rci_ma`:
- Enter long when: SMA(fast) > SMA(slow), RCI(period) > entry threshold, and vol > VOL_SMA
- Exit long when: SMA(fast) < SMA(slow) or RCI(period) < exit threshold

Usage examples:
  python backtest_tushare_strategy.py
  python backtest_tushare_strategy.py --stocklist stocklist.txt
  python backtest_tushare_strategy.py --initial-cash 200000 --plot
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data")
RESULT_DIR = Path("backtest_results")
TICKER_PATTERN = re.compile(r"^\d{6}\.(SH|SZ)$")


@dataclass
class Trade:
    ticker: str
    side: str
    trade_date: str
    price: float
    quantity: int
    notional: float
    fee: float
    cash_after: float


@dataclass
class BacktestMetrics:
    ticker: str
    start_date: str
    end_date: str
    initial_cash: float
    final_value: float
    total_return: float
    cagr: float
    annual_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    num_trades: int
    completed_round_trips: int
    win_rate: float
    avg_trade_pnl: float
    total_fees: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest strategy on OHLCV CSV files with China A-share trade constraints."
    )
    parser.add_argument(
        "--data-dir",
        default=str(DATA_DIR),
        help="Directory containing OHLCV CSV files (default: data)",
    )
    parser.add_argument(
        "--stocklist",
        default=None,
        help="Optional stock list file (one ticker per line) to filter symbols",
    )
    parser.add_argument(
        "--initial-cash",
        type=float,
        default=100000.0,
        help="Initial capital per ticker in CNY (default: 100000)",
    )
    parser.add_argument(
        "--commission-rate",
        type=float,
        default=0.003,
        help="Commission rate per transaction (default: 0.003 = 0.3%%)",
    )
    parser.add_argument(
        "--min-commission",
        type=float,
        default=5.0,
        help="Minimum commission per transaction in CNY (default: 5)",
    )
    parser.add_argument(
        "--strategy",
        choices=["sma_trend", "donchian_breakout", "rci_ma"],
        default="sma_trend",
        help="Strategy name (default: sma_trend)",
    )
    parser.add_argument(
        "--fast-ma",
        type=int,
        default=20,
        help="Fast moving average window (default: 20)",
    )
    parser.add_argument(
        "--slow-ma",
        type=int,
        default=60,
        help="Slow moving average window (default: 60)",
    )
    parser.add_argument(
        "--vol-ma",
        type=int,
        default=20,
        help="Volume moving average window (default: 20)",
    )
    parser.add_argument(
        "--breakout-window",
        type=int,
        default=55,
        help="Donchian entry window (default: 55)",
    )
    parser.add_argument(
        "--exit-window",
        type=int,
        default=20,
        help="Donchian exit window (default: 20)",
    )
    parser.add_argument(
        "--rci-period",
        type=int,
        default=9,
        help="RCI rolling period (default: 9)",
    )
    parser.add_argument(
        "--rci-entry",
        type=float,
        default=20.0,
        help="RCI entry threshold (default: 20)",
    )
    parser.add_argument(
        "--rci-exit",
        type=float,
        default=-40.0,
        help="RCI exit threshold (default: -40)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate equity curve PNG per ticker (requires matplotlib)",
    )
    return parser.parse_args()


def load_stocklist(path: Path) -> list[str]:
    if not path.exists():
        raise ValueError(f"Stock list file not found: {path}")

    tickers: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ticker = line.upper()
        if not TICKER_PATTERN.match(ticker):
            raise ValueError(f"Invalid ticker in stock list: {ticker}")
        if ticker not in tickers:
            tickers.append(ticker)
    return tickers


def infer_ticker_from_csv(path: Path) -> str | None:
    try:
        head = pd.read_csv(path, nrows=1)
    except Exception:
        return None

    if "ts_code" in head.columns and not head.empty:
        ticker = str(head.iloc[0]["ts_code"]).upper().strip()
        if TICKER_PATTERN.match(ticker):
            return ticker

    prefix = path.stem.split("_")[0].upper().strip()
    if TICKER_PATTERN.match(prefix):
        return prefix
    return None


def find_csv_targets(data_dir: Path, stock_filter: list[str] | None) -> dict[str, Path]:
    targets: dict[str, Path] = {}

    for csv_path in sorted(data_dir.glob("*.csv")):
        ticker = infer_ticker_from_csv(csv_path)
        if not ticker:
            print(f"[SKIP] Cannot infer ticker from {csv_path.name}")
            continue
        if ticker not in targets:
            targets[ticker] = csv_path

    if stock_filter is None:
        return targets

    filtered: dict[str, Path] = {}
    for ticker in stock_filter:
        if ticker in targets:
            filtered[ticker] = targets[ticker]
        else:
            print(f"[SKIP] No CSV file found for {ticker}")
    return filtered


def compute_commission(notional: float, commission_rate: float, min_commission: float) -> float:
    return max(notional * commission_rate, min_commission)


def affordable_buy_quantity(
    cash: float,
    price: float,
    commission_rate: float,
    min_commission: float,
) -> int:
    if price <= 0:
        return 0

    # Start from the largest 100-share lot we could afford without fees,
    # then step down until notional + fee <= cash.
    qty = int(cash // (price * 100)) * 100
    while qty > 0:
        notional = qty * price
        fee = compute_commission(notional, commission_rate, min_commission)
        if notional + fee <= cash:
            return qty
        qty -= 100
    return 0


def _rci_window(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return float("nan")

    # Rank by price and compare with time-order ranks (Spearman-style).
    price_rank = pd.Series(values).rank(method="first").to_numpy()
    time_rank = np.arange(1, n + 1, dtype=float)
    diff_sq_sum = np.square(price_rank - time_rank).sum()
    return 100.0 * (1.0 - (6.0 * diff_sq_sum) / (n * (n**2 - 1)))


def prepare_dataframe(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    required_cols = {"trade_date", "close", "vol"}
    if args.strategy == "donchian_breakout":
        required_cols = required_cols | {"high", "low"}

    if not required_cols.issubset(df.columns):
        missing = sorted(required_cols - set(df.columns))
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    out = df.copy()
    out["trade_date"] = out["trade_date"].astype(str).str.replace("-", "", regex=False)
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out["vol"] = pd.to_numeric(out["vol"], errors="coerce")
    if "high" in out.columns:
        out["high"] = pd.to_numeric(out["high"], errors="coerce")
    if "low" in out.columns:
        out["low"] = pd.to_numeric(out["low"], errors="coerce")
    out = out.dropna(subset=["trade_date", "close", "vol"])
    out = out.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")

    out["vol_ma"] = out["vol"].rolling(window=args.vol_ma, min_periods=args.vol_ma).mean()

    if args.strategy == "sma_trend":
        out["ma_fast"] = out["close"].rolling(window=args.fast_ma, min_periods=args.fast_ma).mean()
        out["ma_slow"] = out["close"].rolling(window=args.slow_ma, min_periods=args.slow_ma).mean()
        out["entry_signal"] = (
            (out["close"] > out["ma_fast"])
            & (out["ma_fast"] > out["ma_slow"])
            & (out["vol"] > out["vol_ma"])
        )
        out["exit_signal"] = (out["close"] < out["ma_fast"]) | (out["ma_fast"] < out["ma_slow"])
    elif args.strategy == "donchian_breakout":
        out["donchian_high"] = (
            out["high"].rolling(window=args.breakout_window, min_periods=args.breakout_window).max().shift(1)
        )
        out["donchian_low"] = (
            out["low"].rolling(window=args.exit_window, min_periods=args.exit_window).min().shift(1)
        )
        out["entry_signal"] = (out["close"] > out["donchian_high"]) & (out["vol"] > out["vol_ma"])
        out["exit_signal"] = out["close"] < out["donchian_low"]
    else:
        out["ma_fast"] = out["close"].rolling(window=args.fast_ma, min_periods=args.fast_ma).mean()
        out["ma_slow"] = out["close"].rolling(window=args.slow_ma, min_periods=args.slow_ma).mean()
        out["rci"] = out["close"].rolling(
            window=args.rci_period,
            min_periods=args.rci_period,
        ).apply(_rci_window, raw=True)
        out["entry_signal"] = (
            (out["ma_fast"] > out["ma_slow"])
            & (out["rci"] > args.rci_entry)
            & (out["vol"] > out["vol_ma"])
        )
        out["exit_signal"] = (out["ma_fast"] < out["ma_slow"]) | (out["rci"] < args.rci_exit)

    out["entry_signal"] = out["entry_signal"].fillna(False)
    out["exit_signal"] = out["exit_signal"].fillna(False)
    return out.reset_index(drop=True)


def safe_sharpe(daily_returns: pd.Series) -> float:
    ret = daily_returns.dropna()
    if ret.empty:
        return float("nan")
    std = ret.std(ddof=0)
    if std == 0:
        return float("nan")
    return (ret.mean() / std) * math.sqrt(252)


def safe_cagr(start_value: float, end_value: float, n_days: int) -> float:
    if start_value <= 0 or end_value <= 0 or n_days <= 0:
        return float("nan")
    years = n_days / 252.0
    if years <= 0:
        return float("nan")
    return (end_value / start_value) ** (1 / years) - 1


def max_drawdown(equity_curve: pd.Series) -> float:
    if equity_curve.empty:
        return float("nan")
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1.0
    return float(drawdown.min())


def backtest_one(
    ticker: str,
    csv_path: Path,
    args: argparse.Namespace,
) -> tuple[BacktestMetrics, pd.DataFrame, list[Trade]]:
    raw_df = pd.read_csv(csv_path)
    df = prepare_dataframe(raw_df, args)
    min_rows = max(args.vol_ma, args.fast_ma, args.slow_ma)
    if args.strategy == "donchian_breakout":
        min_rows = max(args.vol_ma, args.breakout_window, args.exit_window) + 1
    if args.strategy == "rci_ma":
        min_rows = max(args.vol_ma, args.fast_ma, args.slow_ma, args.rci_period)
    if len(df) < min_rows:
        raise ValueError("Not enough rows to compute strategy indicators")

    cash = float(args.initial_cash)
    holdings = 0
    holding_buy_date = ""
    total_fees = 0.0

    equity_rows: list[dict[str, float | str | int]] = []
    trades: list[Trade] = []

    open_lot_cost = 0.0
    round_trip_pnls: list[float] = []

    for _, row in df.iterrows():
        trade_date = str(row["trade_date"])
        price = float(row["close"])
        entry_signal = bool(row["entry_signal"])
        exit_signal = bool(row["exit_signal"])

        # Exit first to avoid same-day flip-flop from signal noise.
        if holdings > 0 and exit_signal and holding_buy_date != trade_date:
            qty = holdings  # Sell is free-quantity, as long as holdings > 0.
            notional = qty * price
            fee = compute_commission(notional, args.commission_rate, args.min_commission)
            cash += notional - fee
            total_fees += fee
            holdings = 0
            holding_buy_date = ""

            trades.append(
                Trade(
                    ticker=ticker,
                    side="SELL",
                    trade_date=trade_date,
                    price=price,
                    quantity=qty,
                    notional=notional,
                    fee=fee,
                    cash_after=cash,
                )
            )

            round_trip_pnl = (notional - fee) - open_lot_cost
            round_trip_pnls.append(round_trip_pnl)
            open_lot_cost = 0.0

        if holdings == 0 and entry_signal:
            qty = affordable_buy_quantity(cash, price, args.commission_rate, args.min_commission)
            if qty > 0:
                notional = qty * price
                fee = compute_commission(notional, args.commission_rate, args.min_commission)
                cash -= notional + fee
                total_fees += fee
                holdings = qty
                holding_buy_date = trade_date
                open_lot_cost = notional + fee

                trades.append(
                    Trade(
                        ticker=ticker,
                        side="BUY",
                        trade_date=trade_date,
                        price=price,
                        quantity=qty,
                        notional=notional,
                        fee=fee,
                        cash_after=cash,
                    )
                )

        equity = cash + holdings * price
        equity_rows.append(
            {
                "trade_date": trade_date,
                "close": price,
                "cash": cash,
                "holdings": holdings,
                "equity": equity,
            }
        )

    equity_df = pd.DataFrame(equity_rows)
    equity_df["daily_return"] = equity_df["equity"].pct_change().replace([np.inf, -np.inf], np.nan)

    final_value = float(equity_df.iloc[-1]["equity"])
    total_return = final_value / args.initial_cash - 1.0
    n_days = len(equity_df)

    metrics = BacktestMetrics(
        ticker=ticker,
        start_date=str(equity_df.iloc[0]["trade_date"]),
        end_date=str(equity_df.iloc[-1]["trade_date"]),
        initial_cash=float(args.initial_cash),
        final_value=final_value,
        total_return=total_return,
        cagr=safe_cagr(args.initial_cash, final_value, n_days),
        annual_volatility=float(equity_df["daily_return"].dropna().std(ddof=0) * math.sqrt(252)),
        sharpe_ratio=safe_sharpe(equity_df["daily_return"]),
        max_drawdown=max_drawdown(equity_df["equity"]),
        num_trades=len(trades),
        completed_round_trips=len(round_trip_pnls),
        win_rate=(
            float(sum(1 for x in round_trip_pnls if x > 0) / len(round_trip_pnls))
            if round_trip_pnls
            else float("nan")
        ),
        avg_trade_pnl=(float(np.mean(round_trip_pnls)) if round_trip_pnls else float("nan")),
        total_fees=total_fees,
    )

    return metrics, equity_df, trades


def maybe_plot_equity(equity_df: pd.DataFrame, ticker: str, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Plot skipped for {ticker}: matplotlib unavailable ({exc})")
        return

    plt.figure(figsize=(10, 4))
    plt.plot(equity_df["trade_date"], equity_df["equity"], label="Equity")
    plt.title(f"Equity Curve - {ticker}")
    plt.xlabel("Trade Date")
    plt.ylabel("Portfolio Value (CNY)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def metrics_to_dict(m: BacktestMetrics) -> dict[str, float | int | str]:
    return {
        "ticker": m.ticker,
        "start_date": m.start_date,
        "end_date": m.end_date,
        "initial_cash": m.initial_cash,
        "final_value": m.final_value,
        "total_return": m.total_return,
        "cagr": m.cagr,
        "annual_volatility": m.annual_volatility,
        "sharpe_ratio": m.sharpe_ratio,
        "max_drawdown": m.max_drawdown,
        "num_trades": m.num_trades,
        "completed_round_trips": m.completed_round_trips,
        "win_rate": m.win_rate,
        "avg_trade_pnl": m.avg_trade_pnl,
        "total_fees": m.total_fees,
    }


def main() -> int:
    args = parse_args()

    if args.initial_cash <= 0:
        print("--initial-cash must be > 0")
        return 1
    if args.commission_rate < 0:
        print("--commission-rate must be >= 0")
        return 1
    if args.min_commission < 0:
        print("--min-commission must be >= 0")
        return 1
    if args.fast_ma <= 0 or args.slow_ma <= 0 or args.vol_ma <= 0:
        print("MA windows must be positive integers")
        return 1
    if args.strategy == "sma_trend" and args.fast_ma >= args.slow_ma:
        print("For this strategy, --fast-ma should be smaller than --slow-ma")
        return 1
    if args.breakout_window <= 1 or args.exit_window <= 1:
        print("--breakout-window and --exit-window must be > 1")
        return 1
    if args.rci_period <= 1:
        print("--rci-period must be > 1")
        return 1
    if args.strategy == "rci_ma" and args.rci_entry <= args.rci_exit:
        print("For rci_ma strategy, --rci-entry should be greater than --rci-exit")
        return 1

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return 1

    stock_filter = None
    if args.stocklist:
        try:
            stock_filter = load_stocklist(Path(args.stocklist))
        except ValueError as exc:
            print(exc)
            return 1

    targets = find_csv_targets(data_dir, stock_filter)
    if not targets:
        print("No CSV files found for backtest.")
        return 1

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, float | int | str]] = []
    failed = 0

    strategy_suffix = "" if args.strategy == "sma_trend" else f"_{args.strategy}"

    for ticker, csv_path in targets.items():
        try:
            metrics, equity_df, trades = backtest_one(ticker, csv_path, args)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {ticker}: {exc}")
            continue

        summary_rows.append(metrics_to_dict(metrics))

        equity_out = RESULT_DIR / f"equity_{ticker}{strategy_suffix}.csv"
        trades_out = RESULT_DIR / f"trades_{ticker}{strategy_suffix}.csv"
        equity_df.to_csv(equity_out, index=False)
        pd.DataFrame([t.__dict__ for t in trades]).to_csv(trades_out, index=False)

        if args.plot:
            plot_out = RESULT_DIR / f"equity_{ticker}{strategy_suffix}.png"
            maybe_plot_equity(equity_df, ticker, plot_out)

        print(
            f"[OK] {ticker} | Sharpe={metrics.sharpe_ratio:.3f} "
            f"TotalRet={metrics.total_return:.2%} MaxDD={metrics.max_drawdown:.2%} "
            f"Trades={metrics.num_trades}"
        )

    if not summary_rows:
        print("No successful backtests.")
        return 1

    summary_df = pd.DataFrame(summary_rows).sort_values("sharpe_ratio", ascending=False)
    summary_df["strategy"] = args.strategy
    summary_path = RESULT_DIR / f"strategy_summary{strategy_suffix}.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nBacktest finished")
    print(f"Summary file: {summary_path}")
    print(f"Succeeded: {len(summary_rows)} | Failed: {failed}")
    print(
        "Average Sharpe: "
        f"{summary_df['sharpe_ratio'].replace([np.inf, -np.inf], np.nan).dropna().mean():.3f}"
    )

    # Portfolio-level equal-weight average across symbols for quick reference.
    portfolio_total_return = summary_df["total_return"].mean()
    portfolio_cagr = summary_df["cagr"].replace([np.inf, -np.inf], np.nan).dropna().mean()
    portfolio_maxdd = summary_df["max_drawdown"].mean()
    print(
        "Equal-weight avg metrics | "
        f"TotalRet={portfolio_total_return:.2%} CAGR={portfolio_cagr:.2%} MaxDD={portfolio_maxdd:.2%}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
