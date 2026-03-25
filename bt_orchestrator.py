#!/usr/bin/env python3
"""Backtrader orchestration layer for strategy backtest and ML-enhanced signal gating.

This runner keeps the current project data/output conventions while introducing:
- Backtrader execution engine
- Reusable RCI+MA strategy implementation
- Optional machine-learning score gating per ticker/day

Outputs under backtest_results/:
- strategy_summary_rci_ma_bt.csv
- equity_<TICKER>_rci_ma_bt.csv
- trades_<TICKER>_rci_ma_bt.csv
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import backtrader as bt
import numpy as np
import pandas as pd

import backtest_tushare_strategy as legacy_bt


RESULT_DIR = Path("backtest_results")


@dataclass
class RunMetrics:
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
    total_fees: float


class TusharePandasData(bt.feeds.PandasData):
    """Backtrader feed mapping for project CSV schema."""

    params = (
        ("datetime", None),
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "vol"),
        ("openinterest", -1),
    )


class RCIIndicator(bt.Indicator):
    lines = ("rci",)
    params = (("period", 9),)

    def __init__(self) -> None:
        self.addminperiod(self.p.period)

    def next(self) -> None:
        n = int(self.p.period)
        values = np.array([self.data[-i] for i in range(n - 1, -1, -1)], dtype=float)

        # Spearman-like rank correlation scaled to [-100, 100].
        price_rank = pd.Series(values).rank(method="first").to_numpy(dtype=float)
        time_rank = np.arange(1, n + 1, dtype=float)
        diff_sq_sum = np.square(price_rank - time_rank).sum()
        denom = n * (n**2 - 1)
        self.lines.rci[0] = 100.0 * (1.0 - (6.0 * diff_sq_sum) / denom)


class RCIMAStrategy(bt.Strategy):
    params = (
        ("fast_ma", 30),
        ("slow_ma", 60),
        ("vol_ma", 20),
        ("rci_period", 12),
        ("rci_entry", 20.0),
        ("rci_exit", -40.0),
        ("commission_rate", 0.003),
        ("min_commission", 5.0),
        ("ml_scores", None),
        ("ml_entry", None),
        ("ml_exit", None),
    )

    def __init__(self) -> None:
        self.ma_fast = bt.indicators.SMA(self.data.close, period=self.p.fast_ma)
        self.ma_slow = bt.indicators.SMA(self.data.close, period=self.p.slow_ma)
        self.vol_sma = bt.indicators.SMA(self.data.volume, period=self.p.vol_ma)
        self.rci = RCIIndicator(self.data.close, period=self.p.rci_period)

        self.trade_rows: list[dict[str, Any]] = []
        self.equity_rows: list[dict[str, Any]] = []
        self.total_fees = 0.0
        self.pending_order: bt.Order | None = None

    def _date_key(self) -> str:
        return bt.num2date(self.data.datetime[0]).strftime("%Y%m%d")

    def _ml_score(self) -> float | None:
        if not isinstance(self.p.ml_scores, dict):
            return None
        return self.p.ml_scores.get(self._date_key())

    def _entry_allowed(self) -> bool:
        score = self._ml_score()
        if score is None or self.p.ml_entry is None:
            return True
        return score >= float(self.p.ml_entry)

    def _force_exit_by_ml(self) -> bool:
        score = self._ml_score()
        if score is None or self.p.ml_exit is None:
            return False
        return score <= float(self.p.ml_exit)

    def notify_order(self, order: bt.Order) -> None:
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status in [order.Completed]:
            dt = bt.num2date(order.executed.dt).strftime("%Y%m%d")
            side = "BUY" if order.isbuy() else "SELL"
            price = float(order.executed.price)
            qty = int(abs(order.executed.size))
            notional = price * qty
            fee = legacy_bt.compute_commission(
                notional=notional,
                commission_rate=float(self.p.commission_rate),
                min_commission=float(self.p.min_commission),
            )
            self.total_fees += fee

            self.trade_rows.append(
                {
                    "trade_date": dt,
                    "side": side,
                    "price": price,
                    "quantity": qty,
                    "notional": notional,
                    "fee": fee,
                    "cash_after": float(self.broker.getcash()),
                }
            )

        self.pending_order = None

    def next(self) -> None:
        if self.pending_order is not None:
            return

        date_str = self._date_key()
        close = float(self.data.close[0])
        current_cash = float(self.broker.getcash())
        current_value = float(self.broker.getvalue())
        position_size = int(self.position.size)

        tech_entry = bool(
            (self.ma_fast[0] > self.ma_slow[0])
            and (self.rci[0] > float(self.p.rci_entry))
            and (self.data.volume[0] > self.vol_sma[0])
        )
        tech_exit = bool((self.ma_fast[0] < self.ma_slow[0]) or (self.rci[0] < float(self.p.rci_exit)))
        ml_exit = self._force_exit_by_ml()

        if position_size > 0 and (tech_exit or ml_exit):
            self.pending_order = self.close()
        elif position_size == 0 and tech_entry and self._entry_allowed():
            qty = legacy_bt.affordable_buy_quantity(
                cash=current_cash,
                price=close,
                commission_rate=float(self.p.commission_rate),
                min_commission=float(self.p.min_commission),
            )
            if qty > 0:
                self.pending_order = self.buy(size=qty)

        self.equity_rows.append(
            {
                "trade_date": date_str,
                "close": close,
                "cash": current_cash,
                "holdings": position_size,
                "equity": current_value,
                "rci": float(self.rci[0]),
                "ma_fast": float(self.ma_fast[0]),
                "ma_slow": float(self.ma_slow[0]),
                "ml_score": self._ml_score(),
                "tech_entry": tech_entry,
                "tech_exit": tech_exit,
                "ml_exit": ml_exit,
            }
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtrader orchestration for rci_ma strategy")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--stocklist", default=None, help="Optional stock list file")
    parser.add_argument("--initial-cash", type=float, default=100000.0)
    parser.add_argument("--commission-rate", type=float, default=0.003)
    parser.add_argument("--min-commission", type=float, default=5.0)

    parser.add_argument("--fast-ma", type=int, default=30)
    parser.add_argument("--slow-ma", type=int, default=60)
    parser.add_argument("--vol-ma", type=int, default=20)
    parser.add_argument("--rci-period", type=int, default=12)
    parser.add_argument("--rci-entry", type=float, default=20.0)
    parser.add_argument("--rci-exit", type=float, default=-40.0)

    parser.add_argument(
        "--ml-score-dir",
        default=None,
        help="Optional folder containing <TICKER>.csv with columns: trade_date,score",
    )
    parser.add_argument(
        "--ml-entry",
        type=float,
        default=None,
        help="Optional ML entry threshold (score >= ml_entry)",
    )
    parser.add_argument(
        "--ml-exit",
        type=float,
        default=None,
        help="Optional ML forced-exit threshold (score <= ml_exit)",
    )
    return parser.parse_args()


def load_csv_as_feed(csv_path: Path) -> TusharePandasData:
    df = pd.read_csv(csv_path)
    required = {"trade_date", "open", "high", "low", "close", "vol"}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"].astype(str).str.replace("-", "", regex=False))
    for c in ["open", "high", "low", "close", "vol"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["trade_date", "open", "high", "low", "close", "vol"])
    out = out.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")
    out = out.set_index("trade_date")
    return TusharePandasData(dataname=out)


def load_ml_scores(score_dir: Path | None, ticker: str) -> dict[str, float] | None:
    if score_dir is None:
        return None
    score_path = score_dir / f"{ticker}.csv"
    if not score_path.exists():
        return None

    df = pd.read_csv(score_path)
    if not {"trade_date", "score"}.issubset(df.columns):
        raise ValueError(f"ML score file missing columns trade_date/score: {score_path}")

    out: dict[str, float] = {}
    for _, row in df.iterrows():
        date_key = str(row["trade_date"]).replace("-", "")
        out[date_key] = float(row["score"])
    return out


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


def run_one(ticker: str, csv_path: Path, args: argparse.Namespace) -> tuple[RunMetrics, pd.DataFrame, pd.DataFrame]:
    cerebro = bt.Cerebro(stdstats=False)
    feed = load_csv_as_feed(csv_path)
    cerebro.adddata(feed, name=ticker)
    cerebro.broker.setcash(float(args.initial_cash))
    cerebro.broker.setcommission(commission=0.0)

    score_dir = Path(args.ml_score_dir) if args.ml_score_dir else None
    ml_scores = load_ml_scores(score_dir, ticker) if score_dir else None

    cerebro.addstrategy(
        RCIMAStrategy,
        fast_ma=int(args.fast_ma),
        slow_ma=int(args.slow_ma),
        vol_ma=int(args.vol_ma),
        rci_period=int(args.rci_period),
        rci_entry=float(args.rci_entry),
        rci_exit=float(args.rci_exit),
        commission_rate=float(args.commission_rate),
        min_commission=float(args.min_commission),
        ml_scores=ml_scores,
        ml_entry=args.ml_entry,
        ml_exit=args.ml_exit,
    )

    runs = cerebro.run()
    strategy = runs[0]

    equity_df = pd.DataFrame(strategy.equity_rows)
    if equity_df.empty:
        raise ValueError("No equity records generated")

    equity_df["daily_return"] = equity_df["equity"].pct_change().replace([np.inf, -np.inf], np.nan)
    trades_df = pd.DataFrame(strategy.trade_rows)

    final_value = float(equity_df.iloc[-1]["equity"])
    total_return = final_value / float(args.initial_cash) - 1.0

    metrics = RunMetrics(
        ticker=ticker,
        start_date=str(equity_df.iloc[0]["trade_date"]),
        end_date=str(equity_df.iloc[-1]["trade_date"]),
        initial_cash=float(args.initial_cash),
        final_value=final_value,
        total_return=total_return,
        cagr=safe_cagr(float(args.initial_cash), final_value, len(equity_df)),
        annual_volatility=float(equity_df["daily_return"].dropna().std(ddof=0) * math.sqrt(252)),
        sharpe_ratio=safe_sharpe(equity_df["daily_return"]),
        max_drawdown=max_drawdown(equity_df["equity"]),
        num_trades=int(len(trades_df)),
        total_fees=float(strategy.total_fees),
    )
    return metrics, equity_df, trades_df


def metrics_to_dict(m: RunMetrics) -> dict[str, str | float | int]:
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
        "total_fees": m.total_fees,
    }


def main() -> int:
    args = parse_args()

    if args.fast_ma >= args.slow_ma:
        print("--fast-ma must be smaller than --slow-ma")
        return 1
    if args.rci_entry <= args.rci_exit:
        print("--rci-entry must be greater than --rci-exit")
        return 1

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return 1

    stock_filter = None
    if args.stocklist:
        try:
            stock_filter = legacy_bt.load_stocklist(Path(args.stocklist))
        except ValueError as exc:
            print(exc)
            return 1

    targets = legacy_bt.find_csv_targets(data_dir, stock_filter)
    if not targets:
        print("No CSV files found for Backtrader run")
        return 1

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, str | float | int]] = []
    failed = 0

    for ticker, csv_path in targets.items():
        try:
            metrics, equity_df, trades_df = run_one(ticker=ticker, csv_path=csv_path, args=args)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {ticker}: {exc}")
            continue

        summary_rows.append(metrics_to_dict(metrics))

        equity_path = RESULT_DIR / f"equity_{ticker}_rci_ma_bt.csv"
        trades_path = RESULT_DIR / f"trades_{ticker}_rci_ma_bt.csv"
        equity_df.to_csv(equity_path, index=False)
        trades_df.to_csv(trades_path, index=False)

        print(
            f"[OK] {ticker} | Sharpe={metrics.sharpe_ratio:.3f} "
            f"TotalRet={metrics.total_return:.2%} MaxDD={metrics.max_drawdown:.2%} "
            f"Trades={metrics.num_trades}"
        )

    if not summary_rows:
        print("No successful Backtrader runs")
        return 1

    summary_df = pd.DataFrame(summary_rows).sort_values("sharpe_ratio", ascending=False)
    summary_path = RESULT_DIR / "strategy_summary_rci_ma_bt.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nBacktrader orchestration finished")
    print(f"Summary file: {summary_path}")
    print(f"Succeeded: {len(summary_rows)} | Failed: {failed}")
    latest_end_date = str(summary_df["end_date"].max())
    earliest_end_date = str(summary_df["end_date"].min())
    today_key = date.today().strftime("%Y%m%d")
    print(f"Backtest end date range: {earliest_end_date} -> {latest_end_date}")
    if latest_end_date < today_key:
        print(f"[WARN] Latest backtest end date {latest_end_date} is earlier than today {today_key}")
    print(
        "Average Sharpe: "
        f"{summary_df['sharpe_ratio'].replace([np.inf, -np.inf], np.nan).dropna().mean():.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
