#!/usr/bin/env python3
"""Plot backtest transactions and strategy results using matplotlib + seaborn.

Outputs are saved under backtest_results/plots by default.

Usage examples:
  python plot_backtest_results.py
  python plot_backtest_results.py --tickers 002792.SZ 603308.SH
  python plot_backtest_results.py --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RESULT_DIR = Path("backtest_results")
PLOT_DIR = RESULT_DIR / "plots"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw transaction and performance charts from backtest outputs."
    )
    parser.add_argument(
        "--result-dir",
        default=str(RESULT_DIR),
        help="Backtest result directory (default: backtest_results)",
    )
    parser.add_argument(
        "--tickers",
        nargs="*",
        default=None,
        help="Tickers to plot, e.g. --tickers 002792.SZ 603308.SH",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show figures interactively in addition to saving PNGs",
    )
    return parser.parse_args()


def load_summary(result_dir: Path) -> pd.DataFrame:
    summary_path = result_dir / "strategy_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")
    return pd.read_csv(summary_path)


def choose_tickers(summary_df: pd.DataFrame, requested: list[str] | None) -> list[str]:
    if requested:
        return [x.upper() for x in requested]

    # Default: top 6 by Sharpe excluding NaN.
    ranked = summary_df.dropna(subset=["sharpe_ratio"]).sort_values("sharpe_ratio", ascending=False)
    return ranked["ticker"].head(6).tolist()


def _format_axis_dates(ax, every: int = 40) -> None:
    labels = ax.get_xticklabels()
    for idx, label in enumerate(labels):
        if idx % every != 0:
            label.set_visible(False)


def plot_summary_charts(summary_df: pd.DataFrame, out_dir: Path, show: bool) -> None:
    top = summary_df.sort_values("sharpe_ratio", ascending=False).head(12)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.barplot(data=top, x="sharpe_ratio", y="ticker", palette="viridis", ax=axes[0])
    axes[0].set_title("Top Sharpe Ratio (Top 12)")
    axes[0].set_xlabel("Sharpe Ratio")
    axes[0].set_ylabel("Ticker")

    ret_df = summary_df.copy()
    ret_df["total_return_pct"] = ret_df["total_return"] * 100
    ret_df = ret_df.sort_values("total_return_pct", ascending=False).head(12)
    sns.barplot(data=ret_df, x="total_return_pct", y="ticker", palette="magma", ax=axes[1])
    axes[1].set_title("Top Total Return % (Top 12)")
    axes[1].set_xlabel("Total Return (%)")
    axes[1].set_ylabel("Ticker")

    plt.tight_layout()
    path = out_dir / "summary_bars.png"
    plt.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=summary_df,
        x="annual_volatility",
        y="total_return",
        hue="sharpe_ratio",
        size="num_trades",
        palette="coolwarm",
        ax=ax2,
    )
    ax2.set_title("Risk/Return Map")
    ax2.set_xlabel("Annual Volatility")
    ax2.set_ylabel("Total Return")
    plt.tight_layout()
    path2 = out_dir / "risk_return_scatter.png"
    plt.savefig(path2, dpi=160)
    if show:
        plt.show()
    plt.close(fig2)


def plot_ticker_details(result_dir: Path, out_dir: Path, ticker: str, show: bool) -> None:
    equity_path = result_dir / f"equity_{ticker}.csv"
    trades_path = result_dir / f"trades_{ticker}.csv"

    if not equity_path.exists() or not trades_path.exists():
        print(f"[SKIP] Missing files for {ticker}")
        return

    eq = pd.read_csv(equity_path)
    tr = pd.read_csv(trades_path)

    eq["trade_date"] = pd.to_datetime(eq["trade_date"].astype(str), format="%Y%m%d", errors="coerce")
    tr["trade_date"] = pd.to_datetime(tr["trade_date"].astype(str), format="%Y%m%d", errors="coerce")

    buys = tr[tr["side"] == "BUY"].copy()
    sells = tr[tr["side"] == "SELL"].copy()

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    sns.lineplot(data=eq, x="trade_date", y="close", color="#1f77b4", linewidth=1.2, ax=axes[0])
    if not buys.empty:
        sns.scatterplot(data=buys, x="trade_date", y="price", marker="^", s=90, color="#2ca02c", ax=axes[0], label="BUY")
    if not sells.empty:
        sns.scatterplot(data=sells, x="trade_date", y="price", marker="v", s=90, color="#d62728", ax=axes[0], label="SELL")
    axes[0].set_title(f"{ticker} Price with Transactions")
    axes[0].set_ylabel("Price")
    axes[0].legend(loc="best")

    sns.lineplot(data=eq, x="trade_date", y="equity", color="#9467bd", linewidth=1.4, ax=axes[1])
    axes[1].set_title(f"{ticker} Equity Curve")
    axes[1].set_ylabel("Portfolio Value")
    axes[1].set_xlabel("Date")

    _format_axis_dates(axes[1], every=max(len(eq) // 12, 1))
    plt.tight_layout()

    out_path = out_dir / f"{ticker}_transactions_equity.png"
    plt.savefig(out_path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)

    if tr.empty:
        return

    tr = tr.sort_values("trade_date").reset_index(drop=True)
    round_trips = []
    buy_row = None
    for _, row in tr.iterrows():
        if row["side"] == "BUY":
            buy_row = row
        elif row["side"] == "SELL" and buy_row is not None:
            pnl = (row["notional"] - row["fee"]) - (buy_row["notional"] + buy_row["fee"])
            round_trips.append({"sell_date": row["trade_date"], "pnl": pnl})
            buy_row = None

    if round_trips:
        rt_df = pd.DataFrame(round_trips)
        fig2, ax2 = plt.subplots(figsize=(12, 4))
        sns.barplot(data=rt_df, x="sell_date", y="pnl", color="#17becf", ax=ax2)
        ax2.axhline(0.0, color="black", linewidth=1)
        ax2.set_title(f"{ticker} Round-Trip PnL by Exit Date")
        ax2.set_xlabel("Sell Date")
        ax2.set_ylabel("PnL (CNY)")
        _format_axis_dates(ax2, every=max(len(rt_df) // 10, 1))
        plt.tight_layout()
        out_path2 = out_dir / f"{ticker}_roundtrip_pnl.png"
        plt.savefig(out_path2, dpi=160)
        if show:
            plt.show()
        plt.close(fig2)


def main() -> int:
    args = parse_args()

    sns.set_theme(style="whitegrid", context="talk")

    result_dir = Path(args.result_dir)
    out_dir = result_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        summary_df = load_summary(result_dir)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    tickers = choose_tickers(summary_df, args.tickers)

    plot_summary_charts(summary_df, out_dir, args.show)
    for ticker in tickers:
        plot_ticker_details(result_dir, out_dir, ticker, args.show)

    print(f"Saved plots to: {out_dir}")
    print("Generated:")
    print("- summary_bars.png")
    print("- risk_return_scatter.png")
    for ticker in tickers:
        print(f"- {ticker}_transactions_equity.png")
        print(f"- {ticker}_roundtrip_pnl.png (if round-trips exist)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
