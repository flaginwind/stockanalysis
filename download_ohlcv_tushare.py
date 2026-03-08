#!/usr/bin/env python3
"""Download stock OHLCV data from Tushare and save it to CSV.

Usage example:
    export TUSHARE_TOKEN="your_token_here"
    python download_ohlcv_tushare.py --ticker 603308.SH --start 2024-01-01 --end 2024-12-31
    python download_ohlcv_tushare.py --stocklist stocklist.txt --start 2024-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


DATA_DIR = Path("data")


def normalize_date(raw: str) -> str:
    """Accept YYYY-MM-DD or YYYYMMDD and return YYYYMMDD."""
    cleaned = raw.strip().replace("-", "")
    if len(cleaned) != 8 or not cleaned.isdigit():
        raise ValueError(f"Invalid date '{raw}', expected YYYY-MM-DD or YYYYMMDD")
    return cleaned


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieve OHLCV data from Tushare and save to CSV."
    )
    parser.add_argument(
        "--ticker",
        default=None,
        help="Tushare ts_code, for example: 603308.SH, 000001.SZ",
    )
    parser.add_argument(
        "--stocklist",
        default=None,
        help="Path to a text file containing one ticker per line",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Start date in YYYY-MM-DD or YYYYMMDD format",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="End date in YYYY-MM-DD or YYYYMMDD format",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Tushare token (default: read from TUSHARE_TOKEN env var)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path for single ticker mode (default: data/<TICKER>_<START>_<END>_tushare.csv)",
    )
    return parser.parse_args()


def load_tickers(args: argparse.Namespace) -> list[str]:
    tickers: list[str] = []

    if args.ticker:
        tickers.append(args.ticker.upper())

    if args.stocklist:
        stocklist_path = Path(args.stocklist)
        if not stocklist_path.exists():
            raise ValueError(f"Stock list file not found: {stocklist_path}")

        for line in stocklist_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tickers.append(line.upper())

    # Keep order while deduplicating.
    deduped: list[str] = []
    for ticker in tickers:
        if ticker not in deduped:
            deduped.append(ticker)

    if not deduped:
        raise ValueError("Provide --ticker or --stocklist")

    return deduped


def fetch_and_save_one(pro, ticker: str, start_date: str, end_date: str, output_path: Path) -> bool:
    try:
        df = pro.daily(ts_code=ticker, start_date=start_date, end_date=end_date)
    except Exception as exc:  # noqa: BLE001
        print(f"[{ticker}] Failed to fetch data from Tushare: {exc}")
        return False

    if df.empty:
        print(f"[{ticker}] No data returned. Check ticker/date range or your Tushare permissions.")
        return False

    # Tushare returns newest rows first; reverse to chronological order.
    df = df.sort_values(by="trade_date", ascending=True)

    # Keep core OHLCV fields plus amount and pct change when available.
    preferred_cols = [
        "trade_date",
        "ts_code",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "change",
        "pct_chg",
        "vol",
        "amount",
    ]
    existing_cols = [c for c in preferred_cols if c in df.columns]
    if existing_cols:
        df = df[existing_cols]

    df.to_csv(output_path, index=False)
    print(f"[{ticker}] Saved {len(df)} rows to {output_path}")
    return True


def main() -> int:
    args = parse_args()

    try:
        tickers = load_tickers(args)
    except ValueError as exc:
        print(exc)
        return 1

    token = args.token or os.getenv("TUSHARE_TOKEN")
    if not token:
        print("Missing Tushare token.")
        print('Set env var first: export TUSHARE_TOKEN="your_token"')
        print("Or pass it directly with --token")
        return 1

    try:
        import tushare as ts
    except ImportError:
        print("Missing dependency: tushare")
        print("Install it with: pip install tushare")
        return 1

    try:
        start_date = normalize_date(args.start)
        end_date = normalize_date(args.end)
    except ValueError as exc:
        print(exc)
        return 1

    if start_date > end_date:
        print("Invalid date range: --start must be earlier than or equal to --end")
        return 1

    try:
        ts.set_token(token)
        pro = ts.pro_api()
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to initialize Tushare client: {exc}")
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    succeeded = 0
    for ticker in tickers:
        if args.output and len(tickers) == 1:
            output_path = Path(args.output)
        else:
            output_path = DATA_DIR / f"{ticker}_{start_date}_{end_date}_tushare.csv"

        if fetch_and_save_one(pro, ticker, start_date, end_date, output_path):
            succeeded += 1

    print(f"Completed: {succeeded}/{len(tickers)} tickers succeeded")
    return 0 if succeeded == len(tickers) else 1


if __name__ == "__main__":
    sys.exit(main())
