#!/usr/bin/env python3
"""Incrementally update existing Tushare OHLCV CSV files in-place.

This script reads each existing CSV in the data directory, finds the latest
trade_date, downloads only missing rows up to today, and appends them.

Usage examples:
    export TUSHARE_TOKEN="your_token_here"
    python update_ohlcv_delta_tushare.py
    python update_ohlcv_delta_tushare.py --stocklist stocklist.txt
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
TICKER_PATTERN = re.compile(r"^\d{6}\.(SH|SZ)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Tushare delta changes and append to existing CSV files."
    )
    parser.add_argument(
        "--data-dir",
        default=str(DATA_DIR),
        help="Directory containing existing CSV files (default: data)",
    )
    parser.add_argument(
        "--stocklist",
        default=None,
        help="Optional stock list file (one ticker per line) to limit updates",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Tushare token (default: read from TUSHARE_TOKEN env var)",
    )
    parser.add_argument(
        "--today",
        default=None,
        help="Optional end date override in YYYYMMDD format (default: today)",
    )
    return parser.parse_args()


def normalize_date_yyyymmdd(raw: str) -> str:
    cleaned = raw.strip().replace("-", "")
    if len(cleaned) != 8 or not cleaned.isdigit():
        raise ValueError(f"Invalid date '{raw}', expected YYYY-MM-DD or YYYYMMDD")
    return cleaned


def infer_ticker_from_file(path: Path) -> str | None:
    # Preferred source: ts_code column inside CSV.
    try:
        head_df = pd.read_csv(path, nrows=1)
        if "ts_code" in head_df.columns and not head_df.empty:
            candidate = str(head_df.iloc[0]["ts_code"]).upper().strip()
            if TICKER_PATTERN.match(candidate):
                return candidate
    except Exception:
        pass

    # Fallback: parse from filename prefix.
    prefix = path.stem.split("_")[0].upper().strip()
    if TICKER_PATTERN.match(prefix):
        return prefix
    return None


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


def get_latest_trade_date(df: pd.DataFrame) -> str:
    if "trade_date" not in df.columns:
        raise ValueError("Missing required column: trade_date")

    dates = df["trade_date"].astype(str).str.replace("-", "", regex=False)
    if dates.empty:
        raise ValueError("CSV file has no trade_date rows")

    # Keep only 8-digit values, then pick max.
    dates = dates[dates.str.match(r"^\d{8}$")]
    if dates.empty:
        raise ValueError("No valid YYYYMMDD trade_date values found")
    return dates.max()


def next_day_yyyymmdd(day: str) -> str:
    d = dt.datetime.strptime(day, "%Y%m%d").date() + dt.timedelta(days=1)
    return d.strftime("%Y%m%d")


def find_target_files(data_dir: Path, stocklist: list[str] | None) -> dict[str, Path]:
    ticker_to_file: dict[str, Path] = {}

    for csv_path in sorted(data_dir.glob("*.csv")):
        ticker = infer_ticker_from_file(csv_path)
        if not ticker:
            print(f"[SKIP] Cannot infer ticker from file: {csv_path}")
            continue
        if ticker not in ticker_to_file:
            ticker_to_file[ticker] = csv_path

    if stocklist is None:
        return ticker_to_file

    filtered: dict[str, Path] = {}
    for ticker in stocklist:
        if ticker in ticker_to_file:
            filtered[ticker] = ticker_to_file[ticker]
        else:
            print(f"[SKIP] No existing CSV found for ticker: {ticker}")
    return filtered


def fetch_delta_rows(pro, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    df = pro.daily(ts_code=ticker, start_date=start_date, end_date=end_date)
    if df.empty:
        return df

    df["trade_date"] = df["trade_date"].astype(str)
    df = df.sort_values(by="trade_date", ascending=True)
    return df


def update_one_file(pro, ticker: str, csv_path: Path, end_date: str) -> tuple[bool, int]:
    try:
        existing_df = pd.read_csv(csv_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[{ticker}] Failed reading CSV {csv_path}: {exc}")
        return False, 0

    try:
        last_date = get_latest_trade_date(existing_df)
    except ValueError as exc:
        print(f"[{ticker}] {exc} ({csv_path})")
        return False, 0

    start_date = next_day_yyyymmdd(last_date)
    if start_date > end_date:
        print(f"[{ticker}] Up-to-date (last trade_date: {last_date})")
        return True, 0

    try:
        delta_df = fetch_delta_rows(pro, ticker, start_date, end_date)
    except Exception as exc:  # noqa: BLE001
        print(f"[{ticker}] Failed fetching delta from {start_date} to {end_date}: {exc}")
        return False, 0

    if delta_df.empty:
        print(f"[{ticker}] No new rows from {start_date} to {end_date}")
        return True, 0

    # Keep existing schema if possible, else fallback to common columns.
    if set(existing_df.columns).issubset(set(delta_df.columns)):
        delta_aligned = delta_df[existing_df.columns]
    else:
        common_cols = [c for c in existing_df.columns if c in delta_df.columns]
        if not common_cols:
            print(f"[{ticker}] No overlapping columns between existing and delta data")
            return False, 0
        existing_df = existing_df[common_cols]
        delta_aligned = delta_df[common_cols]

    combined = pd.concat([existing_df, delta_aligned], ignore_index=True)

    if "trade_date" in combined.columns:
        combined["trade_date"] = combined["trade_date"].astype(str).str.replace("-", "", regex=False)
        combined = combined.drop_duplicates(subset=["trade_date"], keep="last")
        combined = combined.sort_values(by="trade_date", ascending=True)

    before_rows = len(existing_df)
    after_rows = len(combined)
    added_rows = max(after_rows - before_rows, 0)

    combined.to_csv(csv_path, index=False)
    print(f"[{ticker}] Appended {added_rows} rows to {csv_path}")
    return True, added_rows


def main() -> int:
    args = parse_args()

    token = args.token or os.getenv("TUSHARE_TOKEN")
    if not token:
        print("Missing Tushare token.")
        print('Set env var first: export TUSHARE_TOKEN="your_token"')
        print("Or pass it directly with --token")
        return 1

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return 1

    try:
        end_date = normalize_date_yyyymmdd(args.today) if args.today else dt.date.today().strftime("%Y%m%d")
    except ValueError as exc:
        print(exc)
        return 1

    stocklist = None
    if args.stocklist:
        try:
            stocklist = load_stocklist(Path(args.stocklist))
        except ValueError as exc:
            print(exc)
            return 1

    targets = find_target_files(data_dir, stocklist)
    if not targets:
        print("No target CSV files found to update.")
        return 1

    try:
        import tushare as ts

        ts.set_token(token)
        pro = ts.pro_api()
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to initialize Tushare client: {exc}")
        return 1

    total = len(targets)
    succeeded = 0
    total_added = 0

    for ticker, csv_path in targets.items():
        ok, added = update_one_file(pro, ticker, csv_path, end_date)
        if ok:
            succeeded += 1
            total_added += added

    print(f"Completed: {succeeded}/{total} files updated successfully; total new rows: {total_added}")
    return 0 if succeeded == total else 1


if __name__ == "__main__":
    sys.exit(main())
