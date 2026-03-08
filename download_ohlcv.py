#!/usr/bin/env python3
"""Download OHLCV stock data from Yahoo Finance and save it to CSV.

Usage example:
    python download_ohlcv.py --ticker AAPL --start 2024-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieve OHLCV data from Yahoo Finance and save to CSV."
    )
    parser.add_argument(
        "--ticker",
        required=True,
        help="Stock ticker symbol, for example: AAPL, TSLA, 0700.HK",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Start date in YYYY-MM-DD format",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="End date in YYYY-MM-DD format",
    )
    parser.add_argument(
        "--interval",
        default="1d",
        choices=["1d", "1wk", "1mo"],
        help="Data interval (default: 1d)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: <TICKER>_<START>_<END>.csv)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="Maximum retries when request fails or is rate-limited (default: 5)",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=3.0,
        help="Initial retry delay in seconds; doubles after each retry (default: 3)",
    )
    return parser.parse_args()


def fetch_ohlcv_with_retry(yf, args: argparse.Namespace):
    attempts = max(args.retries, 0) + 1
    delay_seconds = max(args.retry_delay, 0.0)
    last_error = None

    for attempt in range(1, attempts + 1):
        try:
            data = yf.download(
                tickers=args.ticker,
                start=args.start,
                end=args.end,
                interval=args.interval,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if not data.empty:
                return data

            last_error = RuntimeError("Yahoo returned no data (possibly rate-limited)")
        except Exception as exc:  # noqa: BLE001
            last_error = exc

        if attempt < attempts:
            wait_time = delay_seconds * (2 ** (attempt - 1))
            print(
                f"Attempt {attempt}/{attempts} failed for {args.ticker}. "
                f"Retrying in {wait_time:.1f}s..."
            )
            time.sleep(wait_time)

    raise RuntimeError(
        f"Failed after {attempts} attempts for {args.ticker}: {last_error}"
    )


def main() -> int:
    args = parse_args()

    try:
        import yfinance as yf
    except ImportError:
        print("Missing dependency: yfinance")
        print("Install it with: pip install yfinance")
        return 1

    output_path = Path(
        args.output
        if args.output
        else f"{args.ticker.upper()}_{args.start}_{args.end}_{args.interval}.csv"
    )

    try:
        data = fetch_ohlcv_with_retry(yf, args)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to fetch data from Yahoo Finance: {exc}")
        print("Tip: wait a few minutes and rerun, or increase --retries/--retry-delay.")
        return 1

    if data.empty:
        print("No data returned. Check ticker/date range/interval and try again.")
        return 1

    # Keep standard Yahoo OHLCV order and flatten index for CSV output.
    data = data[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    data = data.reset_index()

    data.to_csv(output_path, index=False)
    print(f"Saved {len(data)} rows to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
