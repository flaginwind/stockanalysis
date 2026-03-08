# stockanalysis

A lightweight Python toolkit for downloading market data, running single-stock and portfolio backtests, sweeping strategy parameters, and generating daily trading suggestions.

## What is Included

- `download_ohlcv_tushare.py`: Download A-share OHLCV from Tushare into `data/`.
- `update_ohlcv_delta_tushare.py`: Incrementally append new rows to existing Tushare CSVs.
- `download_ohlcv.py`: Download OHLCV from Yahoo Finance.
- `backtest_tushare_strategy.py`: Single-stock backtest with A-share constraints.
- `portfolio_backtest_topn.py`: Top-N portfolio backtest using strategy signals.
- `sweep_portfolio_positions.py`: Compare portfolio results for multiple target position counts.
- `optimize_strategy_params.py`: Grid search optimizer for strategy parameters.
- `generate_daily_trade_suggestions.py`: Generate daily BUY/SELL suggestions and next positions.
- `plot_backtest_results.py`: Plot summary and per-ticker backtest charts.

## Requirements

- Python 3.10+
- Recommended virtual environment (`.venv`)

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn yfinance tushare
```

## Data And Output Folders

- Input data folder: `data/`
- Backtest/analysis output folder: `backtest_results/`
- Typical helpers: `stocklist.txt`, `stocklist_top5.txt`, `positions_current.example.csv`

## Tushare Token

The Tushare scripts read token from environment variable `TUSHARE_TOKEN` (or from `--token`):

```bash
export TUSHARE_TOKEN="your_real_token"
```

## Quick Start

### 1) Download historical data from Tushare

Single ticker:

```bash
python download_ohlcv_tushare.py --ticker 603308.SH --start 2024-01-01 --end 2024-12-31
```

Batch via stock list:

```bash
python download_ohlcv_tushare.py --stocklist stocklist.txt --start 2024-01-01 --end 2024-12-31
```

### 2) Incrementally update existing CSV files

```bash
python update_ohlcv_delta_tushare.py
```

Or limit updates by stock list:

```bash
python update_ohlcv_delta_tushare.py --stocklist stocklist.txt
```

### 3) Run single-stock backtest

```bash
python backtest_tushare_strategy.py --stocklist stocklist.txt --strategy rci_ma
```

### 4) Run Top-N portfolio backtest

```bash
python portfolio_backtest_topn.py --target-positions 5 --strategy rci_ma
```

### 5) Sweep target position counts

```bash
python sweep_portfolio_positions.py --positions 3,4,5 --objective sharpe_ratio
```

### 6) Optimize strategy parameters

```bash
python optimize_strategy_params.py --stocklist stocklist.txt --objective sharpe --topn 20
```

### 7) Generate daily trade suggestions

```bash
python generate_daily_trade_suggestions.py \
  --stocklist stocklist_top5.txt \
  --positions-file positions_current.example.csv \
  --available-cash 200000 \
  --target-positions 5 \
  --write-next-positions
```

### 8) Plot backtest results

```bash
python plot_backtest_results.py
```

## Yahoo Finance Alternative

For non-Tushare data source:

```bash
python download_ohlcv.py --ticker AAPL --start 2024-01-01 --end 2024-12-31
```

## Common Output Files

Examples written under `backtest_results/`:

- `strategy_summary.csv`
- `equity_<TICKER>.csv`
- `trades_<TICKER>.csv`
- `portfolio_top<N>_<STRATEGY>_summary.csv`
- `portfolio_position_sweep_<STRATEGY>.csv`
- `daily_suggestions_<YYYYMMDD>.csv`
- `plots/*.png`

## Notes

- Current `.gitignore` excludes `.venv/`, `data/`, `backtest_results/`, and `*.csv`.
- Keep credentials in environment variables, not in code or committed files.
