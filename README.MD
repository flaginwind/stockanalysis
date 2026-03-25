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

For Backtrader orchestration and ML experiments:

```bash
pip install backtrader scikit-learn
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

### 9) Run Backtrader orchestration (RCI+MA)

This keeps your current CSV data layout and writes Backtrader outputs under
`backtest_results/` with `_rci_ma_bt` suffix.

```bash
python bt_orchestrator.py --stocklist stocklist.txt
```

Optional ML score gating (per-ticker score files in a folder):

```bash
python bt_orchestrator.py \
  --stocklist stocklist_top5.txt \
  --ml-score-dir backtest_results/ml_scores \
  --ml-entry 0.55 \
  --ml-exit 0.40
```

Expected score file format: `backtest_results/ml_scores/<TICKER>.csv`
with columns: `trade_date,score`.

### 10) Optimize Backtrader RCI+MA parameters

Train/test split optimization (recommended):

```bash
python bt_optimize.py \
  --stocklist stocklist_top5.txt \
  --mode walk_forward_opt \
  --train-ratio 0.7 \
  --topn 20
```

In-sample grid ranking:

```bash
python bt_optimize.py \
  --stocklist stocklist_top5.txt \
  --mode in_sample_grid \
  --topn 20
```

Outputs:
- `backtest_results/optimization_rci_ma_bt.csv`
- `backtest_results/optimization_rci_ma_bt_top20.csv`

### 11) Build a broader tradable stock universe

Use this when expanding from a small stocklist to a wider A-share pool. The
script filters for tradability, then ranks by medium-term momentum, RCI, MA
trend spread, liquidity, and a low-volatility preference.

Example:

```bash
python build_stock_universe.py \
  --topn 150 \
  --min-history-days 250 \
  --min-list-days 250 \
  --min-price 5 \
  --min-avg-turnover-mn 30 \
  --liquidity-topn 1000 \
  --max-industry-count 10
```

Optional as-of-date snapshot:

```bash
python build_stock_universe.py --as-of-date 20260311 --topn 150
```

Outputs:
- `backtest_results/stock_universe_report_top150.csv`
- `stocklist_universe_top150.txt`

Recommended workflow:
1. Update OHLCV data.
2. Rebuild the stock universe weekly or monthly.
3. Use the generated stocklist as input to `bt_orchestrator.py` or `bt_optimize.py`.

### 12) Generate a broad active A-share stocklist

Use this to create the raw stock universe before downloading OHLCV and building
the tradable shortlist.

Example:

```bash
python generate_a_share_stocklist.py \
  --exclude-st \
  --exclude-bse \
  --min-list-days 120
```

Optional market exclusions for a more conservative starting universe:

```bash
python generate_a_share_stocklist.py \
  --exclude-st \
  --exclude-bse \
  --exclude-kcb \
  --exclude-cyb \
  --min-list-days 250
```

Outputs:
- `stocklist_all_a.txt`
- `backtest_results/a_share_stocklist_report.csv`

Typical large-universe workflow:
1. Generate the raw A-share stocklist.
2. Download OHLCV for that stocklist with `download_ohlcv_tushare.py`.
3. Refresh data periodically with `update_ohlcv_delta_tushare.py`.
4. Build a tradable shortlist with `build_stock_universe.py`.
5. Run `bt_optimize.py` and `bt_orchestrator.py` on the shortlisted stocklist.

### 13) Prepare chunked download jobs for a large universe

Downloading history for thousands of A-share stocks in a single process can be
slow and can hit Tushare rate limits. Prepare chunked stocklists and run
several instances in parallel instead.

Example:

```bash
python prepare_tushare_download_batches.py \
  --stocklist stocklist_all_a.txt \
  --start 2024-01-01 \
  --end 2026-03-11 \
  --chunk-size 250 \
  --python-cmd .venv/bin/python
```

Outputs:
- `batch_stocklists/stocklist_all_a_part01.txt`
- `batch_stocklists/stocklist_all_a_part02.txt`
- `batch_stocklists/download_commands.sh`
- `batch_stocklists/logs/*.log`

Recommended usage:
1. Prepare batch files.
2. Open 4 to 8 terminals.
3. Run one command from `batch_stocklists/download_commands.sh` per terminal.
4. After all batches finish, use `build_stock_universe.py` to generate the tradable shortlist.

### 14) Run the initial full-history download sequentially

For the first full A-share history load, sequential batch processing is usually
more stable than high parallelism because Tushare enforces a per-minute request
limit. The downloader now supports randomized sleep between tickers plus retry
backoff when rate-limit errors occur.

Recommended pipeline for `part05` to `part20`:

```bash
source ~/.zshrc >/dev/null 2>&1
.venv/bin/python run_initial_download_pipeline.py \
  --start 2024-01-01 \
  --end 2026-03-11 \
  --start-part 5 \
  --end-part 20 \
  --python-cmd .venv/bin/python \
  --sleep-min 0.18 \
  --sleep-max 0.45 \
  --max-retries 6 \
  --retry-sleep-base 15 \
  --batch-sleep-min 45 \
  --batch-sleep-max 120
```

Dry-run the pipeline first:

```bash
.venv/bin/python run_initial_download_pipeline.py \
  --start 2024-01-01 \
  --end 2026-03-11 \
  --start-part 5 \
  --end-part 20 \
  --python-cmd .venv/bin/python \
  --dry-run
```

Outputs:
- `batch_stocklists/logs/download_part05_pipeline.log`
- `batch_stocklists/logs/download_part06_pipeline.log`
- `batch_stocklists/logs/download_part20_pipeline.log`

If you need to run a single batch manually with throttling:

```bash
source ~/.zshrc >/dev/null 2>&1
.venv/bin/python download_ohlcv_tushare.py \
  --stocklist batch_stocklists/stocklist_all_a_part05.txt \
  --start 2024-01-01 \
  --end 2026-03-11 \
  --sleep-min 0.18 \
  --sleep-max 0.45 \
  --max-retries 6 \
  --retry-sleep-base 15
```

### 15) Run the daily full pipeline (update + backtest + aligned alerts)

Use the shell pipeline when daily data is ready. It runs:
1. Delta update (`update_ohlcv_delta_tushare.py`)
2. Backtrader backtest (`bt_orchestrator.py`)
3. Alert generation (`generate_daily_trade_suggestions.py`)

The default alert mode is aligned with backtest trade ledgers via
`--positions-source backtest`, which avoids drift from stale/manual position
files.

Default run:

```bash
./run_daily_backtest_alert_pipeline.sh
```

Common variants:

```bash
# Data already refreshed
./run_daily_backtest_alert_pipeline.sh --skip-update

# Different stock universe
./run_daily_backtest_alert_pipeline.sh --stocklist stocklist_universe_top150.txt

# Use file-based position state instead of backtest-derived state
./run_daily_backtest_alert_pipeline.sh \
  --positions-source file \
  --positions-file positions_next.csv
```

Notes:
- `generate_daily_trade_suggestions.py` now supports `--positions-source file|backtest`.
- Default signal date behavior is the latest common available date across selected tickers.
- `bt_orchestrator.py` prints backtest end-date range and warns if latest end date is earlier than today.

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
