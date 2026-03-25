#!/usr/bin/env bash
set -euo pipefail

# Full daily pipeline:
# 1) Optional delta data update
# 2) Backtrader orchestration backtest
# 3) Daily alert generation aligned to backtest state

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_CMD="$ROOT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON_CMD" ]]; then
  echo "[ERROR] Python executable not found in venv: $PYTHON_CMD"
  echo "Create/activate .venv and install dependencies first."
  exit 1
fi

STOCKLIST="stocklist_universe_top100_maxdd.txt"
DO_UPDATE="1"
UPDATE_STOCKLIST=""
POSITIONS_SOURCE="backtest"
BACKTEST_TAG="rci_ma_bt"
POSITIONS_FILE=""
TARGET_POSITIONS="5"
AVAILABLE_CASH="500000"
AS_OF_DATE=""
NEXT_POSITIONS_OUTPUT="positions_next.csv"

print_help() {
  cat <<'EOF'
Usage:
  ./run_daily_backtest_alert_pipeline.sh [options]

Options:
  --stocklist PATH              Stock list for backtest + alerts
                                (default: stocklist_universe_top100_maxdd.txt)
  --skip-update                 Skip running delta update step
  --update-stocklist PATH       Optional stocklist used only by delta update
                                (default: update all existing CSV files)
  --positions-source MODE       file|backtest (default: backtest)
  --positions-file PATH         Positions CSV when positions-source=file
  --backtest-tag TAG            Trade file tag for positions-source=backtest
                                (default: rci_ma_bt)
  --target-positions N          Target holdings for alert sizing (default: 5)
  --available-cash AMOUNT       Cash for alert sizing (default: 500000)
  --as-of-date YYYYMMDD         Optional date override for suggestions
  --next-positions-output PATH  Output positions state file (default: positions_next.csv)
  -h, --help                    Show this help message

Examples:
  ./run_daily_backtest_alert_pipeline.sh

  ./run_daily_backtest_alert_pipeline.sh \
    --stocklist stocklist_universe_top150.txt \
    --available-cash 800000 \
    --target-positions 8

  ./run_daily_backtest_alert_pipeline.sh \
    --skip-update \
    --positions-source file \
    --positions-file positions_next.csv
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stocklist)
      STOCKLIST="$2"
      shift 2
      ;;
    --skip-update)
      DO_UPDATE="0"
      shift
      ;;
    --update-stocklist)
      UPDATE_STOCKLIST="$2"
      shift 2
      ;;
    --positions-source)
      POSITIONS_SOURCE="$2"
      shift 2
      ;;
    --positions-file)
      POSITIONS_FILE="$2"
      shift 2
      ;;
    --backtest-tag)
      BACKTEST_TAG="$2"
      shift 2
      ;;
    --target-positions)
      TARGET_POSITIONS="$2"
      shift 2
      ;;
    --available-cash)
      AVAILABLE_CASH="$2"
      shift 2
      ;;
    --as-of-date)
      AS_OF_DATE="$2"
      shift 2
      ;;
    --next-positions-output)
      NEXT_POSITIONS_OUTPUT="$2"
      shift 2
      ;;
    -h|--help)
      print_help
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      print_help
      exit 1
      ;;
  esac
done

cd "$ROOT_DIR"

if [[ ! -f "$STOCKLIST" ]]; then
  echo "[ERROR] Stocklist not found: $STOCKLIST"
  exit 1
fi

if [[ "$POSITIONS_SOURCE" != "file" && "$POSITIONS_SOURCE" != "backtest" ]]; then
  echo "[ERROR] --positions-source must be 'file' or 'backtest'"
  exit 1
fi

if [[ "$POSITIONS_SOURCE" == "file" && -n "$POSITIONS_FILE" && ! -f "$POSITIONS_FILE" ]]; then
  echo "[ERROR] Positions file not found: $POSITIONS_FILE"
  exit 1
fi

echo "== Daily Backtest + Alert Pipeline =="
echo "Root: $ROOT_DIR"
echo "Python: $PYTHON_CMD"
echo "Stocklist: $STOCKLIST"
echo "Positions source: $POSITIONS_SOURCE"
echo ""

if [[ "$DO_UPDATE" == "1" ]]; then
  echo "[1/3] Updating delta data..."
  if [[ -n "$UPDATE_STOCKLIST" ]]; then
    "$PYTHON_CMD" update_ohlcv_delta_tushare.py --stocklist "$UPDATE_STOCKLIST"
  else
    "$PYTHON_CMD" update_ohlcv_delta_tushare.py
  fi
else
  echo "[1/3] Skipping delta update (--skip-update)."
fi

echo "[2/3] Running backtest orchestration..."
"$PYTHON_CMD" bt_orchestrator.py --stocklist "$STOCKLIST"

echo "[3/3] Generating daily trade suggestions..."
SUGGEST_CMD=(
  "$PYTHON_CMD" generate_daily_trade_suggestions.py
  --stocklist "$STOCKLIST"
  --positions-source "$POSITIONS_SOURCE"
  --backtest-tag "$BACKTEST_TAG"
  --available-cash "$AVAILABLE_CASH"
  --target-positions "$TARGET_POSITIONS"
  --write-next-positions
  --next-positions-output "$NEXT_POSITIONS_OUTPUT"
)

if [[ -n "$AS_OF_DATE" ]]; then
  SUGGEST_CMD+=(--as-of-date "$AS_OF_DATE")
fi

if [[ "$POSITIONS_SOURCE" == "file" && -n "$POSITIONS_FILE" ]]; then
  SUGGEST_CMD+=(--positions-file "$POSITIONS_FILE")
fi

"${SUGGEST_CMD[@]}"

echo ""
echo "Pipeline finished successfully."
echo "Backtest summary: backtest_results/strategy_summary_rci_ma_bt.csv"
echo "Suggestions: backtest_results/daily_suggestions_<SIGNAL_DATE>.csv"
echo "Next positions: $NEXT_POSITIONS_OUTPUT"
