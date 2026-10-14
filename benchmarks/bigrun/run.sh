#!/usr/bin/env bash
# Run the benchmark (bench/final_runs.py) with a config file.
#
#   ./run.sh CONFIG.json               start in the background (survives logout)
#   ./run.sh CONFIG.json --foreground  run in this terminal (for the smoke test)
#   ./run.sh status                    is it running? last log lines, rows so far
#   ./run.sh stop                      stop the run (rerun later to resume)
#
# Single-threaded: the three algorithms run back to back on each graph, one
# graph at a time; numeric libraries are limited to one thread. Resumable:
# finished rows in <outdir>/times.csv and ops.csv are skipped on restart.

cd "$(dirname "$0")" || exit 1
PKG="$(pwd)"
mkdir -p logs

if [ ! -f run_env.sh ]; then echo "run_env.sh not found: run ./setup.sh first"; exit 1; fi
. ./run_env.sh

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg \
       PYTHONUNBUFFERED=1

running_pid() {
  [ -f run.pid ] || return 1
  local pid; pid="$(cat run.pid)"
  kill -0 "$pid" 2>/dev/null && echo "$pid"
}

case "${1:-}" in
  status)
    if pid="$(running_pid)"; then echo "RUNNING (pid $pid)"; else echo "not running"; fi
    [ -e logs/latest.log ] && { echo "--- last lines of logs/latest.log"; tail -n 8 logs/latest.log; }
    for d in results_*/; do
      [ -f "$d/times.csv" ] || continue
      echo "--- $d: $(($(wc -l < "$d/times.csv") - 1)) time rows, $(($(wc -l < "$d/ops.csv") - 1)) ops rows, charts: $(ls "$d/charts" 2>/dev/null | wc -l)"
    done
    exit 0 ;;
  stop)
    if pid="$(running_pid)"; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"   # whole process group (Edmonds worker too)
      echo "sent TERM to run $pid; rerun ./run.sh CONFIG to resume"
    else
      echo "not running"
    fi
    exit 0 ;;
  ""|-h|--help)
    sed -n '2,11p' "$0"; exit 0 ;;
esac

CFG="$1"
[ -f "$CFG" ] || { echo "config file not found: $CFG"; exit 1; }
CFG="$(cd "$(dirname "$CFG")" && pwd)/$(basename "$CFG")"
if pid="$(running_pid)"; then echo "already running (pid $pid); ./run.sh status"; exit 1; fi

CHART_ARG=""
[ "$CHARTS" = no ] && CHART_ARG="--no-charts"
CMD=("$PY" -u "$PKG/bench/final_runs.py" --config "$CFG" $CHART_ARG)
LOG="logs/run_$(basename "$CFG" .json)_$(date +%Y%m%d_%H%M%S).log"
{
  echo "# $(date '+%Y-%m-%d %H:%M:%S') $(hostname)  commit $GABOW_COMMIT"
  echo "# ${CMD[*]}"
  echo "# PYTHONPATH=${PYTHONPATH:-}"
} > "$LOG"
ln -sf "$(basename "$LOG")" logs/latest.log

if [ "${2:-}" = "--foreground" ]; then
  "${CMD[@]}" 2>&1 | tee -a "$LOG"
  exit "${PIPESTATUS[0]}"
fi

if command -v setsid >/dev/null 2>&1; then
  setsid nohup "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
else
  nohup "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
fi
echo $! > run.pid
sleep 2
if running_pid >/dev/null; then
  echo "started in the background: pid $(cat run.pid)"
  echo "log: $PKG/$LOG   (follow with: tail -f logs/latest.log)"
  echo "check: ./run.sh status    stop: ./run.sh stop    resume: ./run.sh $(basename "$CFG")"
else
  echo "the run exited immediately; see $LOG:"; tail -n 20 "$LOG"; exit 1
fi
