#!/usr/bin/env bash
set -e
PROJ="${PROJ_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PROJ"
mkdir -p logs

COST_LIMIT="${1:?Usage: launch_remote_v2.sh <cost_limit_d> <rule_ef_rate>}"
RULE_EF="${2:?Usage: launch_remote_v2.sh <cost_limit_d> <rule_ef_rate>}"

LOGFILE="$PROJ/logs/master_v2_$(date +%Y%m%d_%H%M%S).log"
ln -sf "$LOGFILE" "$PROJ/logs/master_v2_latest.log"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

setsid nohup "$PROJ/ENV/bin/python" -u "$PROJ/scripts/run_phase4_to_6_autonomous.py" \
    --cost-limit "$COST_LIMIT" \
    --rule-ef "$RULE_EF" \
    --main-steps 150000 \
    --tuning-steps 60000 \
    --asymp-steps 500000 \
    --slots-per-gpu 6 \
    --cpu-slots 48 \
    </dev/null >"$LOGFILE" 2>&1 &

PID=$!
echo "$PID" > "$PROJ/logs/master_v2.pid"
echo "LAUNCHED_PID=$PID"
echo "LOGFILE=$LOGFILE"
sleep 3
ps -p "$PID" -o pid,ppid,cmd
