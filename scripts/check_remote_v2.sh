#!/usr/bin/env bash
PROJ="${PROJ_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PROJ"
echo "=== MASTER PID ==="
if [ -f logs/master_v2.pid ]; then
  PID=$(cat logs/master_v2.pid)
  ps -p "$PID" -o pid,etime,pcpu,pmem,cmd || echo "MASTER NOT RUNNING (PID=$PID)"
fi
echo "=== ACTIVE WORKERS ==="
pgrep -af "run_single_v2.py|eval_suite_v2.py" | wc -l
echo "=== GPUS ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv
echo "=== COMPLETED RUNS ==="
echo "Tuning (target 96):   $(find results_v2/tuning -name final_eval.json 2>/dev/null | wc -l)"
echo "E1 (target 40):       $(find results_v2/E1 -name final_eval.json 2>/dev/null | wc -l)"
echo "E1_500k (target 10):  $(find results_v2/E1_500k -name final_eval.json 2>/dev/null | wc -l)"
echo "E3 (target 25):       $(find results_v2/E3 -name final_eval.json 2>/dev/null | wc -l)"
echo "E4 (target 20):       $(find results_v2/E4 -name final_eval.json 2>/dev/null | wc -l)"
echo "E7 (target 10):       $(find results_v2/E7 -name final_eval.json 2>/dev/null | wc -l)"
echo "Eval JSONs:           $(ls results_v2/eval/*.json 2>/dev/null | wc -l)"
echo "=== LATEST MASTER LOG ==="
tail -n 25 logs/master_v2_latest.log 2>/dev/null || true
