#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PATHS="${PATHS:-${ROOT}/experiments/long_task_condition_routing_v1/configs/paths.local.yaml}"
PYTHON="$(python3 - "$PATHS" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["evaluator_python"])
PY
)"
RUN_DIR="${RUN_DIR:-${ROOT}/outputs/long_task_condition_routing_v1/runs/formal_abc_20seeds}"

cd "$ROOT"
"$PYTHON" -m experiments.long_task_condition_routing_v1.long_task_condition_routing.evaluator \
  --paths "$PATHS" \
  --eval-config experiments/long_task_condition_routing_v1/configs/eval.yaml \
  --conditions A_task8 A_task7 B_task8 B_task7 B_composite C_task8 C_task7 C_composite \
  --episodes 20 --run-dir "$RUN_DIR" --save-video
"$PYTHON" -m experiments.long_task_condition_routing_v1.long_task_condition_routing.summarize \
  --run-dir "$RUN_DIR"
