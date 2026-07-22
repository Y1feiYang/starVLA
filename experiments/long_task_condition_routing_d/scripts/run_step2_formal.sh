#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PATHS="${PATHS:-${ROOT}/experiments/long_task_condition_routing_d/configs/paths.local.yaml}"
PYTHON="${EVALUATOR_PYTHON:-/media/liang/12T/users/lxl/Isaac-GR00T/.venv/bin/python}"
RUN_DIR="${RUN_DIR:-${ROOT}/outputs/long_task_condition_routing_d/runs/step2_c1_c4_20seeds}"
cd "$ROOT"
"$PYTHON" -m experiments.long_task_condition_routing_d.condition_routing_d.evaluator \
  --paths "$PATHS" \
  --eval-config experiments/long_task_condition_routing_d/configs/eval.yaml \
  --conditions C1_task8 C2_task8 C3_task8 C4_task8 C1_task7 C2_task7 C3_task7 C4_task7 \
  --episodes 20 --run-dir "$RUN_DIR" --save-video
"$PYTHON" -m experiments.long_task_condition_routing_d.condition_routing_d.summarize \
  --run-dir "$RUN_DIR"
