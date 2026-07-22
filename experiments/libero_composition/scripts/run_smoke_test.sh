#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PATHS="${PATHS_CONFIG:-$EXP_ROOT/configs/paths.local.yaml}"
PAIR_ID="goal_bowl_plate_then_stove"

if [[ "${1:-}" == "--pair-id" ]]; then
  PAIR_ID="${2:?missing value for --pair-id}"
  shift 2
fi

PYTHON_BIN=$("${PYTHON:-python3}" -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["python"])' "$PATHS")
exec "$PYTHON_BIN" -m experiments.libero_composition.libero_composition.evaluator \
  --paths "$PATHS" \
  --pairs "$EXP_ROOT/configs/pairs_goal.yaml" \
  --eval-config "$EXP_ROOT/configs/eval_default.yaml" \
  --pair-id "$PAIR_ID" \
  --conditions single_a single_b composite_full \
  --episodes 3 \
  --save-video \
  "$@"
