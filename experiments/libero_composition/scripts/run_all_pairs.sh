#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PATHS="${PATHS_CONFIG:-$EXP_ROOT/configs/paths.local.yaml}"
EPISODES="${EPISODES:-20}"

readarray -t CONFIG < <("${PYTHON:-python3}" -c '
import sys, yaml
data = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print(data["python"])
print(data["output_root"])
' "$PATHS")
PYTHON_BIN="${CONFIG[0]}"
OUTPUT_ROOT="${CONFIG[1]}"
readarray -t PAIRS < <("$PYTHON_BIN" -c '
import sys, yaml
for pair in yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["pairs"]:
    print(pair["pair_id"])
' "$EXP_ROOT/configs/pairs_goal.yaml")

for PAIR_ID in "${PAIRS[@]}"; do
  "$PYTHON_BIN" "$SCRIPT_DIR/generate_composite_bddl.py" \
    --paths "$PATHS" --config "$EXP_ROOT/configs/pairs_goal.yaml" --pair-id "$PAIR_ID"
  "$PYTHON_BIN" -m experiments.libero_composition.libero_composition.evaluator \
    --paths "$PATHS" \
    --pairs "$EXP_ROOT/configs/pairs_goal.yaml" \
    --eval-config "$EXP_ROOT/configs/eval_default.yaml" \
    --pair-id "$PAIR_ID" \
    --conditions single_a single_b composite_full oracle_switch a_reprompt_from_a_state b_after_a_explicit b_after_a_explicit_robot_home single_b_from_a_robot_home \
    --episodes "$EPISODES" \
    --save-video \
    "$@"
  "$PYTHON_BIN" "$SCRIPT_DIR/summarize_results.py" --run-dir "$OUTPUT_ROOT/latest"
done
