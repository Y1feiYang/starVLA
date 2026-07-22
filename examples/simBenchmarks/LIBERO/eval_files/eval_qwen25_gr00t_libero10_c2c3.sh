#!/usr/bin/env bash
set -euo pipefail

STARVLA_DIR="${STARVLA_DIR:-$(cd "$(dirname "$0")/../../../.." && pwd)}"
LIBERO_HOME="${LIBERO_HOME:-}"
LIBERO_PYTHON="${LIBERO_PYTHON:-python}"
CKPT="${CKPT:-${STARVLA_DIR}/playground/Checkpoints/StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-6694}"
TASK_IDS="${TASK_IDS:-4,8,3}"
CONDITIONS="${CONDITIONS:-strict_oracle_long,strict_oracle_subtask}"
NUM_TRIALS_PER_CONDITION="${NUM_TRIALS_PER_CONDITION:-5}"
SEED="${SEED:-7}"
UNNORM_KEY="${UNNORM_KEY:-}"
EVAL_ROOT_DIR="${EVAL_ROOT_DIR:-results/Evals}"
EVAL_RUN_NAME="${EVAL_RUN_NAME:-Qwen2.5-VL-GR00T-LIBERO-4in1}"
ROBOT_STATE_BANK_PATH="${ROBOT_STATE_BANK_PATH:-}"
MUJOCO_GL_VALUE="${MUJOCO_GL_VALUE:-egl}"
PYOPENGL_PLATFORM_VALUE="${PYOPENGL_PLATFORM_VALUE:-egl}"

if [[ -z "${LIBERO_HOME}" ]]; then
  echo "LIBERO_HOME is required."
  echo "Example: LIBERO_HOME=/path/to/LIBERO LIBERO_PYTHON=/path/to/python bash $0"
  exit 1
fi

cd "${STARVLA_DIR}"
export LIBERO_CONFIG_PATH="${LIBERO_HOME}/libero"
export PYTHONPATH="${PYTHONPATH:-}:${LIBERO_HOME}:${STARVLA_DIR}"
export MUJOCO_GL="${MUJOCO_GL_VALUE}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM_VALUE}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-cache}"

eval_args=(
  --args.pretrained-path "${CKPT}"
  --args.host "${HOST}"
  --args.port "${PORT}"
  --args.task-suite-name libero_10
  --args.task-ids "${TASK_IDS}"
  --args.conditions "${CONDITIONS}"
  --args.num-trials-per-condition "${NUM_TRIALS_PER_CONDITION}"
  --args.seed "${SEED}"
  --args.eval-root-dir "${EVAL_ROOT_DIR}"
  --args.eval-run-name "${EVAL_RUN_NAME}"
)

if [[ -n "${UNNORM_KEY}" ]]; then
  eval_args+=(--args.unnorm-key "${UNNORM_KEY}")
fi

if [[ -n "${ROBOT_STATE_BANK_PATH}" ]]; then
  eval_args+=(--args.robot-state-bank-path "${ROBOT_STATE_BANK_PATH}")
fi

if [[ -n "${EVAL_ARGS:-}" ]]; then
  read -r -a eval_overrides_array <<< "${EVAL_ARGS}"
  eval_args+=("${eval_overrides_array[@]}")
fi

exec bash examples/simBenchmarks/LIBERO/eval_files/eval_libero_phase_reset.sh "${eval_args[@]}" "$@"
