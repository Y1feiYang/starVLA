#!/usr/bin/env bash
set -euo pipefail

STARVLA_DIR="${STARVLA_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)}"
LIBERO_HOME="${LIBERO_HOME:-}"
LIBERO_PYTHON="${LIBERO_PYTHON:-python}"
CKPT="${CKPT:-${STARVLA_DIR}/playground/Checkpoints/libero_example/checkpoints/steps_50000_pytorch_model.pt}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-6694}"
TASK_SUITE_NAME="${TASK_SUITE_NAME:-libero_goal}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
NUM_STEPS_WAIT="${NUM_STEPS_WAIT:-10}"
MAX_TASKS="${MAX_TASKS:--1}"
SEED="${SEED:-7}"
UNNORM_KEY="${UNNORM_KEY:-}"
EVAL_ROOT_DIR="${EVAL_ROOT_DIR:-results/Evals}"
EVAL_RUN_NAME="${EVAL_RUN_NAME:-}"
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

safe_segment() {
  local value="$1"
  value="${value//\//__}"
  value="${value// /_}"
  value="${value//./_}"
  printf '%s' "${value}"
}

CKPT_PATH_NO_FILE="$(dirname "${CKPT}")"
CKPT_NAME="$(basename "${CKPT}")"
CKPT_STEM="${CKPT_NAME%.*}"
if [[ "$(basename "${CKPT_PATH_NO_FILE}")" == "checkpoints" ]]; then
  RUN_DIR="$(dirname "${CKPT_PATH_NO_FILE}")"
  RUN_NAME="$(basename "${RUN_DIR}")"
  RUN_GROUP="$(basename "$(dirname "${RUN_DIR}")")"
  if [[ -n "${RUN_GROUP}" && "${RUN_GROUP}" != "Checkpoints" && "${RUN_GROUP}" != "results" && "${RUN_GROUP}" != "." ]]; then
    RUN_NAME="${RUN_GROUP}/${RUN_NAME}"
  fi
else
  RUN_NAME="$(basename "${CKPT_PATH_NO_FILE}")"
fi
if [[ -n "${EVAL_RUN_NAME}" ]]; then
  RUN_NAME="${EVAL_RUN_NAME}"
fi
RESULT_ROOT="${EVAL_ROOT_DIR}/${TASK_SUITE_NAME}/$(safe_segment "${RUN_NAME}")/$(safe_segment "${CKPT_STEM}")/standard"
EVAL_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
VIDEO_OUT_PATH="${RESULT_ROOT}/eval_${EVAL_TIMESTAMP}"
LOG_PATH="${VIDEO_OUT_PATH}/eval.log"

mkdir -p "${VIDEO_OUT_PATH}"

eval_args=(
  --args.pretrained-path "${CKPT}"
  --args.host "${HOST}"
  --args.port "${PORT}"
  --args.task-suite-name "${TASK_SUITE_NAME}"
  --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}"
  --args.num-steps-wait "${NUM_STEPS_WAIT}"
  --args.max-tasks "${MAX_TASKS}"
  --args.seed "${SEED}"
  --args.video-out-path "${VIDEO_OUT_PATH}"
)

if [[ -n "${UNNORM_KEY}" ]]; then
  eval_args+=(--args.unnorm-key "${UNNORM_KEY}")
fi

if [[ -n "${EVAL_ARGS:-}" ]]; then
  read -r -a eval_overrides_array <<< "${EVAL_ARGS}"
  eval_args+=("${eval_overrides_array[@]}")
fi
eval_args+=("$@")

{
  echo "Writing LIBERO eval log to ${LOG_PATH}"
  echo "Reproduce with:"
  printf '%q ' "${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO/eval_files/eval_libero.py "${eval_args[@]}"
  printf '\n\n'
} | tee "${LOG_PATH}"

set +e
"${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO/eval_files/eval_libero.py "${eval_args[@]}" 2>&1 | tee -a "${LOG_PATH}"
EVAL_STATUS="${PIPESTATUS[0]}"
set -e

exit "${EVAL_STATUS}"
