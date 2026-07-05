#!/usr/bin/env bash
set -euo pipefail

STARVLA_DIR="${STARVLA_DIR:-$(cd "$(dirname "$0")/../../../.." && pwd)}"
LIBERO_HOME="${LIBERO_HOME:-}"
LIBERO_PYTHON="${LIBERO_PYTHON:-python}"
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

eval_args=("$@")

LOG_PATH="$("${LIBERO_PYTHON}" - "${eval_args[@]}" <<'PY'
import pathlib
import sys
import time

args = sys.argv[1:]

def get_arg(name, default=""):
    for i, item in enumerate(args):
        if item == name and i + 1 < len(args):
            return args[i + 1]
        if item.startswith(name + "="):
            return item.split("=", 1)[1]
    return default

pretrained_path = get_arg("--args.pretrained-path")
task_suite_name = get_arg("--args.task-suite-name", "libero_10")
video_out_path = get_arg("--args.video-out-path")
eval_root_dir = get_arg("--args.eval-root-dir", "results/Evals")
eval_run_name = get_arg("--args.eval-run-name")
timestamp = time.strftime("%Y%m%d_%H%M%S")

def safe_segment(value):
    return value.replace("/", "__").replace(" ", "_").replace(".", "_")

def checkpoint_eval_name(path):
    if not path:
        return "unknown_run", "unknown_checkpoint"
    ckpt_path = pathlib.Path(path)
    ckpt_name = ckpt_path.stem
    if ckpt_path.parent.name == "checkpoints":
        run_name = ckpt_path.parent.parent.name
        parent_group = ckpt_path.parent.parent.parent.name
        if parent_group and parent_group not in {"Checkpoints", "results", "."}:
            run_name = f"{parent_group}/{run_name}"
    else:
        run_name = ckpt_path.parent.name or "unknown_run"
    return safe_segment(run_name), safe_segment(ckpt_name)

if not video_out_path:
    run_name, ckpt_name = checkpoint_eval_name(pretrained_path)
    if eval_run_name:
        run_name = safe_segment(eval_run_name)
    video_out_path = str(pathlib.Path(eval_root_dir) / task_suite_name / run_name / ckpt_name / "phase_reset" / timestamp)

path = pathlib.Path(video_out_path)
path.mkdir(parents=True, exist_ok=True)
print(path / "eval.log")
PY
)"
VIDEO_OUT_PATH="$(dirname "${LOG_PATH}")"

has_video_out_path=0
for item in "${eval_args[@]}"; do
  if [[ "${item}" == "--args.video-out-path" || "${item}" == --args.video-out-path=* ]]; then
    has_video_out_path=1
    break
  fi
done
if [[ "${has_video_out_path}" -eq 0 ]]; then
  eval_args+=(--args.video-out-path "${VIDEO_OUT_PATH}")
fi

{
  echo "Writing LIBERO phase-reset eval log to ${LOG_PATH}"
  echo "Reproduce with:"
  printf '%q ' "${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO/eval_files/eval_libero_phase_reset.py "${eval_args[@]}"
  printf '\n\n'
} | tee "${LOG_PATH}"

set +e
"${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO/eval_files/eval_libero_phase_reset.py "${eval_args[@]}" 2>&1 | tee -a "${LOG_PATH}"
EVAL_STATUS="${PIPESTATUS[0]}"
set -e

exit "${EVAL_STATUS}"
