#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
LOCAL_DEPS="$EXP_ROOT/.deps"
PATHS="${PATHS_CONFIG:-$EXP_ROOT/configs/paths.local.yaml}"
PORT="${SERVER_PORT:-5556}"

readarray -t CONFIG < <("${PYTHON:-python3}" -c '
import sys, yaml
data = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
for key in ("server_python", "gr00t_root", "libero_root", "libero_config_path", "checkpoint_path"):
    print(data[key])
' "$PATHS")
PYTHON_BIN="${CONFIG[0]}"
STARVLA_ROOT="${CONFIG[1]}"
LIBERO_ROOT="${CONFIG[2]}"
export LIBERO_CONFIG_PATH="${CONFIG[3]}"
MODEL_ROOT="${CONFIG[4]}"
export PYTHONPATH="$LOCAL_DEPS:$LIBERO_ROOT:$STARVLA_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export NO_ALBUMENTATIONS_UPDATE=1
unset DEBUG

cd "$STARVLA_ROOT"
exec "$PYTHON_BIN" deployment/model_server/server_policy.py \
  --ckpt_path "$MODEL_ROOT" \
  --port "$PORT" \
  --use_bf16 \
  --idle_timeout -1
