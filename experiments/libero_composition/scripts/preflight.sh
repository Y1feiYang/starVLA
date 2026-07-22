#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
LOCAL_DEPS="$EXP_ROOT/.deps"
PATHS="${PATHS_CONFIG:-$EXP_ROOT/configs/paths.local.yaml}"

readarray -t CONFIG < <("${PYTHON:-python3}" -c '
import sys, yaml
data = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print(data["python"])
print(data["server_python"])
print(data["gr00t_root"])
print(data["libero_root"])
print(data["libero_config_path"])
' "$PATHS")
PYTHON_BIN="${CONFIG[0]}"
SERVER_PYTHON="${CONFIG[1]}"
STARVLA_ROOT="${CONFIG[2]}"
LIBERO_ROOT="${CONFIG[3]}"
LIBERO_CONFIG_PATH="${CONFIG[4]}"

export LIBERO_CONFIG_PATH
export PYTHONPATH="$LOCAL_DEPS:$LIBERO_ROOT:$STARVLA_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export NO_ALBUMENTATIONS_UPDATE=1

"$PYTHON_BIN" -c '
import sys, torch
import mujoco, robosuite, yaml
from experiments.libero_composition.libero_composition.config import PathConfig, EvalConfig, load_pairs
paths = PathConfig.load(sys.argv[1]); paths.validate()
EvalConfig.load(sys.argv[2]); _, pairs = load_pairs(sys.argv[3])
print(f"Python={sys.version.split()[0]} torch={torch.__version__} CUDA={torch.cuda.is_available()}")
print(f"MuJoCo={mujoco.__version__} robosuite={robosuite.__version__} pairs={len(pairs)}")
' "$PATHS" "$EXP_ROOT/configs/eval_default.yaml" "$EXP_ROOT/configs/pairs_goal.yaml"
PYTHONPATH="$LOCAL_DEPS:$STARVLA_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$SERVER_PYTHON" "$STARVLA_ROOT/deployment/model_server/server_policy.py" --help >/dev/null
"$PYTHON_BIN" "$SCRIPT_DIR/inspect_goal_tasks.py" --paths "$PATHS"
echo "Preflight PASS"
