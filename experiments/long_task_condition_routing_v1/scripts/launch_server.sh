#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PATHS="${PATHS:-${ROOT}/experiments/long_task_condition_routing_v1/configs/paths.local.yaml}"
readarray -t VALUES < <(python3 - "$PATHS" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print(cfg["server_python"])
print(cfg["checkpoint_path"])
PY
)
SERVER_PYTHON="${SERVER_PYTHON:-${VALUES[0]}}"
CKPT="${CKPT:-${VALUES[1]}}"
SERVER_PORT="${SERVER_PORT:-5560}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
unset DEBUG

cd "$ROOT"
exec "$SERVER_PYTHON" -m deployment.model_server.server_policy \
  --ckpt_path "$CKPT" --port "$SERVER_PORT" --idle_timeout -1 --use_bf16
