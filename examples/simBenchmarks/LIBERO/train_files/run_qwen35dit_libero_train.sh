#!/usr/bin/env bash
set -euo pipefail

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
if [[ -n "${NCCL_IB_HCA:-}" ]]; then
  export NCCL_IB_HCA
fi
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-10000}"
export NCCL_SOCKET_TIMEOUT_MS="${NCCL_SOCKET_TIMEOUT_MS:-360000}"

# editable configs
Framework_name="${Framework_name:-Qwen35DiT}"
freeze_module_list="${freeze_module_list:-qwen_vl_interface}"
base_vlm="${base_vlm:-/media/liang/12T/shared/models/Qwen3.5-4B}"
config_yaml="${config_yaml:-./examples/simBenchmarks/LIBERO/train_files/starvla_qwen35dit_libero.yaml}"
libero_data_root="${libero_data_root:-playground/Datasets/LEROBOT_LIBERO_DATA}"
data_mix="${data_mix:-libero_10}"
run_root_dir="${run_root_dir:-./results/Checkpoints}"
run_id="${run_id:-$(date +%Y%m%d_%H%M%S)_qwen35dit_${data_mix}}"
wandb_entity="${wandb_entity:-fei-team}"
wandb_project="${wandb_project:-LongerHorizonVLA}"
per_device_batch_size="${per_device_batch_size:-4}"
video_backend="${video_backend:-pyav}"
max_train_steps="${max_train_steps:-10000}"
save_interval="${save_interval:-5000}"
logging_frequency="${logging_frequency:-100}"
eval_interval="${eval_interval:-100}"
starvla_env="${starvla_env:-/media/liang/12T/shared/conda_envs/basic_env}"
accelerate_bin="${accelerate_bin:-${starvla_env}/bin/accelerate}"

output_dir="${run_root_dir}/${run_id}"
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"

num_processes="${NUM_PROCESSES:-3}"

train_args=(
  --config_yaml "${config_yaml}"
  --framework.name "${Framework_name}"
  --framework.qwenvl.base_vlm "${base_vlm}"
  --datasets.vla_data.data_root_dir "${libero_data_root}"
  --datasets.vla_data.data_mix "${data_mix}"
  --datasets.vla_data.per_device_batch_size "${per_device_batch_size}"
  --datasets.vla_data.video_backend "${video_backend}"
  --trainer.freeze_modules "${freeze_module_list}"
  --trainer.max_train_steps "${max_train_steps}"
  --trainer.save_interval "${save_interval}"
  --trainer.logging_frequency "${logging_frequency}"
  --trainer.eval_interval "${eval_interval}"
  --run_root_dir "${run_root_dir}"
  --run_id "${run_id}"
  --wandb_project "${wandb_project}"
  --wandb_entity "${wandb_entity}"
)

if [[ -n "${TRAIN_OVERRIDES:-}" ]]; then
  read -r -a train_overrides_array <<< "${TRAIN_OVERRIDES}"
  train_args+=("${train_overrides_array[@]}")
fi
train_args+=("$@")

"${accelerate_bin}" launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes "${num_processes}" \
  starVLA/training/train_starvla.py \
  "${train_args[@]}"
