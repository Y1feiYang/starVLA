#!/usr/bin/env bash
set -euo pipefail

# E007: Qwen35DiT LIBERO-10 partial VLM unfreezing ablation.
# Select with VARIANT=action_side|vision_encoder|llm_top4|vision_encoder_llm_top4.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VARIANT="${VARIANT:-vision_encoder}"

export Framework_name="${Framework_name:-Qwen35DiT}"
export freeze_module_list="${freeze_module_list:-qwen_vl_interface}"
export base_vlm="${base_vlm:-/media/liang/12T/shared/models/Qwen3.5-4B}"
export config_yaml="${config_yaml:-${SCRIPT_DIR}/starvla_qwen35dit_libero.yaml}"
export data_mix="${data_mix:-libero_10}"
export run_root_dir="${run_root_dir:-./results/Checkpoints}"
export wandb_entity="${wandb_entity:-fei-team}"
export wandb_project="${wandb_project:-LongerHorizonVLA}"
export per_device_batch_size="${per_device_batch_size:-4}"
export video_backend="${video_backend:-pyav}"
export max_train_steps="${max_train_steps:-10000}"
export save_interval="${save_interval:-5000}"
export logging_frequency="${logging_frequency:-100}"
export eval_interval="${eval_interval:-100}"

case "${VARIANT}" in
  action_side)
    export run_id="${run_id:-e007_qwen35dit_libero10_actionside_10k}"
    export unfreeze_module_list="${unfreeze_module_list:-}"
    export unfreeze_llm_top_layers="${unfreeze_llm_top_layers:-0}"
    export unfreeze_llm_layers_path="${unfreeze_llm_layers_path:-}"
    ;;
  vision_encoder)
    export run_id="${run_id:-e007_qwen35dit_libero10_vision_encoder_10k}"
    export unfreeze_module_list="${unfreeze_module_list:-qwen_vl_interface.model.model.visual}"
    export unfreeze_llm_top_layers="${unfreeze_llm_top_layers:-0}"
    export unfreeze_llm_layers_path="${unfreeze_llm_layers_path:-}"
    ;;
  llm_top4)
    export run_id="${run_id:-e007_qwen35dit_libero10_llm_top4_10k}"
    export unfreeze_module_list="${unfreeze_module_list:-}"
    export unfreeze_llm_top_layers="${unfreeze_llm_top_layers:-4}"
    export unfreeze_llm_layers_path="${unfreeze_llm_layers_path:-qwen_vl_interface.model.model.language_model.layers}"
    ;;
  vision_encoder_llm_top4)
    export run_id="${run_id:-e007_qwen35dit_libero10_vision_encoder_llm_top4_10k}"
    export unfreeze_module_list="${unfreeze_module_list:-qwen_vl_interface.model.model.visual}"
    export unfreeze_llm_top_layers="${unfreeze_llm_top_layers:-4}"
    export unfreeze_llm_layers_path="${unfreeze_llm_layers_path:-qwen_vl_interface.model.model.language_model.layers}"
    ;;
  *)
    echo "Unknown VARIANT=${VARIANT}" >&2
    echo "Expected: action_side, vision_encoder, llm_top4, vision_encoder_llm_top4" >&2
    exit 1
    ;;
esac

exec bash "${SCRIPT_DIR}/run_qwen35dit_libero_train.sh" "$@"
