# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Junqiu YU / Fudan University] in [2025].
# Design and Merged by [Jinhui YE / HKUST University] in [2025].
"""
Qwen-GR00T Framework
A lightweight implementation that Qwen-VL + Flow-matching head to directly predict continuous actions
Flow-matching header is copyright from GR00T N1.5,
"""

import sys
from pathlib import Path

# Add workspace root to Python path if not already there
_workspace_root = Path(__file__).parent.parent.parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.VLM4A.condition_routing import (
    condition_token_counts,
    resolve_image_token_id,
    select_action_condition,
)
from starVLA.model.framework.VLM4A.task_condition import select_task_body_batch
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.modules.action_model.GR00T_ActionHeader import FlowmatchingActionHead, get_action_model
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils.trainer_tools import resize_images


# ──────────────────────────────────────────────────────────────────────
#  Default Config for QwenGR00T
#  - Documents every framework-level parameter with type + description
#  - YAML values override these defaults; extra YAML keys are preserved
# ──────────────────────────────────────────────────────────────────────
@dataclass
class QwenGR00TDefaultConfig:
    """QwenGR00T framework default parameters.

    All fields can be overridden by the corresponding key in the YAML
    ``framework:`` section.  Extra YAML keys not listed here are kept
    as-is (Config-as-API flexibility).
    """

    # --- Registry identifier ---
    name: str = "QwenGR00T"

    # === VLM backbone (Qwen2.5-VL / Qwen3-VL) ===
    qwenvl: dict = field(
        default_factory=lambda: {
            # Path to base VLM checkpoint (local or HF hub id)
            "base_vlm": "./playground/Pretrained_models/Qwen3-VL-4B-Instruct",
            # Attention implementation: "flash_attention_2" | "eager" | "sdpa"
            "attn_implementation": "flash_attention_2",
            # VLM hidden dimension (used for cross-attention alignment)
            "vl_hidden_dim": 2048,
        }
    )

    # # === DINO encoder (optional multi-view spatial tokens) === Dino is not used in this QwenGR00T version, we can add it later when we want to use it
    # dino: dict = field(default_factory=lambda: {
    #     # DINO backbone variant: "dinov2_vits14" | "dinov2_vitb14" | ...
    #     "dino_backbone": "dinov2_vits14",
    # })

    # === Action head (Flow-matching / DiT diffusion) ===
    action_model: dict = field(
        default_factory=lambda: {
            # DiT model size: "DiT-B" | "DiT-L" | "DiT-XL"
            "action_model_type": "DiT-B",
            # Hidden dim for action model (auto-aligned at runtime)
            "action_hidden_dim": 1024,
            "hidden_size": 1024,
            # Whether to add positional embeddings in the action head
            "add_pos_embed": True,
            "max_seq_len": 1024,
            # Dimensionality of each action vector (e.g., 7 for 6-DoF + gripper)
            "action_dim": 7,
            # State dimension (proprioception input)
            "state_dim": 7,
            # Canonical chunk length (number of action steps the head predicts).
            # Legacy YAMLs may use future_action_window_size = action_horizon - 1;
            # apply_config_compat normalises both directions.
            "action_horizon": 8,
            # Repeat factor for flow-matching loss (more noise samples per batch)
            "repeated_diffusion_steps": 8,
            # Beta distribution params for noise schedule
            "noise_beta_alpha": 1.5,
            "noise_beta_beta": 1.0,
            "noise_s": 0.999,
            "num_timestep_buckets": 1000,
            # Inference denoising steps
            "num_inference_timesteps": 4,
            # Number of vision tokens fed to action head
            "num_target_vision_tokens": 32,
            # === DiT Transformer sub-config ===
            "diffusion_model_cfg": {
                # Cross-attention dim (aligned to VLM hidden_size at runtime)
                "cross_attention_dim": 2048,
                "dropout": 0.2,
                "final_dropout": True,
                "interleave_self_attention": True,
                "norm_type": "ada_norm",
                "num_layers": 16,
                "output_dim": 1024,
                "positional_embeddings": None,
            },
        }
    )

    condition_routing: dict = field(
        default_factory=lambda: {
            "mode": "full",
            "current_start": "<CURRENT_TASK>",
            "current_end": "</CURRENT_TASK>",
            "include_current_end_marker": True,
            "strict": True,
        }
    )

    # # === Training precision flag === This is unnecessary, unused parameter
    # reduce_in_full_precision: bool = True


@FRAMEWORK_REGISTRY.register("QwenGR00T")
class Qwen_GR00T(baseframework):
    """
    Multimodal vision-language-action model (GR00T variant).

    Components:
      - Qwen2.5-VL / Qwen3-VL backbone for fused language/vision token embeddings
      - Flow-matching (DiT) diffusion head for continuous action sequence modeling

    Focus: Predict future continuous actions conditioned on images + instruction.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        # Merge framework defaults with YAML config (YAML wins on conflicts)
        self.config = merge_framework_config(QwenGR00TDefaultConfig, config)
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        # align dims --> we should put them to config or no?
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = (
            self.qwen_vl_interface.model.config.hidden_size
        )

        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)

        # `action_horizon` is the single source of truth for chunk length.
        # Legacy aliases (`future_action_window_size`, `past_action_window_size`)
        # are normalised upstream by `share_tools.apply_config_compat`, so we
        # only ever read `action_horizon` here.
        self.action_horizon = int(self.config.framework.action_model.action_horizon)
        routing = self.config.framework.condition_routing
        self.condition_routing_mode = str(routing.get("mode", "full"))
        if self.condition_routing_mode not in {
            "full",
            "vision_current",
            "vision_current_compact",
            "vision_current_masked",
        }:
            raise ValueError(
                f"Unsupported condition_routing.mode={self.condition_routing_mode!r}"
            )
        self.current_task_start = str(routing.get("current_start", "<CURRENT_TASK>"))
        self.current_task_end = str(routing.get("current_end", "</CURRENT_TASK>"))
        self.include_current_end_marker = bool(
            routing.get("include_current_end_marker", True)
        )
        self.condition_routing_strict = bool(routing.get("strict", True))
        self.image_token_id = resolve_image_token_id(
            self.qwen_vl_interface.model.config,
            self.qwen_vl_interface.processor.tokenizer,
            fallback=151655,
        )
        logger.info(
            "QwenGR00T condition routing: mode=%s image_token_id=%d markers=(%r, %r) include_end=%s strict=%s",
            self.condition_routing_mode,
            self.image_token_id,
            self.current_task_start,
            self.current_task_end,
            self.include_current_end_marker,
            self.condition_routing_strict,
        )

    def _resolve_condition_routing(
        self,
        mode: str | None,
        include_current_end_marker: bool | None,
    ) -> tuple[str, bool]:
        selected_mode = self.condition_routing_mode if mode is None else str(mode)
        if selected_mode not in {
            "full",
            "vision_current",
            "vision_current_compact",
            "vision_current_masked",
        }:
            raise ValueError(f"Unsupported condition_routing.mode={selected_mode!r}")
        if include_current_end_marker is None:
            selected_include_end = (
                False
                if selected_mode == "vision_current"
                else self.include_current_end_marker
            )
        else:
            selected_include_end = bool(include_current_end_marker)
        return selected_mode, selected_include_end

    def _action_condition(
        self,
        *,
        qwen_inputs,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        mode: str | None = None,
        include_current_end_marker: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        selected_mode, selected_include_end = self._resolve_condition_routing(
            mode,
            include_current_end_marker,
        )
        return select_action_condition(
            mode=selected_mode,
            input_ids=qwen_inputs.get("input_ids"),
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            tokenizer=self.qwen_vl_interface.processor.tokenizer,
            image_token_id=self.image_token_id,
            current_start=self.current_task_start,
            current_end=self.current_task_end,
            include_current_end_marker=selected_include_end,
            strict=self.condition_routing_strict,
        )

    def encode_action_condition(
        self,
        *,
        images,
        instructions,
        condition_source: str = "routing",
        mode: str | None = None,
        include_current_end_marker: bool | None = None,
    ) -> dict:
        """Encode the VLM condition consumed by the action head or cache.

        ``condition_source='routing'`` preserves the existing full/compact/
        masked behavior. ``condition_source='task_body'`` selects only the
        original short task text using rendered character offsets mapped
        through Qwen's image-token expansion.
        """
        qwen_inputs, prompt_metadata = (
            self.qwen_vl_interface.build_qwenvl_inputs_with_prompt_metadata(
                images=images,
                instructions=instructions,
            )
        )
        original_attention_mask = qwen_inputs.get("attention_mask", None)
        if original_attention_mask is None:
            original_attention_mask = torch.ones_like(
                qwen_inputs["input_ids"], dtype=torch.bool
            )
        else:
            original_attention_mask = original_attention_mask.to(dtype=torch.bool)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            original_hidden = outputs.hidden_states[-1]

        if condition_source == "task_body":
            hidden, mask, token_ids, selections = select_task_body_batch(
                tokenizer=self.qwen_vl_interface.processor.tokenizer,
                prompt_metadata=prompt_metadata,
                input_ids=qwen_inputs["input_ids"],
                attention_mask=original_attention_mask,
                hidden_states=original_hidden,
                image_token_id=self.image_token_id,
            )
        elif condition_source == "routing":
            hidden, mask = self._action_condition(
                qwen_inputs=qwen_inputs,
                hidden_states=original_hidden,
                attention_mask=original_attention_mask,
                mode=mode,
                include_current_end_marker=include_current_end_marker,
            )
            token_ids = None
            selections = None
        else:
            raise ValueError(
                f"Unsupported condition_source={condition_source!r}; "
                "expected 'routing' or 'task_body'"
            )
        return {
            "hidden_states": hidden,
            "attention_mask": mask,
            "token_ids": token_ids,
            "selections": selections,
            "qwen_inputs": qwen_inputs,
            "prompt_metadata": prompt_metadata,
            "original_hidden_states": original_hidden,
            "original_attention_mask": original_attention_mask,
        }

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """ """
        batch_images = [example["image"] for example in examples]  #  [B, [PLT]]
        instructions = [example["lang"] for example in examples]  # [B, str]
        actions = [example["action"] for example in examples]  # label [B, len, 7]

        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]

        encoded = self.encode_action_condition(
            images=batch_images,
            instructions=instructions,
            condition_source="routing",
            mode=kwargs.pop("condition_routing_mode", None),
            include_current_end_marker=kwargs.pop(
                "condition_routing_include_current_end_marker", None
            ),
        )
        last_hidden = encoded["hidden_states"]
        backbone_attention_mask = encoded["attention_mask"]

        # Step 4: Action Expert Forward and Loss
        with torch.autocast("cuda", dtype=torch.float32):
            actions = torch.tensor(
                np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype
            )  # [B, T_full, action_dim]
            actions_target = actions[:, -self.action_horizon :, :]  # (B, action_horizon, action_dim)

            repeated_diffusion_steps = (
                self.config.framework.action_model.get("repeated_diffusion_steps", 4)
                if self.config and hasattr(self.config, "framework")
                else 4
            )
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            last_hidden_repeated = last_hidden.repeat(repeated_diffusion_steps, 1, 1)
            if backbone_attention_mask is not None:
                backbone_attention_mask = backbone_attention_mask.repeat(repeated_diffusion_steps, 1).to(
                    dtype=torch.bool
                )

            state_repeated = None
            if state is not None:
                state = torch.tensor(np.array(state), device=last_hidden.device, dtype=last_hidden.dtype)
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            action_loss = self.action_model(
                last_hidden_repeated, actions_target_repeated, state_repeated,
                encoder_attention_mask=backbone_attention_mask,
            )  # (B, chunk_len, action_dim)

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict],
        **kwargs: str,
    ) -> np.ndarray:
        """
        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with QwenVL (hidden states retained)
          6. Return normalized action trajectory
        Returns:
            dict:
                normalized_actions (np.ndarray): Shape [B, T, action_dim], diffusion-sampled normalized actions.
        """
        if type(examples) is not list:
            examples = [examples]
        batch_images = [to_pil_preserve(example["image"]) for example in examples]  #  [B, [PLT]]
        instructions = [example["lang"] for example in examples]  # [B, str]

        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]

        train_obs_image_size = getattr(self.config.datasets.vla_data, "obs_image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        requested_mode = kwargs.pop("condition_routing_mode", None)
        requested_include_end = kwargs.pop(
            "condition_routing_include_current_end_marker", None
        )
        selected_mode, selected_include_end = self._resolve_condition_routing(
            requested_mode,
            requested_include_end,
        )
        return_routing_diagnostics = bool(
            kwargs.pop("return_condition_routing_diagnostics", False)
        )
        encoded = self.encode_action_condition(
            images=batch_images,
            instructions=instructions,
            condition_source="routing",
            mode=selected_mode,
            include_current_end_marker=selected_include_end,
        )
        qwen_inputs = encoded["qwen_inputs"]
        original_attention_mask = encoded["original_attention_mask"]
        last_hidden = encoded["hidden_states"]
        backbone_attention_mask = encoded["attention_mask"]

        routing_diagnostics = None
        if return_routing_diagnostics:
            if selected_mode == "full":
                routing_diagnostics = [
                    {
                        "sequence_length": int(qwen_inputs["input_ids"].shape[1]),
                        "valid_tokens": int(mask.sum().item()),
                        "visible_tokens": int(mask.sum().item()),
                        "vision_tokens": int(
                            (
                                qwen_inputs["input_ids"][index].eq(self.image_token_id)
                                & mask
                            ).sum().item()
                        ),
                        "current_body_tokens": 0,
                        "current_end_tokens": 0,
                    }
                    for index, mask in enumerate(original_attention_mask.bool())
                ]
            else:
                routing_diagnostics = condition_token_counts(
                    input_ids=qwen_inputs["input_ids"],
                    attention_mask=original_attention_mask,
                    tokenizer=self.qwen_vl_interface.processor.tokenizer,
                    image_token_id=self.image_token_id,
                    include_current_end_marker=selected_include_end,
                    current_start=self.current_task_start,
                    current_end=self.current_task_end,
                    strict=self.condition_routing_strict,
                )

        state = (
            torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype)
            if state is not None
            else None
        )

        # Step 4: Action Expert Forward
        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(
                last_hidden, state, encoder_attention_mask=backbone_attention_mask
            )  # (B, chunk_len, action_dim)

        normalized_actions = pred_actions.detach().cpu().numpy()
        result = {"normalized_actions": normalized_actions}
        if routing_diagnostics is not None:
            result["routing_diagnostics"] = routing_diagnostics
        return result


if __name__ == "__main__":
    import argparse
    import os

    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    if os.getenv("DEBUGPY_ENABLE", "0") == "1":
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print("Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    cfg = OmegaConf.load(args.config_yaml)

    model: Qwen_GR00T = Qwen_GR00T(cfg)
    print(model)

    image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16),
        "image": [image],
        "lang": "This is a fake instruction for testing.",
    }
    sample2 = sample.copy()
    sample2["lang"] = "Another fake instruction for testing."

    batch = [sample, sample2]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    forward_output = model(batch)
    action_loss = forward_output["action_loss"]
    print(f"Action Loss: {action_loss.item()}")

    predict_output = model.predict_action(examples=[sample])
    normalized_actions = predict_output["normalized_actions"]
    print(f"Unnormalized Action: {normalized_actions}")

    print("Finished")
