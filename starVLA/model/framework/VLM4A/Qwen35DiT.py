# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License").
"""
Qwen3.5-DiT Framework

Dual-system VLA prototype:
  - System 2: Qwen3.5-VL encodes image/instruction context.
  - System 1: a compact DiT diffusion action head generates continuous chunks.

This intentionally stays close to InternVLA-M1's DiT path while removing DINO,
so the first LIBERO branch has fewer moving parts and can reuse StarVLA's
existing training/evaluation interfaces.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.modules.action_model.DiTActionHeader import get_action_model
from starVLA.model.modules.projector.QFormer import get_layerwise_qformer
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch
from starVLA.training.trainer_utils.trainer_tools import resize_images

logger = initialize_overwatch(__name__)


@dataclass
class Qwen35DiTDefaultConfig:
    """Defaults for Qwen3.5 + Layerwise QFormer + DiT action generation."""

    name: str = "Qwen35DiT"

    qwenvl: dict = field(
        default_factory=lambda: {
            "base_vlm": "/media/liang/12T/shared/models/Qwen3.5-4B",
            "attn_implementation": "flash_attention_2",
        }
    )

    layer_qformer: dict = field(
        default_factory=lambda: {
            # Qwen3.5-4B has 32 text layers; use the last 12 by default.
            "qformer_start_layer": 20,
            "qformer_end_layer": 32,
            "num_query_tokens": 64,
            "input_dim": 2560,
            "ouptput_dim": 768,
        }
    )

    action_model: dict = field(
        default_factory=lambda: {
            "action_model_type": "DiT-B",
            "action_hidden_dim": 768,
            "action_dim": 7,
            "state_dim": 7,
            "action_horizon": 8,
            "past_action_window_size": 0,
            "repeated_diffusion_steps": 4,
            "diffusion_steps": 100,
            "noise_schedule": "squaredcos_cap_v2",
            "num_ddim_steps": 10,
        }
    )


@FRAMEWORK_REGISTRY.register("Qwen35DiT")
@FRAMEWORK_REGISTRY.register("Qwen3.5-DiT")
class Qwen35_DiT(baseframework):
    """Qwen3.5-VL conditioned DiT diffusion policy."""

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.config = merge_framework_config(Qwen35DiTDefaultConfig, config)
        self.qwen_vl_interface = get_vlm_model(config=self.config)

        vlm_hf_cfg = self.qwen_vl_interface.model.config
        text_cfg = getattr(vlm_hf_cfg, "text_config", vlm_hf_cfg)
        llm_hidden_size = int(getattr(vlm_hf_cfg, "hidden_size", text_cfg.hidden_size))
        num_vl_layers = int(text_cfg.num_hidden_layers)

        self.config.framework.qwenvl.vl_hidden_dim = llm_hidden_size
        self.config.framework.qwenvl.num_vl_layers = num_vl_layers
        self._clamp_qformer_layers(num_vl_layers)
        self.config.framework.layer_qformer.input_dim = llm_hidden_size

        self.layer_qformer = get_layerwise_qformer(config=self.config)
        self.action_model = get_action_model(config=self.config)
        self.action_horizon = int(self.config.framework.action_model.action_horizon)

    def _clamp_qformer_layers(self, num_vl_layers: int) -> None:
        qformer_cfg = self.config.framework.layer_qformer
        end_layer = int(qformer_cfg.get("qformer_end_layer", num_vl_layers))
        start_layer = int(qformer_cfg.get("qformer_start_layer", max(0, end_layer - 12)))
        end_layer = min(end_layer, num_vl_layers)
        start_layer = max(0, min(start_layer, end_layer - 1))
        qformer_cfg.qformer_start_layer = start_layer
        qformer_cfg.qformer_end_layer = end_layer

    def _encode_action_condition(self, batch_images: List, instructions: List[str]) -> torch.Tensor:
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images,
            instructions=instructions,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )

        start_layer = int(self.config.framework.layer_qformer.qformer_start_layer)
        end_layer = int(self.config.framework.layer_qformer.qformer_end_layer)
        condition_features = list(qwenvl_outputs.hidden_states[start_layer:end_layer])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.layer_qformer(condition_features)

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]

        action_condition = self._encode_action_condition(batch_images, instructions)

        with torch.autocast("cuda", dtype=torch.float32):
            actions = torch.tensor(np.array(actions), device=action_condition.device, dtype=action_condition.dtype)
            actions_target = actions[:, -self.action_horizon :, :]

            repeated_diffusion_steps = int(
                self.config.framework.action_model.get("repeated_diffusion_steps", 4)
            )
            actions_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            condition_repeated = action_condition.repeat(repeated_diffusion_steps, 1, 1)

            noise_pred, noise, _ = self.action_model(actions_repeated, condition_repeated)
            action_loss = self.action_model.loss(noise_pred, noise)

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict] = None,
        cfg_scale: float = 1.5,
        use_ddim: bool = True,
        num_ddim_steps: Optional[int] = None,
        **kwargs,
    ) -> dict:
        if not isinstance(examples, list):
            examples = [examples]

        batch_images = [to_pil_preserve(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]

        train_obs_image_size = getattr(self.config.datasets.vla_data, "obs_image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        action_condition = self._encode_action_condition(batch_images, instructions)

        model_dtype = next(self.action_model.net.parameters()).dtype
        batch_size = action_condition.shape[0]
        noise = torch.randn(
            batch_size,
            self.action_horizon,
            self.action_model.in_channels,
            device=action_condition.device,
            dtype=model_dtype,
        )

        using_cfg = cfg_scale > 1.0
        if using_cfg:
            noise = torch.cat([noise, noise], dim=0)
            uncondition = self.action_model.net.z_embedder.uncondition.unsqueeze(0)
            uncondition = uncondition.expand(batch_size, -1, -1)
            z = torch.cat([action_condition, uncondition], dim=0)
            sample_fn = self.action_model.net.forward_with_cfg
            model_kwargs = {"z": z, "cfg_scale": cfg_scale}
        else:
            sample_fn = self.action_model.net.forward
            model_kwargs = {"z": action_condition}

        num_ddim_steps = int(
            num_ddim_steps
            or kwargs.get("num_ddim_steps", self.config.framework.action_model.get("num_ddim_steps", 10))
        )

        with torch.autocast("cuda", dtype=torch.float32):
            if use_ddim:
                if self.action_model.ddim_diffusion is None:
                    self.action_model.create_ddim(ddim_step=num_ddim_steps)
                samples = self.action_model.ddim_diffusion.ddim_sample_loop(
                    sample_fn,
                    noise.shape,
                    noise=noise,
                    clip_denoised=False,
                    model_kwargs=model_kwargs,
                    progress=False,
                    device=action_condition.device,
                    eta=0.0,
                )
            else:
                samples = self.action_model.diffusion.p_sample_loop(
                    sample_fn,
                    noise.shape,
                    noise=noise,
                    clip_denoised=False,
                    model_kwargs=model_kwargs,
                    progress=False,
                    device=action_condition.device,
                )

        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)

        return {"normalized_actions": samples.detach().float().cpu().numpy()}
