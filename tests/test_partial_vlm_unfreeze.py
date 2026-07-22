import torch
from omegaconf import OmegaConf

from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups


class _DummyQwenBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.model = torch.nn.Module()
        self.model.model.visual = torch.nn.Linear(2, 2)
        self.model.model.language_model = torch.nn.Module()
        self.model.model.language_model.layers = torch.nn.ModuleList(
            [torch.nn.Linear(2, 2) for _ in range(4)]
        )


class _DummyVLA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qwen_vl_interface = _DummyQwenBackbone()
        self.layer_qformer = torch.nn.Linear(2, 2)
        self.action_model = torch.nn.Linear(2, 2)


def _cfg(**trainer_overrides):
    trainer = {
        "freeze_modules": "qwen_vl_interface",
        "unfreeze_modules": "",
        "unfreeze_llm_top_layers": 0,
        "unfreeze_llm_layers_path": "",
        "learning_rate": {
            "base": 2.5e-5,
            "qwen_vl_interface": 1.0e-5,
            "layer_qformer": 1.0e-4,
            "action_model": 1.0e-4,
        },
    }
    trainer.update(trainer_overrides)
    return OmegaConf.create({"trainer": trainer})


def test_partial_vlm_unfreeze_marks_only_requested_vlm_parts_trainable():
    model = _DummyVLA()
    cfg = _cfg(
        unfreeze_modules="qwen_vl_interface.model.model.visual",
        unfreeze_llm_top_layers=2,
        unfreeze_llm_layers_path="qwen_vl_interface.model.model.language_model.layers",
    )

    TrainerUtils.configure_trainable_parameters(model, cfg)

    assert all(p.requires_grad for p in model.layer_qformer.parameters())
    assert all(p.requires_grad for p in model.action_model.parameters())
    assert all(p.requires_grad for p in model.qwen_vl_interface.model.model.visual.parameters())
    assert not any(
        p.requires_grad
        for p in model.qwen_vl_interface.model.model.language_model.layers[0].parameters()
    )
    assert all(
        p.requires_grad
        for p in model.qwen_vl_interface.model.model.language_model.layers[-1].parameters()
    )


def test_param_groups_include_unfrozen_vlm_params():
    model = _DummyVLA()
    cfg = _cfg(unfreeze_modules="qwen_vl_interface.model.model.visual")
    TrainerUtils.configure_trainable_parameters(model, cfg)

    groups = build_param_lr_groups(model, cfg)
    group_names = {group["name"] for group in groups}

    assert "qwen_vl_interface" in group_names
    assert "layer_qformer" in group_names
    assert "action_model" in group_names
