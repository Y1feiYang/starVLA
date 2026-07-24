# Current-Task Condition Adapter

本目录记录 StarVLA `Qwen_GR00T` Current-Task Condition Adapter 的配置、测试和真实
checkpoint验收。实现只提供模型接口，不构建Student Prompt/Mask，不读取Teacher缓存，
不修改Dataset，也不运行正式训练。

核心接口：

```python
output = model.forward(
    examples,
    current_task_mask=current_task_mask,          # [B,S]，最终多模态坐标
    action_condition_mask=action_condition_mask,  # [B,S]
    use_current_task_adapter=True,
    return_condition_outputs=True,
)
```

返回的 `raw_vlm_condition` 和 `adapted_vlm_condition` 均为 `[B,S,D]`。Adapter只改变
`current_task_mask=True` 的位置；外部action mask直接传给GR00T动作头。未传mask或
Adapter禁用时走旧路径。

配置片段见 `configs/student_adapter.yaml`。默认 `enabled=false`，hidden dim从真实
VLM `model.config.hidden_size`读取，当前checkpoint为2048；bottleneck为256。

测试命令：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. \
/media/liang/12T/shared/conda_envs/basic_env/bin/python - <<'PY'
import sys
sys.path.append("/usr/lib/python3/dist-packages")
import pytest
raise SystemExit(pytest.main([
    "-q",
    "experiments/current_task_condition_adapter/tests",
    "experiments/long_task_current_condition_generalization/tests",
    "experiments/long_task_condition_routing_v1/tests",
    "experiments/long_task_condition_routing_d/tests",
]))
PY
```

真实checkpoint验收：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. \
/media/liang/12T/shared/conda_envs/basic_env/bin/python \
experiments/current_task_condition_adapter/scripts/validate_real_checkpoint.py \
  --index outputs/long_task_current_condition_generalization/indexes/libero_goal_small.jsonl \
  --output outputs/current_task_condition_adapter/real_checkpoint.json \
  --device cuda
```

结果和边界见 `RESULTS.md`，编码前真实路径见 `INSPECTION_REPORT.md`。
