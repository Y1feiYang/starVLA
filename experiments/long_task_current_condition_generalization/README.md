# 离线 Teacher Condition 缓存实验

本目录实现冻结 StarVLA 短 prompt 教师、离线缓存 LIBERO-Goal 当前任务正文
Condition 的完整基础设施。它不包含学生训练。

当前状态：全量49,046条缓存已完成并通过验收；50个shard、约1.41 GiB，
`_SUCCESS`存在。详细结果见`RESULTS_FULL_SCALE.md`。

后续训练如何按稳定 sample ID 连接原 LeRobot 数据、拼接 ragged Condition batch、
计算 masked loss，以及现有训练器还需修改的边界，见
`TEACHER_CACHE_TRAINING_USAGE.md`。

## 缓存内容

每条记录包含：

- 稳定 `sample_id`、task、episode、frame；
- 原始任务正文 token IDs；
- Qwen2.5-VL 最后一层、动作头 cross-attention 前的 `[N_current,2048]`
  bfloat16 Condition；
- 可供 decode 和覆盖检查的最小元数据。

明确不缓存 action、教师动作、flow-matching velocity、noise、time/timestep、长 prompt
hidden states 或随机增强结果。

## 目录与入口

| 路径 | 作用 |
|---|---|
| `configs/cache.yaml` | 数据、checkpoint、shape、分片和小规模门禁配置 |
| `scripts/build_sample_index.py` | 生成 49,046 条全量索引和每任务10条的小索引 |
| `scripts/inspect_teacher_path.py` | 真实 checkpoint 链路和 shape 检查 |
| `scripts/cache_teacher_conditions.py` | 冻结教师、原子分片缓存、resume和空间检查 |
| `scripts/validate_teacher_cache.py` | 覆盖/decode/recompute/shape/prompt诊断 |
| `scripts/check_training_cache.py` | 不加载模型/GPU的训练前缓存读取检查 |
| `teacher_condition_cache/store.py` | manifest、`_SUCCESS`、LRU reader和batch padding |
| `teacher_condition_cache/training.py` | LeRobot索引连接、训练collator和masked MSE |
| `INSPECTION_REPORT.md` | 模型与数据链路检查结论 |
| `RESULTS_SMALL_SCALE.md` | 100条小规模缓存结果 |
| `RESULTS_FULL_SCALE.md` | 49,046条全量验收结果 |
| `TEACHER_CACHE_TRAINING_USAGE.md` | 后续Student训练使用说明 |

共享模型接口为
`Qwen_GR00T.encode_action_condition(condition_source="task_body")`。训练 `forward()` 和
推理 `predict_action()` 也已改为复用该接口的 routing 路径。

## 执行顺序

```bash
PYTHONPATH=. python experiments/long_task_current_condition_generalization/scripts/build_sample_index.py

CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python \
  experiments/long_task_current_condition_generalization/scripts/inspect_teacher_path.py \
  --index outputs/long_task_current_condition_generalization/indexes/libero_goal_small.jsonl \
  --output outputs/long_task_current_condition_generalization/inspection/teacher_path.json

CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python \
  experiments/long_task_current_condition_generalization/scripts/cache_teacher_conditions.py \
  --index outputs/long_task_current_condition_generalization/indexes/libero_goal_small.jsonl \
  --output outputs/long_task_current_condition_generalization/cache_small

CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python \
  experiments/long_task_current_condition_generalization/scripts/validate_teacher_cache.py \
  --index outputs/long_task_current_condition_generalization/indexes/libero_goal_small.jsonl \
  --cache outputs/long_task_current_condition_generalization/cache_small \
  --output outputs/long_task_current_condition_generalization/validation/small_cache.json \
  --recompute-count 100
```

小规模门禁通过后才能运行全量：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python \
  experiments/long_task_current_condition_generalization/scripts/cache_teacher_conditions.py \
  --index outputs/long_task_current_condition_generalization/indexes/libero_goal_full.jsonl \
  --output outputs/long_task_current_condition_generalization/cache_full \
  --batch-size 16
```

完整缓存必须同时满足：

- manifest 的 `record_count=49046`；
- sample IDs 与全量索引严格相等；
- `sample_index_sha256=d496293cd96c21cb347518bd421633884e365a72dc782bed8db957ab099e5988`；
- 存在 `_SUCCESS`；
- 全量验证通过。

## Resume和安全检查

- shard 先写 `.tmp`，完成后原子 rename。
- manifest 每次 shard 落盘后原子更新。
- 只有记录集合与索引严格相等时才写 `_SUCCESS`。
- checkpoint、processor、tokenizer、图像变换和索引 hash 不匹配时拒绝 resume/read。
- 编码 batch size 写入 metadata；抽样重算会恢复目标样本所属的原始 batch，避免
  BF16/SDPA 因不同 padding 组合产生伪差异。
- 启动前估算缓存空间并检查磁盘余量。
- reader 只按需加载 shard，并用 LRU 限制内存。

## 测试

当前环境的 `basic_env` 未安装 pytest，可复用系统 pytest 且关闭第三方插件自动加载：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. \
  /media/liang/12T/shared/conda_envs/basic_env/bin/python - <<'PY'
import sys
sys.path.append("/usr/lib/python3/dist-packages")
import pytest
raise SystemExit(pytest.main([
    "-q",
    "experiments/long_task_current_condition_generalization/tests",
    "experiments/long_task_condition_routing_v1/tests",
    "experiments/long_task_condition_routing_d/tests",
]))
PY
```
