# 离线 Teacher Condition 训练使用说明

最后更新：2026-07-24

## 1. 这份缓存能做什么

`cache_full/` 是冻结短 prompt Teacher 对 LIBERO-Goal 有效训练帧提前计算得到的
CURRENT task 正文 Condition。每条 Condition 是动作头实际 cross-attention 前的
`[N_current, 2048]` BF16 tensor，可作为长 prompt Student 当前任务表示的监督目标。

它不是一个新的图像/动作数据集，也不包含 Student prompt、action、noise、timestep 或
教师动作。训练时仍从原 LeRobot 数据集读取图像和 action，再用稳定 `sample_id` 连接
缓存。

当前代码已经提供：

- 全量索引与完整缓存；
- 按 `sample_id` 的懒加载 reader；
- 将 LeRobot 单数据集限制到49,046个有效帧并连接 Teacher 的 Dataset wrapper；
- ragged Condition padding、attention mask、Current-Task Adapter和两类对齐loss；
- 一个不加载模型/GPU的训练前读取检查。

模型侧已经支持外部`current_task_mask`、`action_condition_mask`、Adapter和Condition
中间结果，但尚未提供完整 Student 训练入口。现有 `train_starvla.py` 只计算action
loss，还需要按本文第6节接入Student Prompt/Mask和联合loss后才能开始对齐训练。

## 2. 固定产物

从仓库根目录使用以下路径：

```text
index = outputs/long_task_current_condition_generalization/indexes/libero_goal_full.jsonl
cache = outputs/long_task_current_condition_generalization/cache_full
dataset = /media/liang/12T/shared/datasets/libero_lerobot/libero_goal_no_noops_1.0.0_lerobot
```

训练前必须同时满足：

- `cache_full/_SUCCESS` 存在；
- manifest 的 `complete=true`、`record_count=49046`；
- index SHA-256 为
  `d496293cd96c21cb347518bd421633884e365a72dc782bed8db957ab099e5988`；
- cache 与 index 的 sample ID 集合严格相等；
- Teacher Condition 为 BF16、`[N,2048]`、finite。

直接运行便宜的前置检查：

```bash
PYTHONPATH=. /media/liang/12T/shared/conda_envs/basic_env/bin/python \
  experiments/long_task_current_condition_generalization/scripts/check_training_cache.py \
  --index outputs/long_task_current_condition_generalization/indexes/libero_goal_full.jsonl \
  --cache outputs/long_task_current_condition_generalization/cache_full \
  --samples 3
```

检查只加载抽中的 shard，不运行 Teacher，不需要 GPU。

## 3. 记录和 batch 结构

缓存中每条记录的关键字段：

| 字段 | 类型/shape | 含义 |
|---|---|---|
| `sample_id` | `str` | task、episode、frame 的稳定连接键 |
| `sample_index` | `int` | 全量有效样本的固定顺序 |
| `task_index` / `task` | `int` / `str` | LIBERO-Goal 任务 |
| `episode_index` / `frame_index` | `int` / `int` | 原演示帧位置 |
| `token_ids` | `[N_current]` | Teacher 短 prompt 中任务正文 token |
| `condition` | `[N_current,2048]` BF16 | Teacher 最后一层正文 hidden |
| `decoded_text` | `str` | token 定位的可读校验值 |

稳定 ID 的唯一构造方式是：

```python
from experiments.long_task_current_condition_generalization.teacher_condition_cache import (
    make_libero_goal_sample_id,
)

sample_id = make_libero_goal_sample_id(task_index, episode_index, frame_index)
```

不要用 DataLoader 的 batch 序号、随机采样序号或 parquet 行号代替它。

`collate_teacher_augmented_samples()` 的输出为：

```python
{
    "examples": list[dict],  # 原 StarVLA image/lang/action/robot_tag/state
    "teacher": {
        "sample_ids": list[str],
        "conditions": Tensor[B, N_max, 2048],
        "token_ids": Tensor[B, N_max],
        "attention_mask": BoolTensor[B, N_max],
        "lengths": LongTensor[B],
    },
}
```

padding 位只用于组成矩形 batch，不能参与 loss。

## 4. Dataset 和 DataLoader 接入

不要直接包 `LeRobotMixtureDataset`。它的 `__getitem__` 会先随机选择 dataset、
episode 和 frame，但返回的 sample 已丢失这三个 locator，无法安全连接离线缓存。
LIBERO-Goal 当前只有一个数据集，训练入口应先构造 `LeRobotSingleDataset`，再套
`IndexedTeacherConditionDataset`。

最小接入形式：

```python
from pathlib import Path
from torch.utils.data import DataLoader

from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset
from experiments.long_task_current_condition_generalization.teacher_condition_cache import (
    IndexedTeacherConditionDataset,
    collate_teacher_augmented_samples,
)

data_cfg = cfg.datasets.vla_data
base = make_LeRobotSingleDataset(
    Path(data_cfg.data_root_dir),
    "libero_goal_no_noops_1.0.0_lerobot",
    "libero_franka",
    delete_pause_frame=False,
    data_cfg=data_cfg,
)
dataset = IndexedTeacherConditionDataset(
    base,
    sample_index_path=(
        "outputs/long_task_current_condition_generalization/indexes/"
        "libero_goal_full.jsonl"
    ),
    cache_dir="outputs/long_task_current_condition_generalization/cache_full",
)
dataloader = DataLoader(
    dataset,
    batch_size=data_cfg.per_device_batch_size,
    shuffle=True,
    num_workers=data_cfg.get("num_workers", 4),
    pin_memory=True,
    collate_fn=collate_teacher_augmented_samples,
)
```

wrapper 会做四件事：

1. 用全量索引过滤每个 episode 最后7个不具备完整8-step action chunk的帧；
2. 用 `(episode_index, frame_index)` 映射回原 LeRobot sample；
3. 校验 cache/index hash、sample ID 全集和 task 文本；
4. 每个 DataLoader worker 独立打开 reader 和 shard LRU。

因此包装后的长度应严格为49,046。若不是，应停止训练，不要跳过异常样本。

## 5. Student 输入边界

Dataset wrapper 保留原 LeRobot 的短任务 `sample["lang"]`，只负责正确连接 Teacher。
它不会自动生成 Student 的结构化长 prompt。

真正训练前必须由实验配置明确 Student prompt，并确保每条训练样本同时包含：

- 与缓存相同 observation frame；
- `CURRENT_TASK`，正文等于该条 `sample["lang"]`；
- 实验指定的 `LONG_TASK` 与其它结构标签；
- 与推理实验一致的 CURRENT 在前/后顺序和结束标签设置。

不要把缓存的短 prompt hidden 直接当作 action head 输入替换 Student hidden；该缓存的
用途是监督 Student 当前任务表示。action head 仍消费 Student routing 产生的
Condition。

Teacher 图像预处理固定为 primary→wrist、224×224、无随机增强。Student 若使用随机
增强，等价于让增强后的 Student observation 对齐未增强 Teacher，必须视作一项显式
训练设计并记录；第一轮建议关闭增强以减少额外变量。

## 6. 联合 loss 的最小改动

当前 `train_starvla.py::_train_step()` 收到的是 sample list，并直接执行
`model.forward(batch_vla)`。使用新的 collator 后应改为：

```python
batch = batch_vla
examples = batch["examples"]
teacher = batch["teacher"]

output = model.forward(
    examples,
    current_task_mask=current_task_mask,
    action_condition_mask=action_condition_mask,
    use_current_task_adapter=True,
    return_condition_outputs=True,
)
action_loss = output["action_loss"]
student_full = output["adapted_vlm_condition"]

from starVLA.training.current_task_condition import (
    pack_masked_sequence,
    pooled_condition_loss,
)

student_current, student_mask = pack_masked_sequence(
    student_full,
    output["current_task_mask"],
)
condition_loss = pooled_condition_loss(
    student_current,
    student_mask,
    teacher["conditions"],
    teacher["attention_mask"],
)
total_loss = action_loss + condition_loss_weight * condition_loss
```

`Qwen_GR00T`返回的是同一次Student VLM前向中的完整Condition；Adapter只修改
`current_task_mask`位置，动作头只读取`action_condition_mask`位置，不会为了对齐loss
重复运行VLM。

当前同时提供`tokenwise_condition_loss()`和`pooled_condition_loss()`。十个任务两侧
正文token数相同，但首token ID因换行/前导空格上下文不同而不同，所以：

- 当前缓存默认使用pooled模式；
- tokenwise模式会强制检查两侧token IDs完全相同，当前诊断下会拒绝运行；
- 不得声称两侧 token IDs 完全相同；
- 不得静默 truncate、repeat 或错位配对；
- 若后续显式解决tokenization对齐，才可以切换tokenwise模式。

loss内部以FP32归一化后计算余弦距离；tokenwise额外使用小权重Smooth L1。Teacher会
detach，保持只读、`requires_grad=False`。至少记录`action_loss`、
`condition_loss`、总loss、有效token数、condition shape和Adapter delta norm。

`condition_loss_weight` 及其 schedule 尚未由当前缓存实验确定。它属于新的训练实验
超参数，应在启动训练前固定并写进配置，不能从全量缓存验收结果推导。

## 7. DDP、性能和恢复

- cache 放 CPU；每个 step 只将 collate 后的 Teacher tensor搬到当前 rank GPU。
- `non_blocking=True` 已在 loss helper 中使用；DataLoader 同时打开 `pin_memory=True`。
- 每个 worker 独立维护最多2个 shard 的 LRU；不要预加载1.41 GiB全量缓存。
- DDP sampler/shuffle 可以改变读取顺序，因为连接依赖稳定 `sample_id`，不依赖顺序。
- checkpoint resume 时缓存必须仍通过相同 index hash；不要在训练中修改 manifest 或 shard。
- 将 cache路径、index hash、checkpoint hash、Student prompt版本、
  `condition_loss_weight` 和 Git commit写入每个训练 run 的环境报告。

## 8. 启动训练前的硬门禁

- 训练前读取检查 PASS；
- wrapper 长度为49,046；
- 随机抽取至少一个 batch，sample ID、task、episode、frame 人工核对一致；
- `teacher.conditions` 为 `[B,N_max,2048]` BF16，mask 与 lengths 一致；
- Student CURRENT shape 与 Teacher shape 完全一致；
- condition loss 的 padding 位不影响数值；
- Teacher tensor 无梯度；
- 单 GPU 跑一个优化 step，action/condition/total loss 均 finite；
- 再做 DDP 小步数运行和断点恢复检查；
- 以上通过后才启动正式适配训练。

完整缓存生成与验收证据见 `RESULTS_FULL_SCALE.md`。缓存格式和 reader 实现在
`teacher_condition_cache/store.py`，训练 wrapper 和 loss 在
`teacher_condition_cache/training.py`。
