# 离线提前运行教师模型并缓存 Teacher Condition：Codex 实施指导

## 一、任务目标

请在当前 StarVLA / GR00T-LIBERO 项目中，实现一套可重复、可验证、可供后续学生模型训练直接读取的教师 Condition 离线缓存系统。

当前模型：

```text
StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1
```

当前数据：

```text
LIBERO-Goal 官方 10 个短任务演示数据
```

教师模型使用冻结的原始 checkpoint，并保持原有短任务 Prompt 推理路径。

对于每一个基础训练样本，教师输入为：

```text
同一个 observation
+ 同一个 robot state（仅在模型前向确实需要时传入）
+ 原始短任务指令
```

例如：

```text
Turn on the stove.
```

教师模型前向后，需要缓存动作头实际接收之前的 CURRENT_TASK 文本 Condition。

后续学生训练时，学生输入会动态构造成：

```text
<LONG_TASK>
Task 1: ...
Task 2: ...
Task 3: ...
</LONG_TASK>

<CURRENT_TASK>
Turn on the stove.
</CURRENT_TASK>
```

但教师目标始终是对应基础样本在原始短 Prompt 下产生的 Condition。因此，同一个基础样本的教师 Condition 只需要离线计算一次。

本任务暂时不要开始正式训练。

------

## 二、核心原则

### 1. 只缓存教师 Condition

优先缓存：

```text
动作头 Cross-Attention 实际读取之前的文本 Condition
```

即：

```text
图像 + short prompt
    ↓
VLM
    ↓
可能存在的 action-condition interface / projector
    ↓
传给动作头的 encoder_hidden_states
    ↓
从中提取属于短任务正文 Token 的 Condition
```

优先缓存动作头实际接收空间中的表示，而不是默认缓存 VLM 原始 Hidden State。

如果模型存在：

```text
VLM hidden dimension = 2048
Action model hidden dimension = 1024
```

则应查明真实代码中的维度投影位置。若动作头实际接收的是 1024 维投影结果，则缓存 1024 维投影后 Condition。

不得根据配置文件猜测缓存位置，必须从模型真实前向调用路径中确认。

### 2. 不缓存以下内容

不要缓存：

```text
教师最终动作 Chunk
教师 Flow Matching velocity
教师随机 timestep 对应输出
教师 noisy action 输出
学生 LONG_TASK
学生 Condition
随机图像增强结果
```

Flow Matching 教师输出依赖训练 step 中随机采样的：

```text
timestep
noise
noisy action
```

如果后续需要动作输出蒸馏，教师动作输出应在线计算，并与学生共享完全相同的随机变量。

### 3. 教师完全冻结

教师模型必须：

```python
teacher.eval()
teacher.requires_grad_(False)
```

所有教师前向都必须运行在：

```python
torch.inference_mode()
```

或：

```python
torch.no_grad()
```

优先使用 `torch.inference_mode()`。

教师不得进入 optimizer，不得产生梯度，不得被训练代码意外修改。

### 4. 图像预处理必须确定

离线缓存阶段必须关闭随机图像增强，包括但不限于：

```text
随机裁剪
随机缩放
随机颜色增强
随机视角丢弃
随机翻转
随机噪声
```

教师缓存和之后学生训练读取的同一个 `sample_id`，必须对应完全一致的原始 observation 和确定性图像预处理。

如果项目目前的数据预处理包含随机增强，请为缓存模式添加独立配置，例如：

```yaml
teacher_cache:
  deterministic_image_transform: true
  random_crop: false
  color_jitter: false
  random_resize: false
```

不要直接破坏原有训练配置。

------

## 三、第一步：先检查项目，不要直接编码

请先阅读并定位以下内容：

1. 当前 StarVLA 模型加载入口；
2. `QwenGR00T` 或对应模型类的 `forward()`；
3. VLM 输出如何传给动作模型；
4. action-condition projector 或 interface；
5. 动作头 Cross-Attention 的调用位置；
6. 正常 LIBERO short-prompt 推理使用的 processor；
7. chat template 或 CoT prompt；
8. 图像预处理逻辑；
9. LIBERO 数据集的采样单位；
10. 当前动作 Chunk 构造方式；
11. 当前模型 checkpoint 加载方式；
12. 当前项目是否已经有 feature extraction、hook 或 debug forward 接口。

在正式修改前，输出一份简短检查报告，至少包含：

```text
模型主类路径：
模型 forward 路径：
VLM 输出 Tensor 名称和形状：
动作头输入 Tensor 名称和形状：
VLM 到动作头之间是否存在 projector：
动作头实际使用的 encoder_hidden_states：
动作头实际使用的 encoder_attention_mask：
short prompt 的真实模板：
图像预处理是否包含随机操作：
数据集一个 index 对应一帧、一个 chunk 还是一条轨迹：
```

不要假设模块名称。必须以仓库实际代码为准。

------

## 四、第二步：建立固定基础样本索引

需要为 LIBERO-Goal 10 个任务建立统一、稳定的基础样本索引。

建议新增：

```text
experiments/long_task_current_condition_generalization/
└── data/
    └── build_sample_index.py
```

每一个基础样本必须唯一对应：

```text
一个 task
一个 trajectory / episode
一个 frame
一个确定的 observation
一个 robot state
一个专家 action chunk
```

推荐数据结构：

```python
{
    "sample_id": "goal07_demo003_frame00128",
    "task_id": 7,
    "task_name": "turn_on_the_stove",
    "task_text": "Turn on the stove.",
    "trajectory_id": "demo003",
    "frame_index": 128,
    "dataset_index": 15672,
}
```

`sample_id` 必须稳定、唯一、可复现。

推荐生成方式：

```python
sample_id = (
    f"goal{task_id:02d}_"
    f"demo{demo_id:03d}_"
    f"frame{frame_index:05d}"
)
```

不得使用 Python 内置 `hash()` 直接生成持久化 ID，因为不同进程和环境可能不一致。

基础索引中应包含：

```text
sample_id
task_id
task_name
task_text
trajectory_id
frame_index
dataset_index 或可以重新定位样本的信息
```

如果训练样本要求完整未来动作 Chunk，则需要排除轨迹尾部不能构造有效动作 Chunk 的帧，保证缓存索引与后续训练索引完全一致。

输出：

```text
sample_index.jsonl
sample_index_metadata.json
```

其中 metadata 至少包含：

```json
{
  "num_samples": 0,
  "num_tasks": 10,
  "samples_per_task": {},
  "dataset_root": "...",
  "dataset_version": "...",
  "action_horizon": 0,
  "created_at": "..."
}
```

同时检查：

```python
assert len(sample_ids) == len(set(sample_ids))
```

------

## 五、第三步：恢复教师原始 short-prompt 路径

教师输入不能使用结构化 LONG_TASK Prompt。

教师必须使用模型原本执行单个 LIBERO 任务时的真实输入路径。

例如任务文本：

```text
Turn on the stove.
```

但必须确认 processor 是否实际包装成：

```text
system prompt
chat template
CoT prompt
image placeholder
user message
assistant generation prompt
```

不要自己新写一套简化 tokenizer 调用。

缓存脚本必须复用原模型已经验证有效的：

```text
processor
chat template
image processor
tokenizer
short-task prompt builder
```

如果 checkpoint 配置中存在类似：

```text
Your task is {instruction}. To identify the key objects for your task.
```

需要确认正常推理时是否实际启用。

最终要求：

```text
教师缓存模式的输入
=
当前 short-prompt 基线评估模式的输入
```

除了停止在动作头前提取 Condition 外，不得改变原始输入语义。

------

## 六、第四步：实现统一的 Condition 提取接口

不要长期依赖临时 forward hook。

请在不破坏原始 `forward()` 行为的前提下，实现一个明确的教师 Condition 提取接口。

推荐形式：

```python
@torch.inference_mode()
def extract_action_condition(
    self,
    batch,
    prompt_mode: str = "short",
    return_token_metadata: bool = True,
):
    ...
    return {
        "full_condition": full_condition,
        "condition_attention_mask": condition_attention_mask,
        "input_ids": input_ids,
        "token_metadata": token_metadata,
    }
```

也可以使用独立 helper，但必须与正式模型 forward 复用同一内部函数，避免复制两套前向逻辑。

推荐重构方式：

```python
def encode_action_condition(...):
    # VLM 和 projector 的公共路径
    return condition, condition_mask, metadata

def forward(...):
    condition, condition_mask, metadata = self.encode_action_condition(...)
    return self.action_model(
        encoder_hidden_states=condition,
        encoder_attention_mask=condition_mask,
        ...
    )

def extract_action_condition(...):
    return self.encode_action_condition(...)
```

禁止出现：

```text
正常 forward 使用路径 A
缓存脚本重新实现路径 B
```

因为两条路径容易产生模板、Mask、dtype、projector 或位置编码差异。

------

## 七、第五步：确认 Condition 的真实提取位置

请追踪动作模型调用，例如寻找类似代码：

```python
action_output = self.action_model(
    encoder_hidden_states=condition,
    encoder_attention_mask=condition_mask,
    ...
)
```

优先缓存这里的 `condition`。

必须在报告和 metadata 中明确：

```text
Condition 来源模块
Condition 所在层
是否经过 projector
Condition shape
Condition dtype
Condition 是否包含视觉 Token
Condition 是否包含文本 Token
Condition 是否已经融合 robot state
Condition 是否已经融合 noisy action
```

正确缓存位置应满足：

```text
已经完成 VLM 编码
可能已经完成 action-condition projector
尚未进入动作头 Cross-Attention
尚未与 Flow timestep/noisy action 产生随机耦合
```

如果动作头的输入序列同时包含视觉和文本 Token，可以先取得完整 `full_condition`，再利用 Token metadata 提取任务正文 Token。

不要缓存动作头内部经过 Cross-Attention 后的结果。

------

## 八、第六步：准确定位教师任务正文 Token

教师 short prompt 中没有 `<CURRENT_TASK>` 标签，因此需要准确识别任务正文对应的 Token。

任务正文例如：

```text
Turn on the stove.
```

不要直接假设：

```text
最后 N 个 Token 就是任务文本
```

因为完整输入可能包含：

```text
chat template
换行
特殊结束符
assistant generation prompt
CoT 后缀
```

优先实现方案：

1. 获取 processor 渲染后的完整文本；
2. 记录原始 `task_text` 在完整文本中的字符区间；
3. tokenizer 使用 `return_offsets_mapping=True`；
4. 将与任务字符区间有重叠的 Token 标记为任务正文 Token；
5. 将文本 Token 位置映射到最终 Condition 序列位置。

示例：

```python
def build_text_span_mask(
    rendered_text: str,
    task_text: str,
    offsets: list[tuple[int, int]],
) -> torch.Tensor:
    start = rendered_text.rfind(task_text)
    if start < 0:
        raise ValueError(
            f"Task text not found in rendered prompt: {task_text}"
        )

    end = start + len(task_text)

    token_mask = [
        token_start < end and token_end > start
        for token_start, token_end in offsets
    ]

    return torch.tensor(token_mask, dtype=torch.bool)
```

注意：多模态模型的最终序列中可能插入大量视觉 Token，因此 tokenizer 文本位置不一定等于最终 Hidden Sequence 位置。必须使用模型 processor 或序列构造过程中的真实 metadata 完成映射。

如果仓库已经生成了：

```text
token_type_ids
modality mask
image token mask
language token positions
```

应优先复用。

如果 offset mapping 在当前 tokenizer 中不可用，则应在 Prompt 构造阶段显式记录任务正文对应的 Token ID 区间。

只有在前两种方式无法实现时，才使用 Token 子序列匹配。

------

## 九、边界 Token 的处理

教师缓存的第一版只缓存：

```text
短任务正文 Token
```

例如：

```text
Turn
on
the
stove
.
```

不要默认将以下 Token 放入正文 Condition：

```text
system prompt Token
user role Token
assistant role Token
image placeholder Token
padding Token
CoT 固定模板 Token
结束边界 Token
```

如果任务正文前存在 tokenizer 合并出来的前导空格 Token，需要根据 tokenizer 实际结果处理，不能人工删除导致教师、学生 Token 不一致。

缓存时同时保存：

```text
teacher_current_token_ids
teacher_current_condition
```

后续学生训练前，再检查教师和学生的 CURRENT_TASK 正文 Token ID 是否一致。

------

## 十、缓存文件格式

不要为每一个样本单独创建一个 `.pt` 文件。

大量小文件会导致：

```text
文件系统开销大
训练读取慢
元数据管理困难
难以检查完整性
```

建议采用分 shard 存储。

推荐目录：

```text
experiments/long_task_current_condition_generalization/
├── configs/
│   └── teacher_cache.yaml
├── data/
│   ├── build_sample_index.py
│   ├── cache_teacher_condition.py
│   ├── teacher_condition_dataset.py
│   └── teacher_condition_store.py
├── tests/
│   ├── test_teacher_cache_index.py
│   ├── test_teacher_condition_extraction.py
│   └── test_teacher_cache_reproducibility.py
└── outputs/
    └── teacher_condition_cache/
        ├── metadata.json
        ├── manifest.jsonl
        ├── shard_00000.pt
        ├── shard_00001.pt
        └── ...
```

每个 shard 建议包含 1000～5000 个样本，可通过配置控制。

单条缓存记录建议为：

```python
{
    "sample_id": str,
    "task_id": int,
    "teacher_current_token_ids": torch.Tensor,      # [N_current]
    "teacher_current_condition": torch.Tensor,      # [N_current, D]
    "teacher_current_mask": torch.Tensor,           # [N_current]
}
```

如果后续分析需要，也可以附加：

```python
{
    "trajectory_id": str,
    "frame_index": int,
    "num_current_tokens": int,
    "condition_dim": int,
}
```

不要在每条记录中重复保存大段配置。统一配置写入 `metadata.json`。

------

## 十一、metadata 必须保存的内容

`metadata.json` 至少包括：

```json
{
  "model_name": "StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1",
  "checkpoint_path": "...",
  "checkpoint_sha256": "...",
  "processor_path": "...",
  "processor_config_hash": "...",
  "tokenizer_config_hash": "...",
  "image_transform_hash": "...",
  "prompt_mode": "original_short_prompt",
  "condition_source_module": "...",
  "condition_layer": "...",
  "condition_space": "pre_action_cross_attention",
  "condition_projected": true,
  "condition_dim": 1024,
  "storage_dtype": "bfloat16",
  "compute_dtype": "bfloat16",
  "num_samples": 0,
  "num_shards": 0,
  "samples_per_task": {},
  "dataset_version": "...",
  "sample_index_hash": "...",
  "created_at": "...",
  "code_git_commit": "..."
}
```

必须实现 checkpoint SHA256 计算。

必须实现 sample index 文件 hash。

加载缓存时，如果以下任一项不匹配，应默认报错而不是静默继续：

```text
checkpoint hash
sample index hash
processor hash
Condition dimension
Condition extraction location
```

可以提供显式参数：

```text
--allow-cache-mismatch
```

但默认必须严格检查。

------

## 十二、缓存主脚本

建议新增：

```text
data/cache_teacher_condition.py
```

命令行形式：

```bash
python experiments/long_task_current_condition_generalization/data/cache_teacher_condition.py \
  --config experiments/long_task_current_condition_generalization/configs/teacher_cache.yaml
```

配置示例：

```yaml
model:
  checkpoint_path: /path/to/checkpoint
  model_name: StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1
  dtype: bfloat16
  device: cuda

dataset:
  dataset_root: /path/to/LIBERO
  sample_index_path: /path/to/sample_index.jsonl
  split: train
  deterministic_transform: true

cache:
  output_dir: /path/to/teacher_condition_cache
  batch_size: 8
  num_workers: 4
  samples_per_shard: 2048
  storage_dtype: bfloat16
  resume: true
  overwrite: false

extraction:
  prompt_mode: original_short_prompt
  condition_space: pre_action_cross_attention
  cache_current_text_only: true
  save_token_ids: true
```

脚本主流程：

```python
def main():
    config = load_config()

    sample_index = load_and_validate_sample_index(
        config.dataset.sample_index_path
    )

    teacher, processor = load_teacher_model(config)

    freeze_teacher(teacher)

    dataset = build_teacher_cache_dataset(
        sample_index=sample_index,
        processor=processor,
        deterministic_transform=True,
    )

    extractor = TeacherConditionExtractor(
        model=teacher,
        processor=processor,
        config=config.extraction,
    )

    writer = ShardedTeacherCacheWriter(
        output_dir=config.cache.output_dir,
        samples_per_shard=config.cache.samples_per_shard,
        storage_dtype=config.cache.storage_dtype,
    )

    for batch in dataloader:
        result = extractor.extract(batch)

        validate_extracted_batch(result)

        writer.add_batch(result)

    writer.finalize()
    validate_complete_cache()
```

------

## 十三、前向计算要求

教师前向必须使用：

```python
teacher.eval()

with torch.inference_mode():
    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=use_amp,
    ):
        outputs = teacher.extract_action_condition(...)
```

需要根据模型实际兼容情况决定：

```text
BF16
FP16
FP32
```

存储建议优先：

```text
BF16
```

但验证数值时统一转换为 FP32：

```python
cached.float()
recomputed.float()
```

脚本必须支持 batch 前向。

禁止每个样本单独调用模型，除非 processor 或模型结构无法 batch。

需要正确处理变长文本 Token，通过 mask 提取每个样本的 CURRENT_TASK Condition。

------

## 十四、参考伪代码

请根据项目真实接口改写，不要原样硬套模块名称。

```python
@torch.inference_mode()
def cache_teacher_conditions(
    teacher,
    dataloader,
    writer,
    device,
    amp_dtype=torch.bfloat16,
):
    teacher.eval()
    teacher.requires_grad_(False)

    for batch in dataloader:
        metadata = {
            "sample_id": batch.pop("sample_id"),
            "task_id": batch.pop("task_id"),
            "task_text": batch.pop("task_text"),
            "trajectory_id": batch.pop("trajectory_id"),
            "frame_index": batch.pop("frame_index"),
        }

        batch = move_batch_to_device(batch, device)

        with torch.autocast(
            device_type="cuda",
            dtype=amp_dtype,
            enabled=device.type == "cuda",
        ):
            outputs = teacher.extract_action_condition(
                batch=batch,
                prompt_mode="original_short_prompt",
                return_token_metadata=True,
            )

        full_condition = outputs["full_condition"]
        input_ids = outputs["input_ids"]
        current_task_mask = outputs["current_task_condition_mask"]

        records = []

        for i, sample_id in enumerate(metadata["sample_id"]):
            condition_i = full_condition[i][current_task_mask[i]]
            token_ids_i = input_ids[i][
                outputs["current_task_text_token_mask"][i]
            ]

            if condition_i.ndim != 2:
                raise RuntimeError(
                    f"{sample_id}: unexpected condition shape "
                    f"{condition_i.shape}"
                )

            if condition_i.shape[0] == 0:
                raise RuntimeError(
                    f"{sample_id}: no current-task condition token"
                )

            records.append({
                "sample_id": sample_id,
                "task_id": int(metadata["task_id"][i]),
                "teacher_current_token_ids": (
                    token_ids_i.detach()
                    .cpu()
                    .to(torch.int32)
                ),
                "teacher_current_condition": (
                    condition_i.detach()
                    .cpu()
                    .to(torch.bfloat16)
                ),
                "teacher_current_mask": torch.ones(
                    condition_i.shape[0],
                    dtype=torch.bool,
                ),
            })

        writer.add(records)
```

注意：文本 Token mask 和 Condition 序列 mask 可能不是同一个坐标系，尤其是在视觉 Token 被插入最终多模态序列时。必须实现正确映射。

------

## 十五、支持断点续跑

缓存数据量可能较大，脚本必须支持断点续跑。

要求：

1. 每完成一个 shard，原子性写入；
2. 先写临时文件，再 rename；
3. 已完成 shard 不重复计算；
4. manifest 中记录每个 sample 所属 shard；
5. 恢复运行时检查已有 sample ID；
6. 不得出现同一个 sample ID 被写入两个 shard；
7. 最终完成后生成 `_SUCCESS` 标志文件。

示例：

```text
shard_00000.pt.tmp
    ↓ 保存完成
shard_00000.pt
```

manifest 每行：

```json
{
  "sample_id": "goal07_demo003_frame00128",
  "task_id": 7,
  "shard_id": 12,
  "offset": 304,
  "num_current_tokens": 6,
  "condition_dim": 1024
}
```

如果输出目录已存在且 metadata 不匹配，应停止运行。

不得静默覆盖旧缓存。

------

## 十六、实现缓存读取器

后续学生训练需要按 `sample_id` 读取，因此请同时实现：

```text
teacher_condition_store.py
```

建议接口：

```python
class TeacherConditionStore:
    def __init__(
        self,
        cache_dir: str,
        expected_checkpoint_sha: str | None = None,
        expected_sample_index_hash: str | None = None,
        max_open_shards: int = 4,
    ):
        ...

    def __contains__(self, sample_id: str) -> bool:
        ...

    def get(self, sample_id: str) -> dict:
        ...

    def get_batch(self, sample_ids: list[str]) -> list[dict]:
        ...
```

读取器要求：

```text
加载 manifest 建立 sample_id → shard/offset 映射
使用有限大小 LRU shard cache
避免每次样本读取都重新加载 shard
默认只在 CPU 保存教师缓存
由训练 Collator 再进行 padding
```

不要在 Dataset 初始化时把全部 Condition 一次性加载到内存。

------

## 十七、变长 Condition 的 Batch Padding

不同任务的 Token 数可能不同，训练 Collator 需要支持：

```text
teacher_current_condition:
[B, max_teacher_tokens, D]

teacher_current_mask:
[B, max_teacher_tokens]

teacher_current_token_ids:
[B, max_teacher_tokens]
```

padding 示例：

```python
def pad_teacher_conditions(records):
    max_len = max(
        item["teacher_current_condition"].shape[0]
        for item in records
    )

    dim = records[0]["teacher_current_condition"].shape[1]
    batch_size = len(records)

    conditions = torch.zeros(
        batch_size,
        max_len,
        dim,
        dtype=records[0]["teacher_current_condition"].dtype,
    )

    masks = torch.zeros(
        batch_size,
        max_len,
        dtype=torch.bool,
    )

    token_ids = torch.full(
        (batch_size, max_len),
        fill_value=-1,
        dtype=torch.int32,
    )

    for i, item in enumerate(records):
        length = item["teacher_current_condition"].shape[0]

        conditions[i, :length] = item[
            "teacher_current_condition"
        ]
        masks[i, :length] = True
        token_ids[i, :length] = item[
            "teacher_current_token_ids"
        ]

    return {
        "teacher_current_condition": conditions,
        "teacher_current_mask": masks,
        "teacher_current_token_ids": token_ids,
    }
```

此阶段只实现读取和 padding，不必开始 Condition Loss 训练。

------

## 十八、必须实现的验证脚本

新增：

```text
scripts/validate_teacher_condition_cache.py
```

至少完成以下检查。

### 1. 样本覆盖检查

```python
assert set(cache_sample_ids) == set(index_sample_ids)
assert len(cache_sample_ids) == len(index_sample_ids)
```

检查：

```text
无缺失
无重复
无多余样本
```

### 2. Task 分布检查

输出：

```text
每个 task 的基础样本数
每个 task 的缓存样本数
两者是否一致
```

### 3. Token 解码检查

每个任务随机抽取至少 10 个样本：

```python
decoded = tokenizer.decode(
    teacher_current_token_ids,
    skip_special_tokens=False,
)
```

打印：

```text
sample_id
task_text
token_ids
decoded text
num tokens
condition shape
```

确认提取的是任务正文，不是：

```text
system prompt
固定模板
assistant 标记
padding
视觉 Token
```

### 4. 重复前向一致性

随机抽取至少 100 个样本，重新运行教师模型。

计算：

```python
difference = (
    cached_condition.float()
    - recomputed_condition.float()
).abs()

max_abs = difference.max()
mean_abs = difference.mean()
```

同时计算 cosine：

```python
cosine = F.cosine_similarity(
    cached_condition.float(),
    recomputed_condition.float(),
    dim=-1,
).mean()
```

输出整体统计：

```text
max_abs
mean_abs
mean cosine
min cosine
```

根据实际计算 dtype 设置合理阈值。

如果使用完全确定的 FP32 路径，应接近严格一致。

如果使用 BF16，应允许低精度误差，但不能出现明显差异。

### 5. Condition shape 检查

要求所有样本：

```python
condition.ndim == 2
condition.shape[0] > 0
condition.shape[1] == metadata["condition_dim"]
torch.isfinite(condition).all()
```

### 6. 教师冻结检查

测试：

```python
assert all(
    not parameter.requires_grad
    for parameter in teacher.parameters()
)
```

执行一次提取后：

```python
assert all(
    parameter.grad is None
    for parameter in teacher.parameters()
)
```

### 7. 确定性预处理检查

对同一样本重复调用 Dataset 和 processor，检查：

```text
pixel_values 是否一致
input_ids 是否一致
attention_mask 是否一致
提取出的 Condition 是否一致
```

如果不一致，查找并关闭随机操作。

------

## 十九、视觉 Token 数值诊断

虽然当前主要缓存文本 CURRENT_TASK Condition，但需要为后续验证增加视觉 Token 诊断接口。

随机选择同一 observation，分别构造：

```text
教师：short prompt
学生：LONG_TASK + CURRENT_TASK
```

在 image-first 因果排列下，比较教师与学生视觉 Token：

```python
max_abs = (
    vision_teacher.float()
    - vision_student.float()
).abs().max()

mean_abs = (
    vision_teacher.float()
    - vision_student.float()
).abs().mean()
```

此处只实现诊断脚本，不把视觉 Token 默认加入缓存目标。

输出结果用于判断：

```text
视觉 Token 是否基本不受后置文本影响
```

如果视觉 Token 差异接近浮点误差，后续 Condition Loss 只对齐 CURRENT_TASK 文本 Condition。

------

## 二十、教师和学生 Token 一致性诊断

虽然本任务不开始学生训练，但需要提供一个诊断工具，用于比较：

```text
教师 short prompt 中的任务正文 Token
学生 CURRENT_TASK block 中的正文 Token
```

输入同一任务文本，输出：

```text
teacher_current_token_ids
student_current_token_ids
teacher decoded text
student decoded text
长度是否一致
Token ID 是否逐项一致
```

如果完全一致，后续可以考虑逐 Token Condition 对齐。

如果不一致，后续训练应采用：

```text
masked mean pooling
固定 pooling projector
```

不要在缓存阶段强行修改 Token。

------

## 二十一、单元测试要求

请至少增加以下测试。

### `test_teacher_cache_index.py`

测试：

```text
sample_id 唯一
固定输入生成固定 sample_id
10 个任务均存在
索引重新生成结果一致
尾部无效动作 Chunk 被正确过滤
```

### `test_teacher_condition_extraction.py`

测试：

```text
Condition 提取接口不调用动作采样
Condition shape 正确
CURRENT_TASK mask 非空
任务 Token 可解码回原文本
教师参数全部冻结
前向后教师无梯度
```

### `test_teacher_cache_reproducibility.py`

测试：

```text
同一样本重复运行结果一致
相同 checkpoint 和 processor 可加载缓存
错误 checkpoint hash 被拒绝
错误 sample index hash 被拒绝
```

### `test_teacher_cache_store.py`

测试：

```text
按 sample_id 可正确读取
batch 读取结果顺序正确
LRU shard cache 工作正常
不存在 sample_id 时明确报错
padding mask 正确
```

------

## 二十二、日志与进度输出

缓存脚本运行时输出：

```text
已处理样本数
总样本数
当前 task
当前 shard
平均 Token 数
Condition dimension
GPU memory
缓存写入速度
预计磁盘占用
```

日志中不要打印完整图像或完整大 Tensor。

每隔固定步数打印：

```text
sample_id
task_id
task_text
current token count
condition shape
```

运行结束输出：

```text
缓存样本总数
每个任务样本数
shard 数量
缓存总磁盘占用
失败样本数量
重复样本数量
验证是否通过
```

如果存在失败样本，不得生成 `_SUCCESS`。

------

## 二十三、磁盘空间估算

缓存开始前，根据前若干样本估算磁盘占用。

假设：

```text
样本数 = N
平均任务 Token 数 = T
Condition dimension = D
BF16 每个元素 = 2 bytes
```

则核心 Condition 大小约为：

```text
N × T × D × 2 bytes
```

加上 Token ID、索引和序列化开销后，预留至少 1.3～1.5 倍空间。

脚本应在正式运行前打印估算结果。

如果剩余磁盘空间不足，应停止而不是运行到一半失败。

------

## 二十四、代码质量要求

1. 不要修改原模型正常推理结果；
2. 不要删除或覆盖原训练代码；
3. 新功能使用独立目录和配置；
4. 公共前向逻辑尽量复用；
5. 关键 Tensor 添加 shape 注释；
6. 所有 Mask 明确 dtype 为 `torch.bool`；
7. 所有持久化 ID 必须稳定；
8. 所有缓存文件写入必须支持异常恢复；
9. 所有配置必须记录到 metadata；
10. 不要将本地绝对路径硬编码进 Python；
11. 使用配置文件或命令行参数；
12. 代码应支持单 GPU；
13. 可选支持多 GPU 数据并行缓存，但不是第一优先级；
14. 第一版优先保证正确性和可验证性。

------

## 二十五、禁止事项

不要执行以下行为：

```text
不要开始训练学生模型
不要实现 Task 8→Task 7 专用缓存
不要在缓存 Prompt 中生成 LONG_TASK
不要缓存最终教师动作作为固定监督
不要启用随机图像增强
不要猜测 Condition 提取层
不要只缓存 pooled 单向量而丢失 Token 级表示
不要压缩或重排原始模型 Hidden Sequence
不要把所有样本一次性加载到内存
不要给每个样本保存一个独立文件
不要覆盖原有 V1 实验目录
不要静默使用不匹配的旧缓存
```

第一版应保留 Token 级 Condition：

```text
[N_current, D]
```

后续训练是否使用逐 Token 对齐或 pooling 对齐，由 Token 一致性诊断结果决定。

------

## 二十六、最终应交付的文件

完成后至少提供：

```text
1. 项目代码检查报告
2. build_sample_index.py
3. cache_teacher_condition.py
4. teacher_condition_store.py
5. teacher cache Dataset / Collator
6. teacher_cache.yaml
7. validate_teacher_condition_cache.py
8. visual_token_invariance_check.py
9. teacher_student_token_alignment_check.py
10. 对应单元测试
11. README_teacher_cache.md
12. 一份小规模缓存验证结果
```

README 必须包含：

```text
如何建立 sample index
如何运行小规模缓存
如何运行完整缓存
如何断点续跑
如何验证缓存
如何在后续训练中按 sample_id 读取
缓存的 Tensor 是从模型哪个位置提取的
Condition 的维度和 dtype
```

------

## 二十七、执行顺序

请严格按以下顺序完成：

```text
第一步：检查模型真实 forward 和 processor
第二步：报告动作头真实 Condition 输入位置
第三步：建立固定基础样本索引
第四步：实现确定性教师缓存 Dataset
第五步：实现公共 Condition 编码接口
第六步：实现任务正文 Token 定位和序列位置映射
第七步：先缓存少量样本
第八步：进行人工 Token 解码检查
第九步：进行重复前向数值一致性检查
第十步：实现 shard writer 和断点续跑
第十一步：实现完整缓存
第十二步：实现读取器和 padding
第十三步：完成全部单元测试和验证脚本
```

在少量样本验证通过之前，不要直接运行全部数据。

------

## 二十八、小规模验收标准

先对每个 LIBERO-Goal 任务抽取少量样本，例如每个任务 10～20 个。

小规模验收必须满足：

```text
10 个任务均成功提取
每个 sample_id 唯一
教师任务 Token 可正确解码
Condition shape 稳定
Condition 中无 NaN 和 Inf
同一样本重复提取数值一致
教师模型无梯度
图像预处理确定
缓存可以按 sample_id 正确读取
缓存 metadata 完整
```

只有全部通过后，才允许运行完整缓存。

------

## 二十九、完整缓存验收标准

完整缓存完成后必须满足：

```text
缓存 sample_id 集合与基础样本索引完全一致
没有样本缺失
没有样本重复
每个任务缓存数量与基础索引一致
所有 Condition dimension 一致
所有 Condition 数值有限
checkpoint hash 正确
processor hash 正确
sample index hash 正确
随机抽样重算一致
所有单元测试通过
存在 _SUCCESS 文件
```

------

## 三十、最终汇报格式

完成后请汇报：

```text
1. 修改了哪些文件
2. Condition 实际从哪个模块、哪一行附近提取
3. Condition 是否经过 projector
4. Condition 维度
5. 教师完整 Prompt 模板
6. 任务正文 Token 如何定位
7. 最终多模态序列位置如何映射
8. 图像预处理是否完全确定
9. 基础样本总数和每个任务数量
10. 缓存 shard 数量和磁盘占用
11. 重复前向误差统计
12. Token 解码检查结果
13. 单元测试结果
14. 后续学生训练应如何读取缓存
15. 当前仍存在的风险或未确定问题
```

不要只回复“已经完成”。必须提供真实代码位置、Tensor shape、验证数据和测试结果。