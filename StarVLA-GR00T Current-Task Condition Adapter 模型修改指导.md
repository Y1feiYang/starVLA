# StarVLA-GR00T Current-Task Condition Adapter 模型修改指导

## 一、任务目标

请修改当前使用的：

```text
StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1
```

在 VLM 输出 Condition 与 GR00T 动作头输入之间，增加一个轻量的 `CurrentTaskConditionAdapter`。

当前模型中不存在额外的 VLM→动作头 projector，因此真实路径应理解为：

```text
图像 + 文本
    ↓
VLM
    ↓
VLM 输出 Condition
    ↓
GR00T 动作头
```

修改后：

```text
图像 + LONG_TASK + CURRENT_TASK
                ↓
               VLM
                ↓
       VLM 输出 Condition
                ↓
只修正 CURRENT_TASK Token
CurrentTaskConditionAdapter
                ↓
视觉 Token 保持原值
CURRENT_TASK Token 使用修正值
LONG_TASK Token 保留在序列中但后续屏蔽
                ↓
           GR00T 动作头
```

本次只完成模型结构、Condition 提取接口、Mask 接口、对齐损失接口和测试。

暂时不要负责：

```text
构建 Student Prompt
定位 CURRENT_TASK Token
修改训练数据集
正式运行学生训练
```

后续 Student 输入构建完成后，会向模型传入真实的：

```text
current_task_mask
vision_mask
action_condition_mask
teacher_current_condition
teacher_current_mask
```

------

## 二、关键设计原则

### 1. Adapter 输入不是原始文本

Adapter 输入必须是：

```text
学生 VLM 输出中属于 CURRENT_TASK 正文 Token 的 Condition
```

不要把以下内容作为 Adapter 的额外输入：

```text
原始 CURRENT_TASK 字符串
任务 ID
任务 one-hot
教师 Condition
完整 LONG_TASK Condition
额外文本编码结果
```

教师 Condition 只作为训练目标，不能作为 Adapter 输入，因为推理阶段无法获得教师 Condition。

### 2. Adapter 直接工作在动作头当前接收的空间

由于没有 projector，Adapter 的隐藏维度应直接等于：

```python
vlm_condition.shape[-1]
```

不要硬编码 1024、2048 或其他维度。

必须从实际模型配置或真实 Tensor 中读取：

```python
hidden_dim = model_config.hidden_size
```

或者使用当前 VLM 输出 Condition 的隐藏维度。

修改前必须确认：

```text
VLM 输出 Condition Tensor 的变量名
Tensor shape
Tensor dtype
动作头接收该 Tensor 的具体调用位置
动作头使用的 attention mask
```

### 3. 不压缩、不重排序列

必须保持：

```python
adapted_condition.shape == original_condition.shape
```

不得把：

```text
视觉 Token + CURRENT_TASK Token
```

抽取后拼成一条新的、更短的序列。

正确做法是：

```text
保留完整 Hidden Sequence
只修改 CURRENT_TASK 对应位置的数值
通过动作头 attention mask 屏蔽其他位置
```

### 4. 保持原模型完全向后兼容

当以下任一条件成立时，模型行为必须与修改前一致：

```text
Adapter 被禁用
current_task_mask 没有提供
使用旧的 short-prompt 推理路径
```

旧 checkpoint 应可以加载，不得因为新增 Adapter 参数而失败。

------

## 三、先定位真实模型路径

在编码前，先检查仓库实际代码。

需要定位：

1. VLM 前向调用位置；
2. VLM 最终输出 Hidden State 的变量；
3. GR00T 动作头调用位置；
4. VLM Condition 通过哪个参数传入动作头；
5. 动作头 attention mask 的来源；
6. 是否存在额外 norm、reshape 或 dtype 转换；
7. Condition 是否包含视觉 Token 和文本 Token；
8. Condition 的形状是 `[B, S, D]` 还是其他排列；
9. 当前 checkpoint 的模型加载逻辑；
10. 当前 forward 的返回结构。

重点寻找类似：

```python
action_output = action_head(
    encoder_hidden_states=vlm_condition,
    encoder_attention_mask=condition_mask,
    ...
)
```

模块名和参数名必须以仓库真实代码为准，不要根据本指导文档猜测。

编码前输出一份检查结果：

```text
模型主类：
模型文件：
VLM 输出变量：
VLM Condition shape：
VLM Condition dtype：
动作头类：
动作头调用位置：
动作头 Condition 参数：
动作头 attention mask 参数：
VLM 与动作头之间是否存在任何变换：
```

已知不存在独立 projector，但仍需确认是否存在简单的：

```text
norm
dtype cast
reshape
选择某一层 Hidden State
```

Adapter 应放在动作头真正接收 Condition 之前，并与教师离线缓存的 Condition 提取空间一致。

------

## 四、新增 Adapter 模块

建议新增独立文件，例如：

```text
models/current_task_condition_adapter.py
```

实际目录根据仓库结构确定，不要破坏原模型组织方式。

第一版使用逐 Token 残差瓶颈 Adapter，不使用 Self-Attention。

推荐实现：

```python
from __future__ import annotations

import torch
from torch import nn


class CurrentTaskConditionAdapter(nn.Module):
    """Correct CURRENT_TASK token conditions before the action head.

    Input and output shapes:
        hidden_states: [batch, sequence, hidden_dim]
        current_task_mask: [batch, sequence]
        output: [batch, sequence, hidden_dim]

    Only positions selected by current_task_mask are modified.
    """

    def __init__(
        self,
        hidden_dim: int,
        bottleneck_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        if bottleneck_dim <= 0:
            raise ValueError("bottleneck_dim must be positive")

        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim

        self.norm = nn.LayerNorm(hidden_dim)

        self.down = nn.Linear(
            hidden_dim,
            bottleneck_dim,
            bias=True,
        )

        self.activation = nn.GELU()

        self.dropout = nn.Dropout(dropout)

        self.up = nn.Linear(
            bottleneck_dim,
            hidden_dim,
            bias=True,
        )

        # Adapter 初始为恒等映射。
        # 不要同时再增加初始化为 0 的 gate，否则可能造成梯度阻断。
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def compute_delta(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [B, S, D], "
                f"got {tuple(hidden_states.shape)}"
            )

        if hidden_states.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected hidden dim {self.hidden_dim}, "
                f"got {hidden_states.shape[-1]}"
            )

        delta = self.norm(hidden_states)
        delta = self.down(delta)
        delta = self.activation(delta)
        delta = self.dropout(delta)
        delta = self.up(delta)

        return delta

    def forward(
        self,
        hidden_states: torch.Tensor,
        current_task_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if current_task_mask is None:
            return hidden_states

        if current_task_mask.ndim != 2:
            raise ValueError(
                "current_task_mask must have shape [B, S], "
                f"got {tuple(current_task_mask.shape)}"
            )

        if current_task_mask.shape != hidden_states.shape[:2]:
            raise ValueError(
                "Mask and hidden sequence shapes do not match: "
                f"{tuple(current_task_mask.shape)} vs "
                f"{tuple(hidden_states.shape[:2])}"
            )

        mask = current_task_mask.to(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        ).unsqueeze(-1)

        delta = self.compute_delta(hidden_states)

        return hidden_states + mask * delta
```

这里虽然对完整序列计算了 `delta`，但只有 `current_task_mask=True` 的位置会发生变化。

这样可以避免变长 CURRENT_TASK Token 的复杂 gather/scatter，同时确保：

```text
视觉 Token 不变
LONG_TASK Token 不变
Padding Token 不变
只有 CURRENT_TASK Token 改变
```

第一版不要使用 Transformer Adapter，也不要让 Adapter 在 Token 之间进行 Self-Attention。

先验证简单逐 Token Adapter 是否足够。

------

## 五、增加模型配置

在模型配置中增加可选字段。

建议：

```yaml
current_task_adapter:
  enabled: false
  bottleneck_dim: 256
  dropout: 0.0
```

也可以根据实际配置系统使用 Python dataclass：

```python
@dataclass
class CurrentTaskAdapterConfig:
    enabled: bool = False
    bottleneck_dim: int = 256
    dropout: float = 0.0
```

`hidden_dim` 不应由配置重复指定，应从 VLM Condition 的实际隐藏维度获取。

Adapter 默认：

```text
enabled = false
```

以保证加载原 checkpoint 后，默认行为不改变。

------

## 六、在模型中初始化 Adapter

在包含 VLM 和动作头的主模型类中增加：

```python
self.current_task_adapter = CurrentTaskConditionAdapter(
    hidden_dim=vlm_hidden_dim,
    bottleneck_dim=config.current_task_adapter.bottleneck_dim,
    dropout=config.current_task_adapter.dropout,
)
```

必须确保：

```python
vlm_hidden_dim
==
vlm_condition.shape[-1]
==
action_head 接收的 encoder_hidden_states.shape[-1]
```

如果项目支持关闭 Adapter，可以采用：

```python
if config.current_task_adapter.enabled:
    self.current_task_adapter = CurrentTaskConditionAdapter(...)
else:
    self.current_task_adapter = None
```

也可以始终初始化模块，通过 forward 参数决定是否启用。

优先选择与项目现有配置方式一致的方案。

------

## 七、修改主模型 forward 接口

为主模型 forward 增加以下可选参数：

```python
current_task_mask: torch.Tensor | None = None
action_condition_mask: torch.Tensor | None = None
use_current_task_adapter: bool | None = None
return_condition_outputs: bool = False
```

含义：

```text
current_task_mask
    最终 VLM Condition 序列坐标中的 CURRENT_TASK 正文位置
    shape = [B, S]
    dtype = torch.bool

action_condition_mask
    动作头允许读取的位置
    shape = [B, S]
    dtype = torch.bool

use_current_task_adapter
    是否在本次 forward 启用 Adapter

return_condition_outputs
    是否返回 Adapter 前后 Condition，供对齐损失使用
```

注意：

```text
current_task_mask 必须使用最终 VLM Hidden Sequence 的坐标
```

不能直接使用 tokenizer 原始文本序列坐标，因为多模态展开后可能插入或替换大量视觉 Token。

Student 输入构建阶段会负责生成正确的最终序列 Mask。

------

## 八、Adapter 的插入位置

原模型逻辑假设类似：

```python
vlm_condition = run_vlm(...)

action_output = action_head(
    encoder_hidden_states=vlm_condition,
    encoder_attention_mask=original_condition_mask,
    ...
)
```

修改为：

```python
raw_vlm_condition = run_vlm(...)

adapter_enabled = (
    self.current_task_adapter is not None
    and (
        use_current_task_adapter
        if use_current_task_adapter is not None
        else self.config.current_task_adapter.enabled
    )
)

if adapter_enabled and current_task_mask is not None:
    adapted_vlm_condition = self.current_task_adapter(
        hidden_states=raw_vlm_condition,
        current_task_mask=current_task_mask,
    )
else:
    adapted_vlm_condition = raw_vlm_condition

effective_action_mask = (
    action_condition_mask
    if action_condition_mask is not None
    else original_condition_mask
)

action_output = action_head(
    encoder_hidden_states=adapted_vlm_condition,
    encoder_attention_mask=effective_action_mask,
    ...
)
```

不要修改：

```text
序列长度
Token 顺序
视觉 Token 数量
文本 Token 位置
动作头内部结构
```

Adapter 后的完整 Condition 仍然使用：

```text
[B, S, D]
```

传给动作头。

------

## 九、动作头 Mask 接口

虽然本次不构建 Student 输入，但需要提前支持目标 Mask。

未来 Student 输入会生成：

```python
action_condition_mask = (
    vision_mask
    | current_task_mask
) & valid_attention_mask
```

动作头允许读取：

```text
所有有效视觉 Token
CURRENT_TASK 正文 Token
必要时 CURRENT_TASK 结束边界 Token
```

动作头屏蔽：

```text
LONG_TASK Token
LONG_TASK 边界 Token
无关聊天模板 Token
Padding Token
```

当前模型修改只需要支持外部传入：

```python
action_condition_mask
```

不要在模型内部根据字符串重新解析 CURRENT_TASK。

如果没有传入 `action_condition_mask`，必须继续使用原模型 Mask。

不得在本次修改中硬编码：

```text
Task 1
Task 2
Task 7
Task 8
```

------

## 十、返回 Condition 中间结果

当：

```python
return_condition_outputs=True
```

模型应额外返回：

```python
{
    "raw_vlm_condition": raw_vlm_condition,
    "adapted_vlm_condition": adapted_vlm_condition,
    "current_task_mask": current_task_mask,
    "action_condition_mask": effective_action_mask,
}
```

不要默认对这些 Tensor 执行 `.detach()`。

原因：

```text
adapted_vlm_condition 后续需要计算 L_cond 并反向传播到 Adapter
```

如果担心正常推理返回内容过大，只在显式要求时返回。

建议将其放入模型原返回类型中的可选字段，而不是改变已有字段含义。

------

## 十一、实现 CURRENT_TASK Condition 打包工具

教师缓存为变长形式：

```text
teacher_current_condition: [B, T_teacher, D]
teacher_current_mask: [B, T_teacher]
```

而学生模型内部为完整序列：

```text
adapted_vlm_condition: [B, S, D]
current_task_mask: [B, S]
```

需要实现将学生 CURRENT_TASK Token 打包成 padding batch 的工具。

建议新增：

```python
def pack_masked_sequence(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack selected positions into a padded dense batch.

    Args:
        hidden_states: [B, S, D]
        mask: [B, S]

    Returns:
        packed_hidden: [B, T_max, D]
        packed_mask: [B, T_max]
    """
```

参考实现：

```python
def pack_masked_sequence(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must be [B, S, D]")

    if mask.shape != hidden_states.shape[:2]:
        raise ValueError("mask shape does not match hidden states")

    mask = mask.to(dtype=torch.bool)

    lengths = mask.sum(dim=1)

    if torch.any(lengths == 0):
        raise ValueError(
            "Each sample must contain at least one CURRENT_TASK token"
        )

    batch_size, _, hidden_dim = hidden_states.shape
    max_length = int(lengths.max().item())

    packed = hidden_states.new_zeros(
        batch_size,
        max_length,
        hidden_dim,
    )

    packed_mask = torch.zeros(
        batch_size,
        max_length,
        dtype=torch.bool,
        device=hidden_states.device,
    )

    for batch_index in range(batch_size):
        selected = hidden_states[
            batch_index,
            mask[batch_index],
        ]

        length = selected.shape[0]

        packed[batch_index, :length] = selected
        packed_mask[batch_index, :length] = True

    return packed, packed_mask
```

第一版允许使用小规模 Python batch 循环，优先保证正确性。

后续如性能成为问题，再优化为向量化实现。

------

## 十二、实现 Condition 对齐损失接口

建议新增：

```text
training/current_task_condition_loss.py
```

实现两种模式：

```text
tokenwise
pooled
```

### Tokenwise 模式

仅当以下条件成立时使用：

```text
教师和学生 CURRENT_TASK Token 数量一致
教师和学生 Token ID 完全一致
教师和学生 Condition hidden dimension 一致
```

损失推荐：

```text
归一化余弦距离
+
较小权重的 Smooth L1
```

参考：

```python
import torch
import torch.nn.functional as F


def normalize_condition(
    condition: torch.Tensor,
) -> torch.Tensor:
    return F.layer_norm(
        condition,
        condition.shape[-1:],
    )


def tokenwise_condition_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    mask: torch.Tensor,
    smooth_l1_weight: float = 0.1,
) -> torch.Tensor:
    if student.shape != teacher.shape:
        raise ValueError(
            f"Student and teacher shapes differ: "
            f"{student.shape} vs {teacher.shape}"
        )

    student_normalized = normalize_condition(student)
    teacher_normalized = normalize_condition(
        teacher.detach()
    )

    cosine_loss = 1.0 - F.cosine_similarity(
        student_normalized,
        teacher_normalized,
        dim=-1,
    )

    smooth_l1 = F.smooth_l1_loss(
        student_normalized,
        teacher_normalized,
        reduction="none",
    ).mean(dim=-1)

    mask_float = mask.to(cosine_loss.dtype)

    loss = (
        cosine_loss
        + smooth_l1_weight * smooth_l1
    )

    return (
        loss * mask_float
    ).sum() / mask_float.sum().clamp_min(1.0)
```

### Pooled 模式

如果教师和学生 Tokenization 不一致，使用 masked mean pooling：

```python
def masked_mean(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    mask_float = mask.to(
        hidden_states.dtype
    ).unsqueeze(-1)

    return (
        hidden_states * mask_float
    ).sum(dim=1) / mask_float.sum(
        dim=1
    ).clamp_min(1.0)


def pooled_condition_loss(
    student: torch.Tensor,
    student_mask: torch.Tensor,
    teacher: torch.Tensor,
    teacher_mask: torch.Tensor,
) -> torch.Tensor:
    student_pooled = masked_mean(
        student,
        student_mask,
    )

    teacher_pooled = masked_mean(
        teacher.detach(),
        teacher_mask,
    )

    student_pooled = normalize_condition(
        student_pooled
    )

    teacher_pooled = normalize_condition(
        teacher_pooled
    )

    return (
        1.0
        - F.cosine_similarity(
            student_pooled,
            teacher_pooled,
            dim=-1,
        )
    ).mean()
```

本次只实现损失模块和接口，不需要接入正式 Trainer。

------

## 十三、教师缓存空间一致性检查

离线教师缓存必须与当前学生 Adapter 所在空间一致。

由于没有 projector，需要验证：

```text
teacher_current_condition hidden dimension
==
raw_vlm_condition hidden dimension
==
adapted_vlm_condition hidden dimension
==
动作头 Condition hidden dimension
```

增加断言：

```python
assert (
    teacher_current_condition.shape[-1]
    == adapted_student_condition.shape[-1]
)
```

同时确认教师缓存提取位置是：

```text
教师 VLM 输出后
动作头接收前
```

如果之前教师缓存是在其他层提取的，不得通过增加新的线性层强行匹配维度。

应先停止并报告缓存与学生表示空间不一致。

------

## 十四、旧 checkpoint 加载兼容

新增 Adapter 后，原 checkpoint 中没有 Adapter 参数。

允许旧 checkpoint 缺失以下参数：

```text
current_task_adapter.*
```

但不能对其他缺失参数静默忽略。

推荐：

```python
missing_keys, unexpected_keys = model.load_state_dict(
    state_dict,
    strict=False,
)

invalid_missing = [
    key
    for key in missing_keys
    if not key.startswith("current_task_adapter.")
]

if invalid_missing:
    raise RuntimeError(
        f"Unexpected missing keys: {invalid_missing}"
    )

if unexpected_keys:
    raise RuntimeError(
        f"Unexpected checkpoint keys: {unexpected_keys}"
    )
```

如果项目已有专门的 checkpoint loader，应在现有 loader 中增加精确兼容规则，不要重新实现另一套加载方式。

保存学生 checkpoint 时，必须保存：

```text
Adapter 参数
Adapter 配置
Adapter enabled 状态
```

------

## 十五、参数冻结接口

增加一个辅助函数，用于后续训练阶段控制参数。

建议：

```python
def configure_adapter_only_training(model) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False

    if model.current_task_adapter is None:
        raise RuntimeError(
            "Current-task adapter is not initialized"
        )

    for parameter in model.current_task_adapter.parameters():
        parameter.requires_grad = True
```

同时提供参数统计：

```python
def report_trainable_parameters(model) -> dict:
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_ratio": trainable / max(total, 1),
    }
```

本次不要默认冻结模型。

仅提供明确的配置或函数，由后续训练脚本调用。

------

## 十六、必须增加的单元测试

### 1. 原模型回归测试

Adapter 禁用时：

```text
修改前模型输出
≈
修改后模型输出
```

使用：

```text
同一个 checkpoint
同一个 observation
同一个 short prompt
同一个随机 seed
同一个 flow timestep/noise
```

如果模型输出具有随机性，必须固定全部随机变量。

### 2. `current_task_mask=None` 测试

即使 Adapter 配置为 enabled：

```python
current_task_mask = None
```

模型输出也必须与原路径一致。

### 3. 零初始化恒等测试

Adapter 初始化后：

```python
adapted = adapter(hidden, mask)
```

应满足：

```python
torch.testing.assert_close(
    adapted,
    hidden,
)
```

因为 `up` 层零初始化。

### 4. 只有 CURRENT_TASK 位置改变

手动令 Adapter 的 `up` 权重非零后，检查：

```text
current_task_mask=True 的位置可以变化
current_task_mask=False 的位置严格保持不变
```

### 5. Shape 保持测试

```python
assert adapted.shape == hidden.shape
```

### 6. Mask 类型和范围测试

检查：

```text
current_task_mask dtype 必须为 bool 或可安全转 bool
current_task_mask shape 必须是 [B, S]
每个启用 Adapter 的样本至少有一个 True
current_task_mask 不得选中 Padding
```

当正式 Student Mask 接入后，增加：

```python
assert not torch.any(
    current_task_mask & ~valid_attention_mask
)
```

### 7. 梯度测试

冻结 VLM 和动作头，只开放 Adapter。

计算一个模拟 Condition Loss 后检查：

```text
Adapter 参数有非零梯度
VLM 参数无梯度
动作头参数无梯度
教师 Condition 无梯度
```

注意：由于 `up` 层零初始化，第一次反向时主要是 `up` 层获得梯度，`down` 层可能在第一步梯度较小或为零，这是正常现象。进行至少两个 optimizer step 后，再检查整个 Adapter 的梯度传播。

### 8. checkpoint 兼容测试

检查：

```text
原 checkpoint 可以加载
只允许缺失 Adapter 参数
保存后的新 checkpoint 可恢复 Adapter
配置可正确恢复
```

### 9. Condition 空间一致性测试

使用一个真实样本检查：

```text
教师缓存维度
学生 VLM Condition 维度
动作头输入维度
Adapter 输入输出维度
```

必须全部一致。

------

## 十七、调试日志

在 debug 模式下打印一次：

```text
raw_vlm_condition.shape
adapted_vlm_condition.shape
current_task_mask.shape
current_task_mask.sum(dim=1)
action_condition_mask.shape
action_condition_mask.sum(dim=1)
raw/current 非选中位置最大差异
raw/current 选中位置最大差异
Adapter 参数量
```

正常训练模式不要持续打印完整 Tensor。

增加可选统计：

```python
adapter_delta = (
    adapted_vlm_condition
    - raw_vlm_condition
)

current_delta_norm = masked_mean_norm(
    adapter_delta,
    current_task_mask,
)
```

后续训练时需要记录：

```text
Adapter delta norm
Teacher/Student cosine
L_cond
L_action
Adapter gradient norm
```

------

## 十八、本次不要实现的内容

本次模型修改中不要：

```text
不要构建 LONG_TASK Prompt
不要根据字符串查找 CURRENT_TASK
不要生成 current_task_mask
不要读取教师缓存
不要修改 LIBERO Dataset
不要运行正式训练
不要加入任务 ID Embedding
不要加入额外文本编码器
不要增加 VLM→动作头 projector
不要压缩视觉与文本序列
不要修改动作头内部 Cross-Attention 结构
不要默认解冻 VLM
不要为 Task 7 或 Task 8 写专用逻辑
```

模型只需要提供清晰、可测试的接口，让后续 Student 数据构建和训练代码接入。

------

## 十九、建议文件组织

根据仓库真实结构调整，建议新增或修改：

```text
models/
├── current_task_condition_adapter.py
└── 原 StarVLA-GR00T 主模型文件

training/
├── current_task_condition_loss.py
└── condition_sequence_utils.py

tests/
├── test_current_task_condition_adapter.py
├── test_model_adapter_integration.py
├── test_adapter_checkpoint_compatibility.py
└── test_condition_space_consistency.py

configs/
└── student_adapter.yaml

docs/
└── CURRENT_TASK_ADAPTER.md
```

不要复制整个模型类创建另一个版本。

应在现有模型中进行最小侵入修改。

------

## 二十、执行顺序

严格按以下顺序执行：

```text
1. 定位 VLM Condition 直接传入动作头的位置
2. 确认 Condition shape、dtype 和隐藏维度
3. 确认教师离线缓存与该空间一致
4. 实现独立残差 Adapter
5. 增加配置
6. 将 Adapter 插入 VLM 输出与动作头之间
7. 增加 current_task_mask 可选接口
8. 增加 action_condition_mask 可选接口
9. 增加 Condition 中间结果返回接口
10. 实现 pack_masked_sequence
11. 实现 tokenwise 和 pooled Condition Loss
12. 实现旧 checkpoint 精确兼容
13. 实现冻结和参数统计工具
14. 完成全部单元测试
15. 使用一个真实 short-prompt 样本进行回归验证
```

Student Prompt 和 Student Mask 构建完成之前，不进行正式 Adapter 训练。

------

## 二十一、验收标准

完成后必须满足：

```text
Adapter 直接位于 VLM Condition 与动作头之间
代码中没有新增 projector
Adapter 输入输出隐藏维度与 VLM Condition 一致
完整 Condition 序列长度和顺序不变
只有 CURRENT_TASK Token 能被 Adapter 修改
未提供 Mask 时原模型行为不变
Adapter 零初始化时原模型行为不变
动作头支持外部 action_condition_mask
模型可以返回 Adapter 前后 Condition
教师缓存与学生 Condition 维度一致
旧 checkpoint 可以安全加载
所有新增单元测试通过
```

------

## 二十二、最终汇报要求

完成后请提供：

```text
1. 修改和新增的文件
2. VLM Condition 变量名和 shape
3. VLM Condition 传入动作头的真实代码位置
4. Adapter 插入的具体代码位置
5. Adapter hidden_dim 和 bottleneck_dim
6. Adapter 参数量
7. Adapter 前后 Tensor shape
8. Adapter 禁用时的回归误差
9. 零初始化恒等测试结果
10. 只有 Mask 位置改变的测试结果
11. 教师缓存与学生 Condition 空间一致性结果
12. checkpoint 加载兼容结果
13. 全部单元测试结果
14. 后续 Student 输入需要向模型提供哪些字段
15. 当前仍存在的风险或未解决问题
```

不要只回复“模型修改完成”。必须报告真实文件、代码位置、Tensor shape 和测试数值。