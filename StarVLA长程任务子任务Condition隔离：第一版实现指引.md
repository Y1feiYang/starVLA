# StarVLA长程任务子任务Condition隔离：第一版实现指引

## 1. 实现目标

使用StarVLA checkpoint：

```text
StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1
```

在LIBERO-Goal中首先验证以下组合任务：

```text
Task 8: put_the_bowl_on_the_plate
然后
Task 7: turn_on_the_stove
```

本阶段假设：

1. Task 8和Task 7已经人工划分；
2. 当前正在执行哪个子任务由外部Oracle直接提供；
3. 暂时不训练模型自动判断子任务完成；
4. 暂时不训练模型自动生成下一子任务；
5. 不增加新的特殊Token；
6. 不增加额外VLM或规划器；
7. 推理时仍然是一个StarVLA模型的一次前向传播。

本阶段要验证的核心问题是：

> 当完整长程任务作为上下文输入VLM时，只把视觉Token和经过LONG_TASK更新后的CURRENT_TASK Token提供给动作头，是否能够减少动作头直接受到其他子任务文本的干扰。

StarVLA中的`QwenGR00T`框架由Qwen2.5-VL和GR00T风格动作头组成。当前实现会取得Qwen2.5-VL最后一层隐藏状态，并将完整隐藏序列和原始Attention Mask直接传给动作模型。也就是说，默认动作头能够Cross-Attend到图像Token、完整任务文本Token以及其他聊天模板Token。

本方案将其修改为：

# [ C_{\mathrm{action}}

[
H_{\mathrm{vision}},
H_{\mathrm{current-task}}
]
]

并从动作头Condition中删除：

[
H_{\mathrm{long-task}}
]

------

## 2. 输入格式

第一阶段固定使用以下格式：

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
Put the bowl on the plate.
</CURRENT_TASK>
```

完成Task 8后，不重置环境，只更新CURRENT_TASK：

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
Turn on the stove.
</CURRENT_TASK>
```

完整任务始终不变，只有`CURRENT_TASK`随执行阶段改变。

Qwen2.5-VL包装器构造多模态消息时，图像内容位于文本指令之前，因此在标准因果注意力下，图像位置不能读取后置的LONG_TASK文本；后面的CURRENT_TASK Token则可以读取前面的图像和LONG_TASK。

因此第一版的信息路径为：

```text
图像 → LONG_TASK → CURRENT_TASK → 动作头
```

但动作头只能直接读取：

```text
图像Token + CURRENT_TASK Token
```

不能直接读取：

```text
LONG_TASK Token
```

LONG_TASK如果影响动作，只能经过：

```text
LONG_TASK → CURRENT_TASK → 动作头
```

这一信息瓶颈进入动作执行。

------

## 3. 不新增特殊Token

本版本不要调用：

```python
tokenizer.add_special_tokens(...)
model.resize_token_embeddings(...)
```

`<LONG_TASK>`和`<CURRENT_TASK>`只是Prompt中的普通字符串边界标记，可能分别被Tokenizer拆成多个已有Token。

因此，不能使用：

```python
input_ids == current_task_token_id
```

来寻找区间，而要使用**Token子序列匹配**定位：

```text
<CURRENT_TASK>
```

和：

```text
</CURRENT_TASK>
```

对应的Token序列。

这样有三个好处：

1. 不改变Tokenizer词表；
2. 不创建随机初始化的Embedding；
3. checkpoint可以原样加载，不产生Embedding尺寸不匹配。

------

## 4. 主要修改位置

优先检查并修改：

```text
starVLA/model/framework/VLM4A/QwenGR00T.py
```

需要同时修改两个路径：

```python
forward(...)
```

用于训练。

```python
predict_action(...)
```

用于推理。

当前代码逻辑大致是：

```python
qwen_outputs = qwen_model(...)
last_hidden = qwen_outputs.hidden_states[-1]

action_model(
    vl_embs=last_hidden,
    encoder_attention_mask=attention_mask,
    ...
)
```

修改为：

```python
last_hidden = qwen_outputs.hidden_states[-1]

routed_hidden, routed_mask = route_action_condition(
    input_ids=input_ids,
    hidden_states=last_hidden,
    attention_mask=attention_mask,
)

action_model(
    vl_embs=routed_hidden,
    encoder_attention_mask=routed_mask,
    ...
)
```

StarVLA的动作头接口本身接收可变长度`vl_embs`和对应的`encoder_attention_mask`，因此可以将筛选后的Condition重新Padding后传入，而不必修改动作头主体。

------

## 5. Condition路由规则

对于每个样本，最终保留两类位置：

### 5.1 视觉Token

使用Qwen2.5-VL配置中的图像Token ID定位视觉位置。

优先读取：

```python
model.config.image_token_id
```

若当前包装层没有直接暴露，则从底层Qwen2.5-VL配置或Tokenizer的现有图像占位Token中获取。

不要在代码中无条件硬编码某一个数字。允许使用已有常量作为fallback，但启动时必须打印并验证最终解析出的Token ID。

生成：

```python
vision_mask: [batch_size, seq_len]
```

### 5.2 CURRENT_TASK内容Token

找到：

```text
<CURRENT_TASK>
```

对应子序列的结束位置，以及：

```text
</CURRENT_TASK>
```

对应子序列的开始位置。

提取二者之间的内容，不包含标签字符串本身：

```python
current_task_mask[b, content_start:content_end] = True
```

最终：

```python
keep_mask = vision_mask | current_task_mask
```

以下位置全部删除：

- LONG_TASK内容；
- LONG_TASK边界标签；
- CURRENT_TASK边界标签；
- Chat Template中与动作无关的其他文本；
- Assistant generation prompt等尾部Token。

------

## 6. 推荐的路由函数结构

建议新增无参数工具文件：

```text
starVLA/model/framework/VLM4A/condition_routing.py
```

核心接口：

```python
def route_action_condition(
    input_ids,
    hidden_states,
    attention_mask,
    tokenizer,
    image_token_id,
    current_start="<CURRENT_TASK>",
    current_end="</CURRENT_TASK>",
    strict=True,
):
    """
    Args:
        input_ids:
            [B, L]

        hidden_states:
            [B, L, D]

        attention_mask:
            [B, L]

    Returns:
        routed_hidden:
            [B, L_selected_max, D]

        routed_mask:
            [B, L_selected_max]
    """
```

逻辑流程：

```python
def route_action_condition(...):
    assert input_ids.ndim == 2
    assert hidden_states.ndim == 3
    assert input_ids.shape[:2] == hidden_states.shape[:2]
    assert attention_mask.shape == input_ids.shape

    start_patterns = build_marker_patterns(
        tokenizer,
        "<CURRENT_TASK>",
    )
    end_patterns = build_marker_patterns(
        tokenizer,
        "</CURRENT_TASK>",
    )

    selected_sequences = []

    for batch_idx in range(input_ids.size(0)):
        valid_ids = input_ids[batch_idx]
        valid_mask = attention_mask[batch_idx].bool()

        start_span = find_unique_marker(
            valid_ids,
            valid_mask,
            start_patterns,
        )

        end_span = find_unique_marker(
            valid_ids,
            valid_mask,
            end_patterns,
            search_after=start_span.end,
        )

        current_mask = torch.zeros_like(
            valid_mask,
            dtype=torch.bool,
        )

        current_mask[
            start_span.end:end_span.start
        ] = True

        vision_mask = (
            valid_ids == image_token_id
        ) & valid_mask

        keep_mask = vision_mask | current_mask

        selected_sequences.append(
            hidden_states[batch_idx][keep_mask]
        )

    routed_hidden = pad_sequence(
        selected_sequences,
        batch_first=True,
        padding_value=0.0,
    )

    lengths = torch.tensor(
        [x.size(0) for x in selected_sequences],
        device=routed_hidden.device,
    )

    routed_mask = (
        torch.arange(
            routed_hidden.size(1),
            device=routed_hidden.device,
        )[None, :]
        < lengths[:, None]
    )

    return routed_hidden, routed_mask
```

注意：实际实现中不能只Tokenize一次孤立的标签字符串就认为一定能匹配。BPE分词可能受到换行和前导空白影响。

建议同时生成几种候选序列：

```python
[
    tokenizer("<CURRENT_TASK>"),
    tokenizer("\n<CURRENT_TASK>"),
    tokenizer("\n<CURRENT_TASK>\n"),
]
```

找到候选后，还应解码对应区间进行验证。

例如：

```python
decoded_current = tokenizer.decode(
    input_ids[b, content_start:content_end]
)

assert normalize(decoded_current) == normalize(
    expected_current_task
)
```

严格模式下，出现以下情况必须报错，不能静默回退：

- 找不到开始标签；
- 找不到结束标签；
- 找到多个CURRENT_TASK区间；
- 结束标签位于开始标签之前；
- CURRENT_TASK内容为空；
- 没有找到图像Token；
- `input_ids`和`hidden_states`序列长度不一致。

------

## 7. 增加可切换配置

不能直接覆盖原始行为。增加配置开关：

```yaml
condition_routing:
  mode: vision_current
  current_start: "<CURRENT_TASK>"
  current_end: "</CURRENT_TASK>"
  include_markers: false
  strict: true
```

支持两种模式：

```yaml
mode: full
```

保持原始StarVLA行为：

```python
vl_embs = last_hidden
encoder_attention_mask = original_attention_mask
```

以及：

```yaml
mode: vision_current
```

启用本方案：

```python
vl_embs = routed_hidden
encoder_attention_mask = routed_mask
```

这样可以在同一个checkpoint上直接进行A/B测试。

------

## 8. 训练数据构造

第一版不需要真正拼接Task 8和Task 7的动作轨迹。

继续使用两个官方短任务的独立演示：

```text
Task 8数据：
put_the_bowl_on_the_plate
Task 7数据：
turn_on_the_stove
```

只修改每条训练数据的语言输入。

### Task 8样本

原动作轨迹和图像保持不变，Prompt改为：

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
Put the bowl on the plate.
</CURRENT_TASK>
```

### Task 7样本

原动作轨迹和图像保持不变，Prompt改为：

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
Turn on the stove.
</CURRENT_TASK>
```

训练数据仍然是：

[
(o_t,a_t)
]

原始动作标签不变，只改变语言Condition和动作头可见的VLM Token。

建议Task 8和Task 7按1:1采样，避免某个任务的轨迹数量主导训练。

数据处理层输出的`example["lang"]`必须已经是完整结构化Prompt。不要在`QwenGR00T.forward()`内部根据任务名称临时拼接业务Prompt，避免模型代码与具体实验任务耦合。

------

## 9. checkpoint加载与微调

使用：

```text
Qwen2.5-VL-GR00T-LIBERO-4in1
```

对应的StarVLA-GR00T配置以Qwen2.5-VL作为VLM，并使用GR00T/DiT动作头。官方模型仓库提供训练配置以及30,000步的模型权重。

加载时应：

1. 保持原checkpoint全部参数结构不变；
2. 不修改Tokenizer词表；
3. 不创建新的可学习Token；
4. 不要求使用LoRA；
5. 使用已有训练配置控制哪些模块参与更新。

第一版训练目标保持StarVLA原始动作训练损失，不加入新的表示对齐损失：

# [ \mathcal L_{\mathrm{v1}}

\mathcal L_{\mathrm{action}}
]

这样首先单独验证：

> Condition路由本身是否足以让模型在完整LONG_TASK上下文下保持短任务执行能力。

建议分两个步骤测试。

### S0：不训练的路由测试

直接加载checkpoint，对单独Task 8和Task 7进行测试：

```yaml
condition_routing.mode: full
```

与：

```yaml
condition_routing.mode: vision_current
```

比较成功率。

这一阶段用于发现动作头从“完整序列”切换到“视觉＋CURRENT_TASK”后是否存在明显分布偏移。

### S1：路由条件下微调

使用Task 8和Task 7的原始短任务轨迹，在`vision_current`模式下继续训练。

第一版不强制LoRA、冻结策略或额外Adapter。优先沿用当前StarVLA训练配置，只修改：

- 数据筛选；
- Prompt；
- Condition路由；
- checkpoint初始化路径。

------

## 10. task8→task7组合环境

不能通过下面的方式评估：

```text
运行Task 8 episode
成功后reset
再运行Task 7 episode
```

这不是真正的长程组合任务。

必须在同一个环境状态中完成：

```text
Task 8完成
不重置环境
切换CURRENT_TASK
继续执行Task 7
```

LIBERO每个官方任务通常绑定自己的BDDL描述和初始化状态，因此组合测试需要建立单独的组合任务描述或组合评测逻辑，而不能只把两个官方任务名称字符串拼起来。

本地LIBERO路径：

```text
/media/liang/12T/shared/projects/LIBERO
```

Codex需要完成以下工作：

1. 定位LIBERO-Goal中Task 8的BDDL文件；
2. 定位Task 7的BDDL文件；
3. 检查两个任务涉及的对象、区域、初始状态和成功谓词；
4. 选择一个能同时执行两个任务的单一初始场景；
5. 创建新的组合BDDL或自定义成功检查器；
6. 最终成功条件同时包含：
   - bowl已经位于plate上；
   - stove已经打开。

推荐以Task 8场景为基础，但Codex必须先验证该场景中：

- stove可交互；
- plate存在；
- bowl存在；
- Task 8完成后仍可以执行Task 7；
- 环境不会在Task 8完成时立即终止或自动reset。

不要凭任务名称假设兼容，必须读取本地BDDL和环境对象配置后确定。

------

## 11. Oracle阶段切换

第一版由环境成功谓词直接控制CURRENT_TASK切换，不训练阶段判断器。

伪代码：

```python
phase = 0

long_task = """
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>
"""

while not rollout_finished:
    if phase == 0:
        current_task = """
<CURRENT_TASK>
Put the bowl on the plate.
</CURRENT_TASK>
"""
    else:
        current_task = """
<CURRENT_TASK>
Turn on the stove.
</CURRENT_TASK>
"""

    prompt = long_task + "\n" + current_task

    action = policy.predict_action(
        observation=observation,
        lang=prompt,
    )

    observation = env.step(action)

    if phase == 0 and task8_predicate_is_true(env):
        phase = 1

    if phase == 1 and task7_predicate_is_true(env):
        success = True
        break
```

为防止谓词因单帧检测抖动而误切换，可以要求Task 8成功状态连续保持若干控制步，例如3步，再切换到Task 7。

切换时：

- 不重置环境；
- 不重置物体状态；
- 不重新初始化机器人；
- 只更新Prompt中的CURRENT_TASK；
- LONG_TASK保持完全相同。

------

## 12. 必须设置的对照组

至少运行以下四组实验。

| 组别 | 输入          | 动作头Condition           | 用途                  |
| ---- | ------------- | ------------------------- | --------------------- |
| A    | 单独短任务    | 原始完整输出              | checkpoint短任务基线  |
| B    | LONG＋CURRENT | 原始完整输出              | 测量LONG_TASK直接干扰 |
| C    | LONG＋CURRENT | Vision＋CURRENT           | 测量Condition路由效果 |
| D    | LONG＋CURRENT | Vision＋CURRENT，继续微调 | 第一版最终方法        |

### A组

Task 8：

```text
Put the bowl on the plate.
```

Task 7：

```text
Turn on the stove.
```

### B组

使用结构化长Prompt，但：

```yaml
condition_routing.mode: full
```

### C组

使用结构化长Prompt：

```yaml
condition_routing.mode: vision_current
```

不训练。

### D组

与C组结构相同，但使用Task 8和Task 7短任务演示继续微调。

------

## 13. 评估指标

分别报告：

### 单任务成功率

[
SR_8
]

[
SR_7
]

验证Condition路由是否破坏已有短任务能力。

### Task 8前缀成功率

# [ SR_{\mathrm{prefix}}

P(Task8\ completed)
]

### 完整组合成功率

# [ SR_{8\rightarrow7}

P(Task8\ completed\land Task7\ completed)
]

### 条件成功率

[
P(Task7\ completed\mid Task8\ completed)
]

该指标可以区分：

- 模型没有完成Task 8；
- 模型完成Task 8后无法切换执行Task 7。

还应记录：

- Task 8平均完成步数；
- 切换后Task 7平均完成步数；
- 错误操作对象；
- 是否提前尝试打开炉子；
- 是否在执行Task 7时破坏已经完成的Task 8状态。

------

## 14. 必须完成的单元测试

### 测试1：变长CURRENT_TASK

分别测试：

```text
Turn on the stove.
```

以及更长的当前指令。

确认都能正确提取，不依赖固定Token数量。

### 测试2：LONG_TASK确实被排除

对路由后的Token进行解码或保留对应原始Token ID，确认其中：

- 包含CURRENT_TASK内容；
- 包含视觉Token；
- 不包含Task 1和Task 2列表中的LONG_TASK文本。

### 测试3：视觉Token数量正确

确认：

```python
routed_visual_count == original_image_token_count
```

### 测试4：序列位置一致

必须检查：

```python
input_ids.shape[1] == last_hidden.shape[1]
```

若不一致，说明多模态Token在模型内部发生了额外展开，不能直接使用`input_ids`位置索引隐藏状态，必须先建立位置映射。

### 测试5：原始模式回归

在：

```yaml
condition_routing.mode: full
```

下，固定随机种子后，修改前后的输出应保持一致。

### 测试6：训练梯度

在`vision_current`模式下完成一次前向和反向传播，确认：

- 动作损失可以正常下降；
- 路由操作没有误用`.detach()`；
- VLM和动作头按配置正常获得梯度；
- Padding位置不参与Cross-Attention。

### 测试7：checkpoint兼容

确认：

- 没有Tokenizer词表变化；
- 没有调用`resize_token_embeddings`；
- checkpoint加载没有新增Embedding相关missing key；
- 新增路由模块不包含可训练参数。

------

## 15. 验收标准

Codex完成后至少应达到以下工程标准：

1. 可以通过配置在`full`和`vision_current`之间切换；
2. 训练和推理使用完全相同的Condition路由逻辑；
3. CURRENT_TASK长度变化时可以正确提取；
4. 动作头无法直接读取LONG_TASK Token；
5. 视觉Token被完整保留；
6. 不增加Tokenizer词表；
7. 原StarVLA checkpoint可以正常加载；
8. 可以只使用Task 8和Task 7数据进行微调；
9. 可以在同一环境中完成Task 8后切换Task 7；
10. 环境切换阶段时不发生reset；
11. 输出四组对照实验结果；
12. 保存每个episode的阶段切换时刻和失败原因。

------

## 16. 可直接交给Codex的任务说明

请在当前GR00T-StarVLA项目中实现一个不增加新Token的动作Condition路由功能，使用checkpoint `Qwen2.5-VL-GR00T-LIBERO-4in1`。

输入格式固定为：

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
当前正在执行的完整子任务
</CURRENT_TASK>
```

不要修改Tokenizer词表，不要调用`add_special_tokens`和`resize_token_embeddings`。`<CURRENT_TASK>`和`</CURRENT_TASK>`按照普通字符串处理，通过Token子序列匹配确定CURRENT_TASK内容区间。

修改`QwenGR00T`的训练和推理路径。在取得Qwen2.5-VL最后一层隐藏状态后，只保留：

1. 所有图像Token对应的隐藏状态；
2. `<CURRENT_TASK>`和`</CURRENT_TASK>`之间内容Token对应的隐藏状态。

删除LONG_TASK及其他文本Token，然后将筛选后的变长序列重新Padding，生成新的Condition Tensor和Attention Mask，传入GR00T动作头。

增加配置：

```yaml
condition_routing:
  mode: full | vision_current
  current_start: "<CURRENT_TASK>"
  current_end: "</CURRENT_TASK>"
  strict: true
```

`full`必须完全保持原始行为，`vision_current`启用Condition路由。

使用LIBERO-Goal的Task 8和Task 7短任务演示构造训练数据。Task 8样本的CURRENT_TASK为“Put the bowl on the plate.”，Task 7样本的CURRENT_TASK为“Turn on the stove.”，二者共享相同LONG_TASK。不要拼接训练轨迹，动作标签保持原样。

在`/media/liang/12T/shared/projects/LIBERO`中检查Task 8和Task 7的BDDL、对象、初始化状态和成功谓词，创建一个不重置环境的Task 8→Task 7组合评测。第一阶段用环境成功谓词作为Oracle：Task 8成功后只更新CURRENT_TASK，不reset环境，然后继续执行Task 7。

实现单元测试，验证变长CURRENT_TASK提取、LONG_TASK排除、视觉Token保留、训练梯度、原始模式回归和checkpoint兼容。最终运行单任务短Prompt、完整Prompt全Condition、完整Prompt路由Condition以及路由Condition微调后的四组对照实验。