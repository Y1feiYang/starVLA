# Codex工程指导：StarVLA Condition隔离D组适配训练

## 一、任务目标

请在当前GR00T-StarVLA仓库中，实现并训练改进后的D组实验。

使用checkpoint：

```text
Qwen2.5-VL-GR00T-LIBERO-4in1
```

当前实验任务为LIBERO-Goal：

```text
Task 8: put_the_bowl_on_the_plate
Task 7: turn_on_the_stove
```

组合顺序固定为：

```text
Task 8 → Task 7
```

输入格式固定为：

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
当前正在执行的子任务
</CURRENT_TASK>
```

D组的目标是：

1. 保持LONG_TASK能够通过VLM更新CURRENT_TASK表示；
2. 禁止动作头直接Cross-Attend到LONG_TASK Token；
3. 保持视觉Token和CURRENT_TASK Token在原始Hidden Sequence中的位置不变；
4. 通过适配训练恢复Task 8和Task 7的短任务能力；
5. 在短任务能力恢复后，测试Task 8→Task 7组合任务；
6. 不增加新的特殊Token；
7. 不增加额外VLM；
8. 推理阶段仍然只运行一个端到端StarVLA模型。

------

# 二、现有C组问题

现有C组使用的是Compact Routing：

```text
完整VLM Hidden Sequence
        ↓
提取视觉Token和CURRENT_TASK内容
        ↓
重新拼接并Padding
        ↓
送入动作头
```

这会改变：

- 动作头Condition序列长度；
- 视觉Token和文本Token的位置；
- Cross-Attention Mask分布；
- Softmax归一化范围；
- 动作头原训练阶段形成的输入统计。

现有结果中：

```text
Task 8: 20/20 → 2/20
Task 7: 20/20 → 0/20
```

说明未经训练直接裁剪Condition造成了严重分布偏移。

因此，D组不能只在原C的Compact Routing上简单继续训练。应先实现保持原序列位置的Mask Routing。

------

# 三、实现新的Mask Routing

## 3.1 路由模式

在现有路由配置中增加三种模式：

```yaml
condition_routing:
  mode: full
```

原始StarVLA行为，动作头读取完整Condition。

```yaml
condition_routing:
  mode: vision_current_compact
```

保留现有C组行为：提取后重新拼接。

```yaml
condition_routing:
  mode: vision_current_masked
```

新增D组行为：保持完整Hidden Sequence，不压缩、不重排，只修改动作头Cross-Attention Mask。

------

## 3.2 Mask Routing具体行为

VLM输入保持不变：

```text
[IMAGE]
[LONG_TASK]
[CURRENT_TASK]
```

VLM仍然正常处理完整Prompt：

```python
qwen_outputs = qwen_model(...)
full_hidden = qwen_outputs.hidden_states[-1]
```

不要对`full_hidden`做索引压缩。

保持：

```python
routed_hidden = full_hidden
```

仅生成新的动作头Attention Mask：

```python
action_condition_mask = vision_mask | current_task_mask
```

调用动作头：

```python
action_model(
    vl_embs=full_hidden,
    encoder_attention_mask=action_condition_mask,
    ...
)
```

动作头可以读取：

```text
视觉Token
CURRENT_TASK内容Token
CURRENT_TASK结束标签Token
```

动作头不能读取：

```text
LONG_TASK内容
LONG_TASK标签
CURRENT_TASK开始标签
chat template的其它无关文本
assistant generation prompt
padding位置
```

------

## 3.3 CURRENT_TASK Mask范围

推荐保留：

```text
CURRENT_TASK正文 + </CURRENT_TASK>标签
```

不保留：

```text
<CURRENT_TASK>开始标签
```

原因是：

- CURRENT_TASK后部Token能够看到更完整的当前子任务；
- `</CURRENT_TASK>`可以作为当前任务的结束汇总位置；
- 它位于CURRENT_TASK之后，已经读取完整任务文本；
- 不需要增加新的Summary Token。

假设Marker Token区间为：

```python
start_marker = [start_begin, start_end)
end_marker = [end_begin, end_end)
```

则Mask范围为：

```python
current_task_mask[start_end:end_end] = True
```

也就是从CURRENT_TASK正文开始，到结束标签最后一个Token为止。

------

## 3.4 修改文件

优先检查和修改：

```text
starVLA/model/framework/VLM4A/condition_routing.py
```

以及：

```text
starVLA/model/framework/VLM4A/QwenGR00T.py
```

训练路径和推理路径必须调用相同的路由函数：

```python
forward(...)
predict_action(...)
```

建议接口：

```python
def build_action_condition(
    input_ids,
    hidden_states,
    attention_mask,
    tokenizer,
    image_token_id,
    mode,
    current_start="<CURRENT_TASK>",
    current_end="</CURRENT_TASK>",
    include_current_end_marker=True,
    strict=True,
):
    """
    Returns:
        routed_hidden: [B, L, D] 或 compact后的张量
        routed_mask:   [B, L] 或 compact后的mask
    """
```

行为：

```python
if mode == "full":
    return hidden_states, attention_mask

if mode == "vision_current_compact":
    return compact_route(...)

if mode == "vision_current_masked":
    return hidden_states, vision_mask | current_task_mask
```

`full`模式必须保持原始张量对象和数值完全不变。

------

# 四、先做无训练路由消融

在正式D训练前，先运行以下四个无训练版本：

```text
C1: compact + CURRENT正文
C2: compact + CURRENT正文 + 结束标签
C3: masked + CURRENT正文
C4: masked + CURRENT正文 + 结束标签
```

对Task 8和Task 7各运行相同的20个seed。

优先选择：

```text
masked + CURRENT正文 + 结束标签
```

除非实验明确显示另一个版本更好。

记录：

- 成功率；
- 平均动作步数；
- 动作输出与A组教师的MSE；
- 第一动作差异；
- 动作Chunk余弦相似度；
- 实际可见Token数量；
- Mask中视觉Token和CURRENT_TASK Token数量。

无训练消融只用于选择D训练的路由起点，不作为最终方法。

------

# 五、D组训练数据

第一阶段只使用LIBERO-Goal Task 8和Task 7的原始短任务演示。

不要拼接动作轨迹。

每个训练样本仍使用原始：

```text
observation
action
state
```

只修改语言Prompt。

## Task 8样本

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
Put the bowl on the plate.
</CURRENT_TASK>
```

对应Task 8原始演示动作。

## Task 7样本

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
Turn on the stove.
</CURRENT_TASK>
```

对应Task 7原始演示动作。

Task 8和Task 7按1:1采样。

不要在模型代码内部硬编码Task 8和Task 7。Prompt应在Dataset或Data Collator层构造。

------

# 六、教师—学生训练结构

## 6.1 冻结教师

创建冻结教师模型：

```text
checkpoint原始权重
short prompt
full routing
```

教师输入：

Task 8：

```text
Put the bowl on the plate.
```

Task 7：

```text
Turn on the stove.
```

教师不参与梯度更新：

```python
teacher_model.eval()

for param in teacher_model.parameters():
    param.requires_grad = False
```

教师前向使用：

```python
with torch.no_grad():
    teacher_output = teacher_model(...)
```

------

## 6.2 可训练学生

学生初始化自相同checkpoint：

```text
structured prompt
vision_current_masked routing
```

学生使用与教师完全相同的：

- 图像；
  -状态；
- 专家动作；
- Flow Matching噪声；
- 时间步；
- Action Chunk；
- 随机条件。

必须保证教师和学生动作头接收到相同的Flow Matching输入，否则输出蒸馏损失没有可比性。

------

# 七、损失函数

## 7.1 原始动作损失

保留StarVLA现有的动作训练损失：

```python
loss_action = original_action_loss(...)
```

如果GR00T动作头使用Flow Matching，则沿用原有速度场监督：

# [ \mathcal{L}_{action}

\left|
v_S(x_t,t,c_S)-v^*
\right|_2^2
]

------

## 7.2 教师动作蒸馏

在相同噪声和时间步下，对齐教师和学生动作模型输出：

# [ \mathcal{L}_{KD}

## \left| v_S(x_t,t,c_S)

\operatorname{stopgrad}(v_T(x_t,t,c_T))
\right|_2^2
]

如果动作模型返回多个中间输出，优先蒸馏最终速度场或最终动作预测，不要第一版就蒸馏所有中间层。

代码形式：

```python
loss_kd = F.mse_loss(
    student_velocity,
    teacher_velocity.detach(),
)
```

------

## 7.3 短Prompt能力保持损失

为了防止学生动作头适配新路由后破坏原有短Prompt能力，可以额外运行学生的短Prompt路径：

```text
student model
short prompt
full routing
```

与冻结教师短Prompt输出对齐：

# [ \mathcal{L}_{retain}

## \left| v_{S,short}

\operatorname{stopgrad}(v_{T,short})
\right|_2^2
]

第一版可先不启用此项；如果A组能力在D训练后明显下降，再加入。

------

## 7.4 总损失

第一版D2使用：

# [ \mathcal{L}

\mathcal{L}*{action}
+
\lambda*{KD}\mathcal{L}_{KD}
]

配置：

```yaml
training:
  action_loss_weight: 1.0
  kd_loss_weight: 1.0
  retain_loss_weight: 0.0
```

如果KD过强导致训练不稳定，可以测试：

```text
kd_loss_weight = 0.1
0.25
0.5
1.0
```

不要在没有记录的情况下自动调整。

------

# 八、渐进式路由训练

不要从第一步开始让所有学生样本都使用Masked Routing。

增加Routing Curriculum。

## 阶段一：适应期

训练总步数前10%：

```text
50% full routing
50% vision_current_masked
```

结构化Prompt保持相同，只改变动作头Mask。

## 阶段二：过渡期

训练总步数10%～40%：

```text
20% full routing
80% vision_current_masked
```

## 阶段三：目标路由期

训练总步数40%～100%：

```text
100% vision_current_masked
```

推理评测必须固定：

```text
vision_current_masked
```

可以根据global step实现：

```python
def masked_probability(global_step, total_steps):
    ratio = global_step / total_steps

    if ratio < 0.10:
        return 0.50
    if ratio < 0.40:
        return 0.80
    return 1.00
```

同一个Batch内可以随机选择Routing Mode，也可以按Batch切换。为了实现简单，优先按Batch切换。

每个训练step必须记录实际使用的Routing Mode。

------

# 九、参数冻结与训练阶段

D组拆成三个子实验。

## D1：只用原始动作损失

训练：

- GR00T动作头；
- 动作头Cross-Attention；
- VLM到动作头之间的Condition Projector；
- 动作侧LayerNorm。

冻结：

- 视觉编码器；
- Qwen2.5-VL主干；
- Token Embedding。

损失：

```text
action loss only
```

用途：验证动作头是否能够仅通过行为克隆适应Masked Condition。

------

## D2：动作头加教师蒸馏

参数范围与D1相同。

损失：

```text
action loss + teacher KD
```

D2是主要推荐方案。

------

## D3：少量解冻VLM末层

只有在D2无法恢复独立任务成功率时才运行。

训练：

- D2中所有参数；
- Qwen2.5-VL靠近Condition输出的最后2～4层。

冻结：

- 视觉编码器；
- Qwen更早层；
- Token Embedding。

学习率比例建议：

```yaml
optimizer:
  action_head_lr: BASE_LR
  condition_projector_lr: BASE_LR
  vlm_last_layers_lr: 0.05 * BASE_LR
```

不要直接全量微调整个VLM。

------

# 十、训练配置要求

新增独立实验配置目录：

```text
experiments/long_task_condition_routing_d/
```

建议结构：

```text
experiments/long_task_condition_routing_d/
├── configs/
│   ├── train_d1.yaml
│   ├── train_d2.yaml
│   ├── train_d3.yaml
│   ├── eval.yaml
│   └── paths.example.yaml
├── scripts/
│   ├── train_d1.sh
│   ├── train_d2.sh
│   ├── train_d3.sh
│   ├── eval_independent.sh
│   ├── eval_order_ablation.sh
│   └── eval_composite.sh
├── tests/
└── README.md
```

所有实验必须记录：

- Git commit；
- 未提交diff；
- checkpoint路径；
- Config；
- 环境版本；
- 随机种子；
- 冻结参数列表；
- 可训练参数数量；
- Learning Rate；
- 路由比例；
- Loss分量；
- W&B或本地结构化日志。

------

# 十一、独立任务评测

训练过程中定期评测：

```text
Task 8
Task 7
```

每个任务使用与V1相同的20个固定`init_state_id/seed`。

评测条件：

```text
structured prompt
vision_current_masked routing
```

D模型必须先达到：

```text
Task 8 ≥ 18/20
Task 7 ≥ 18/20
```

否则不要进入正式组合任务评测。

同时运行短Prompt回归：

```text
short prompt
full routing
```

用于检查原始技能是否遗忘。

建议最低要求：

```text
A-style Task 8 ≥ 18/20
A-style Task 7 ≥ 18/20
```

------

# 十二、列表顺序鲁棒性评测

D恢复独立技能后，运行顺序消融。

## 正序LONG_TASK

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>
```

## 反序LONG_TASK

```text
<LONG_TASK>
Task 1: Turn on the stove.
Task 2: Put the bowl on the plate.
</LONG_TASK>
```

对Task 8和Task 7分别测试，CURRENT_TASK保持实际要执行的任务不变。

目标：

```text
同一个CURRENT_TASK在两种LONG_TASK顺序下成功率差异≤10个百分点
```

最低可接受：

```text
差异≤20个百分点
```

如果仍然表现为“排第一的任务明显更好”，说明动作头仍然通过CURRENT_TASK表示继承了强烈的列表位置偏置，需要后续加入顺序随机化训练。

------

# 十三、组合任务评测

独立任务通过后，再运行：

```text
Task 8 → Task 7
```

沿用V1协议：

- 同一环境；
- 不reset；
- Task 8成功谓词连续成立3步后切换；
- 清空旧Action Chunk；
- 只更新CURRENT_TASK；
- LONG_TASK保持不变；
- 组合horizon为1440；
- `n_action_steps=8`。

Prompt阶段一：

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
Put the bowl on the plate.
</CURRENT_TASK>
```

阶段二：

```text
<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>

<CURRENT_TASK>
Turn on the stove.
</CURRENT_TASK>
```

记录：

- Task 8 prefix success；
- full success；
- `P(Task7 | Task8)`；
- Task 8平均完成步数；
- 切换后Task 7平均完成步数；
- 是否提前执行Task 7；
- 是否破坏Task 8完成状态；
- 失败阶段；
- 双视角视频。

最终目标：

```text
full success ≥ 15/20
```

理想目标：

```text
full success ≥ 17/20
```

------

# 十四、内部诊断日志

每次验证时额外记录以下内部指标。

## Token统计

```text
总Condition长度
视觉Token数量
CURRENT_TASK内容Token数量
结束标签Token数量
被Mask的LONG_TASK Token数量
```

## Hidden统计

分别记录：

```text
视觉Token hidden norm
CURRENT_TASK hidden norm
LONG_TASK hidden norm
```

## 动作差异

在相同观测下比较：

```text
教师：短Prompt + full
学生：structured Prompt + masked
```

记录：

```text
velocity MSE
action chunk MSE
action chunk cosine similarity
first action absolute difference
```

## Cross-Attention诊断

如果现有动作头容易返回Cross-Attention权重，可以在少量诊断episode中保存：

```text
动作Query对视觉Token的注意力总量
动作Query对CURRENT_TASK的注意力总量
```

不要为了保存Attention权重修改正式训练的默认计算路径。只在Debug模式启用。

------

# 十五、单元测试

必须添加以下测试。

## 1. Mask形状保持

```python
routed_hidden.shape == full_hidden.shape
routed_mask.shape == original_attention_mask.shape
```

## 2. 原位置不变

Masked Routing下：

```python
torch.equal(routed_hidden, full_hidden)
```

只允许Mask发生改变。

## 3. LONG_TASK不可见

确认所有LONG_TASK位置的动作头Mask为False。

## 4. CURRENT_TASK可见

确认CURRENT_TASK正文和结束标签位置为True。

## 5. 视觉Token可见

确认所有有效图像Token位置为True。

## 6. Padding不可见

确认Padding位置始终为False。

## 7. Full模式回归

Full模式修改前后输出完全一致或满足严格数值容差。

## 8. 训练梯度

确认Masked模式下：

- 动作损失可反向传播；
- 动作头参数有非零梯度；
- 冻结VLM参数无梯度；
- `full_hidden`未被意外`.detach()`。

## 9. 教师无梯度

教师所有参数：

```python
param.grad is None
```

## 10. 教师—学生随机条件一致

验证同一训练step中：

```text
noise相同
flow timestep相同
noisy action相同
```

------

# 十六、建议执行顺序

严格按以下顺序执行，不要一次性运行全部训练。

## Step 1

实现：

```text
vision_current_masked
```

并通过全部单元测试。

## Step 2

运行四个无训练路由消融：

```text
C1、C2、C3、C4
```

选择最佳路由形式。

## Step 3

运行D1短训练。

评估Task 8和Task 7。

## Step 4

运行D2短训练。

与D1比较：

- 独立任务成功率；
- 教师—学生动作差异；
- 收敛速度。

## Step 5

选择D1或D2中更优者完成正式训练。

## Step 6

独立Task 8/7达到18/20后，运行LONG_TASK顺序消融。

## Step 7

顺序鲁棒性可接受后，运行Task 8→Task 7组合任务。

## Step 8

只有D2仍无法恢复独立任务时，才运行D3。

------

# 十七、最终输出内容

Codex完成后必须输出：

1. 修改文件清单；
2. 每个文件的修改说明；
3. 最终Git diff摘要；
4. 所有配置文件；
5. 单元测试结果；
6. D1、D2、D3是否运行；
7. 每次训练的checkpoint路径；
8. 独立任务成功率；
9. 顺序消融结果；
10. 组合任务结果；
11. 教师—学生动作差异；
12. 失败视频索引；
13. 未完成事项和已知限制；
14. 一份新的`RESULTS_D.md`。

------

# 十八、可直接发送给Codex的简化指令

请在当前GR00T-StarVLA仓库中实现D组Condition隔离适配训练。

现有C组通过抽取视觉Token和CURRENT_TASK Token并重新拼接Condition，导致动作头输入长度、位置和Mask分布发生明显变化，未经训练时Task 8仅2/20成功、Task 7为0/20。请不要直接在原Compact Routing上简单训练。

首先新增`vision_current_masked`路由：VLM仍处理完整`[IMAGE][LONG_TASK][CURRENT_TASK]`输入，保持最后一层Hidden Sequence的长度、Token顺序和位置完全不变，只将传入GR00T动作头的`encoder_attention_mask`改为“视觉Token位置或CURRENT_TASK正文及结束标签位置”。LONG_TASK位置保留在Hidden Tensor中，但动作头不能Cross-Attend到这些位置。

保留三种模式：

```text
full
vision_current_compact
vision_current_masked
```

训练和推理必须使用同一实现。

使用LIBERO-Goal Task 8和Task 7的原始短任务演示训练。Task 8和Task 7均使用相同的LONG_TASK，CURRENT_TASK分别为对应的完整短任务指令，不拼接动作轨迹，两个任务按1:1采样。

创建冻结教师模型：短Prompt＋full routing。学生模型使用结构化Prompt＋vision_current_masked。教师和学生必须共享相同图像、专家动作、Flow Matching噪声和时间步。学生损失为原始动作损失加教师速度场或动作输出MSE蒸馏。

先冻结视觉编码器和Qwen2.5-VL主干，只训练GR00T动作头、动作Cross-Attention、Condition Projector和动作侧LayerNorm。采用渐进式路由：前10%训练步50% full/50% masked，10%～40%为20% full/80% masked，之后100% masked。推理固定使用masked。

按顺序运行：

```text
无训练Mask消融
D1：动作损失
D2：动作损失＋教师蒸馏
独立Task 8/7评测
LONG_TASK顺序消融
Task 8→Task 7组合评测
```

独立Task 8和Task 7必须均达到至少18/20后，才运行正式组合评测。最终生成`RESULTS_D.md`，记录代码版本、配置、冻结参数、Loss、checkpoint、成功率、动作差异、视频和失败原因。