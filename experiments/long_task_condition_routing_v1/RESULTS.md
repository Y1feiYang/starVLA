# 实验报告：StarVLA 长程任务子任务 Condition 隔离 V1

最后更新：2026-07-22  
执行者：Codex（用户确认实验协议）

## 0. 读者速览

- 本实验检验：在不改 checkpoint 的情况下，只让动作头读取视觉 Token 和 `<CURRENT_TASK>` 内容，能否隔离长程任务描述对当前子任务动作的干扰。
- A 是短 prompt 基线；B 使用 `LONG_TASK + CURRENT_TASK` 但动作头仍读完整序列；C 使用同一结构化 prompt，但动作头只读视觉与当前子任务。D（在 C 上继续微调）按用户决定未运行。
- 正式评测共 160 个 episode：8 个 condition × 20 个完全匹配的固定初始状态/seed；运行错误为 0，320/320 个双视角视频可解码。
- B 的组合任务成功率为 `15/20 = 0.75`，C 为 `0/20 = 0.00`；C−B 差为 `-0.75`。C 连独立 Task 8/7 也只有 `2/20`、`0/20`。
- B 组顺序消融把 `LONG_TASK` 从 Task 8→Task 7 反转为 Task 7→Task 8 后，独立 Task 8 从 `20/20` 降至 `10/20`，Task 7 从 `3/20` 升至 `17/20`。
- C 组把 `CURRENT_TASK` block 从 LONG_TASK 后移动到前面后，Task 8/7 均为 `0/20`；相比原 C 的 `2/20`、`0/20`，没有恢复能力。
- 同一 CURRENT-first prompt 使用 B 的 `full` routing 时 Task 8/7 也均为 `0/20`；原 B 分别为 `20/20`、`3/20`。
- 一句话结论：第一版路由在工程上正确生效，但未微调时造成严重的动作头输入分布偏移；这支持“需要 D 组适配训练”，不支持“Condition 隔离思路本身无效”。

## 1. 实验目的

- 研究问题：动作头读取整个 VLM hidden sequence 时，`LONG_TASK` 是否会干扰当前子任务；将动作头条件严格裁剪为“视觉 + CURRENT_TASK”能否在零训练条件下改善 Task 8→Task 7 长程执行。
- 工程假设：同一个 checkpoint 可在 `full` 与 `vision_current` 间运行时切换，训练 `forward()` 与推理 `predict_action()` 使用同一无参数路由，且 `full` 路径保持张量对象不变。
- 行为假设：若路由无需重新适配，C 应至少保住独立 Task 8/7 能力，并在组合任务上优于或接近 B。
- 本实验不回答：路由后继续微调（D）能否恢复能力；其它任务顺序、checkpoint、机器人或真实环境上是否成立。

## 2. 背景与术语

StarVLA 先由视觉语言模型（VLM）把图像与文本编码成 hidden sequence，再由动作头预测机器人动作。这里的 Condition 是动作头能看到的这段序列。路由器不修改 VLM 输入，只改变动作头读取哪些位置：保留所有 `<|image_pad|>` 视觉位置，以及 `<CURRENT_TASK>` 起止标记之间的文本内容，排除 `LONG_TASK`、标记本身和 chat 尾部。

| 术语 | 白话解释 | 本实验中的作用 |
|---|---|---|
| A / short + full | 只给当前短任务，动作头读完整序列。 | 原始能力基线。 |
| B / structured + full | 同时给长程计划和当前任务，动作头读完整序列。 | 测量结构化长 prompt 本身的影响。 |
| C / structured + vision_current | VLM 仍读结构化 prompt，动作头只读视觉与当前任务。 | 测量未经训练的 Condition 隔离效果。 |
| prefix success | 组合 episode 中先完成 Task 8。 | 判断失败发生在切换前还是切换后。 |
| full success | 同一 episode 内依次完成 Task 8 和 Task 7。 | 长程组合任务的主指标。 |
| `P(Task7|Task8)` | 已完成 Task 8 的 episode 中，随后完成 Task 7 的比例。 | 隔离第二阶段控制能力。 |
| Wilson 95% CI | 二项成功率的小样本置信区间。 | 显示 20 次试验下的不确定性；不是跨任务泛化范围。 |

## 3. 实验设置

| 项目 | 设置 | 这是什么 | 为什么重要 | 注意事项 |
|---|---|---|---|---|
| 代码版本 | branch `initial/libero-composition-20260722`；运行时基线 commit `e791afb61fd53c0eae37a0ded28f608b713ddcab` 加本实验未提交改动 | 本次实现与评测使用的源码状态。 | 路由实现属于工作区改动，仅写基线 commit 不足以复现。 | 复现应使用本目录代码与最终 diff；正式运行时尚未产生实验 commit。 |
| checkpoint | `Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt` | A/B/C 共用的已训练权重。 | 保证主比较不混入权重差异。 | D 未运行，C 没有任何再训练。 |
| benchmark | LIBERO-Goal Task 8：bowl→plate；Task 7：turn on stove | 两个操作技能及其 8→7 组合。 | 组合任务要求在同一环境状态里连续执行。 | 结论仅覆盖这两个技能与该顺序。 |
| 初始状态与 seed | `init_state_id=0..19`，`seed=0..19`，各 condition 完全匹配 | 20 组固定仿真起点及请求随机种子。 | 降低 A/B/C 输入条件不同造成的噪声。 | 当前报告给出边际 Wilson CI，未计算逐 seed 配对差的区间。 |
| horizon | 单任务 720；组合 1440 simulator steps | 每个 episode 的最大控制步数。 | 到上限仍未满足谓词就计失败。 | 更长 horizon 可能提高慢速策略的成功率。 |
| action chunk | `n_action_steps=8` | 每次策略请求返回并执行最多 8 个动作。 | 影响闭环频率及切换后的残余动作。 | Oracle 切换时会清空旧动作队列。 |
| Oracle 切换 | Task 8 谓词连续成立 3 个 simulator steps 后切换 | 防止瞬时接触误触发 Task 7。 | 明确 prefix 的判定和阶段边界。 | 只改 prompt/CURRENT_TASK，不 reset 环境、机器人或物体。 |
| prompt | A：短任务；B/C：`LONG_TASK + CURRENT_TASK` | 输入 VLM 的文本格式。 | B−A 反映结构化 prompt 影响；C−B 反映动作头路由影响。 | B/C 的 VLM 输入相同，动作头 Condition 不同。 |
| B 顺序消融 | 原版 Task 8→Task 7；反序版 Task 7→Task 8 | 只交换 `LONG_TASK` 两行内容及其 `Task 1/2` 标签。 | 用 matched seeds 检查 full Condition 是否受列表顺序影响。 | `CURRENT_TASK`、checkpoint、routing 与 rollout 协议不变；未运行反序组合任务。 |
| B/C block 位置消融 | 原版 LONG→CURRENT；新版本 CURRENT→LONG，LONG 内仍为 Task 8→Task 7 | 只交换两个 XML block 在完整 prompt 中的先后，并分别测试 full 与 vision_current。 | 检查能力是否依赖固定模板位置，以及该影响是否只存在于 C。 | B 动作头读完整序列；C 只读视觉与 CURRENT；VLM 均编码完整 prompt。 |
| 路由 | A/B=`full`；C=`vision_current`，strict marker 检查 | 动作头读取完整或裁剪后的 hidden sequence。 | 是本实验的唯一核心干预。 | `<|image_pad|>` ID 从模型/文本 config 或 tokenizer 解析，不新增 Token。 |
| 环境 | Python 3.10.20；torch 2.7.1；transformers 4.51.3；robosuite 1.4.0；mujoco 3.8.1 | 仿真和推理软件栈。 | 依赖版本可能改变 tokenizer、渲染或动力学。 | 详细记录在 `environment.json`。 |
| 硬件 | NVIDIA GeForce RTX 4090 D 24 GB；评测机器共 3 张同型号 GPU | 推理与仿真使用的机器。 | 有助于复现实验资源条件。 | 本实验报告成功率，不比较吞吐或时延。 |

正式运行入口：

```bash
CUDA_VISIBLE_DEVICES=1 bash experiments/long_task_condition_routing_v1/scripts/launch_server.sh
bash experiments/long_task_condition_routing_v1/scripts/run_formal.sh
```

关键环境变量为 `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`、`LIBERO_CONFIG_PATH=<LIBERO>/libero`；路径由被忽略的 `configs/paths.local.yaml` 提供，其可提交模板是 `configs/paths.example.yaml`。

## 4. 实验结果

### 4.1 独立任务能力

| Condition | Task | 成功次数 | SR（Wilson 95% CI） | 平均步数 | 怎么读 |
|---|---|---:|---:|---:|---|
| A_task8 | Task 8 | 20/20 | 1.00 [0.839, 1.000] | 86.85 | 短 prompt 下 bowl→plate 全部成功，是 Task 8 基线。 |
| A_task7 | Task 7 | 20/20 | 1.00 [0.839, 1.000] | 75.10 | 短 prompt 下开 stove 全部成功，是 Task 7 基线。 |
| B_task8 | Task 8 | 20/20 | 1.00 [0.839, 1.000] | 97.40 | 结构化 prompt 没降低 Task 8 成功次数，但平均更慢。 |
| B_task7 | Task 7 | 3/20 | 0.15 [0.052, 0.360] | 633.60 | 仅加入完整长程上下文后，独立 Task 7 已明显退化。 |
| C_task8 | Task 8 | 2/20 | 0.10 [0.028, 0.301] | 677.95 | 零训练路由后，Task 8 原始技能大部分丢失。 |
| C_task7 | Task 7 | 0/20 | 0.00 [0.000, 0.161] | 720.00 | 零训练路由没有恢复 Task 7，全部达到 horizon。 |

这里的 SR 是“满足任务谓词的 episode 数 / 20”；越高越好。平均步数包含失败 episode 的完整 horizon，所以 C 的高步数主要表示超时，不表示动作更精细。A/B/C 使用相同起点，故大幅差异不太可能只来自起始状态；但这些数字不能区分是序列长度、位置分布、mask 统计还是文本语义缺失导致动作头失配。

### 4.2 Task 8→Task 7 组合任务

| 指标 | B_composite（full） | C_composite（vision_current） | 怎么读 | 说明边界 |
|---|---:|---:|---|---|
| prefix success | 20/20 = 1.00 | 2/20 = 0.10 | 先完成 Task 8 的次数，越高越好。 | C−B=`-0.90`，说明失败主要已发生在切换前。 |
| full success | 15/20 = 0.75 [0.531, 0.888] | 0/20 = 0.00 [0.000, 0.161] | 依次完成两个任务的主指标，越高越好。 | C−B=`-0.75`；只证明当前 checkpoint 的零训练路由更差。 |
| `P(Task7|Task8)` | 15/20 = 0.75 | 0/2 = 0.00 | 在 prefix 成功的条件下完成 Task 7。 | C 的分母只有 2，估计很不稳定。 |
| Task 8 平均完成步 | 97.40（20 次） | 299.50（2 次） | 只在完成 Task 8 的 episode 上求均值，越低通常越快。 | C 只统计两个成功样本，不能与 B 作稳健速度结论。 |
| 切换后 Task 7 平均步 | 395.67（15 次成功） | 未定义（0 次成功） | 从 Oracle 切换到 Task 7 成功的步数。 | 仅对成功样本求均值，不含失败尾部。 |
| 提前触发 Task 7 谓词 | 0/20 | 0/20 | Task 8 阶段 stove 是否已意外打开。 | 只检查谓词，不能替代完整错误对象行为审查。 |
| 完成 Task 7 后破坏 Task 8 | 0/15 | 无成功样本 | full success 时 bowl 是否仍在 plate 上。 | C 没有 full success，因此无可比较分母。 |

逐项解释：B 的 20 次组合 rollout 都完成了 Task 8，其中 15 次继续完成 Task 7，失败的 5 次均为 `task7_not_completed_after_switch`。C 的 20 次中只有 2 次完成 Task 8，这两次切换后也都没完成 Task 7；其余 18 次是 `task8_not_completed`。因此 C 的组合失败不是单纯的 Oracle 切换问题，而是裁剪后的动作头输入已无法稳定保住第一阶段技能。

### 4.3 完整性与诊断

| 检查 | 结果 | 意义 |
|---|---:|---|
| 唯一 episode | 160/160 | 8 个 condition 各 20 个，没有缺项。 |
| 运行错误 | 0/160 | 成功率差异不是异常退出或服务错误造成的。 |
| 视频可解码 | 320/320 | 每个 episode 的 agent view 与 wrist view 均可用于复核。 |
| resume 幂等性 | 重跑跳过 160/160 | 续跑不会重复已完成的 `(condition, state, seed)`。 |
| prompt/switch 日志一致性 | 全部通过自动断言 | 组合 prefix 成功时只在 Oracle 时刻更新为 Task 7，且不 reset 状态。 |
| `wrong_object_operation` | 未自动判定 | 第一版没有可靠状态谓词；失败记录为 `null` 并带 `requires_video_review=true`，不能把空值解释为“没有误操作”。 |

### 4.4 B 组 LONG_TASK 顺序消融

反序版固定使用下面的长程提示词；独立评测 Task 8 时 `CURRENT_TASK` 仍是 bowl→plate，评测 Task 7 时仍是 turn on stove。

```text
<LONG_TASK>
Task 1: Turn on the stove.
Task 2: Put the bowl on the plate.
</LONG_TASK>
```

| 独立任务 | 原顺序 B | 反序 B | SR 差值（反序−原序） | matched-seed 变化 | exact McNemar p | 怎么读 |
|---|---:|---:|---:|---|---:|---|
| Task 8 | 20/20 = 1.00 | 10/20 = 0.50 [0.299, 0.701] | -0.50 | 10 保持成功；10 成功→失败 | 0.00195 | bowl→plate 从 Task 1 移到 Task 2 后，半数固定起点退化。 |
| Task 7 | 3/20 = 0.15 | 17/20 = 0.85 [0.640, 0.948] | +0.70 | 3 保持成功；14 失败→成功；3 保持失败 | 0.000122 | turn on stove 从 Task 2 移到 Task 1 后，大多数原失败起点恢复。 |

两行结果都使用完全相同的 20 个 `init_state_id/seed=0..19`。McNemar 是针对“同一个 seed 在原序/反序下是否成功”的精确配对检验；小 p 值说明方向一致的翻转很难用随机对称波动解释，但它不衡量效果大小，也不证明具体机制。

| 反序指标 | Task 8 | Task 7 | 说明 |
|---|---:|---:|---|
| 成功样本平均完成步数 | 145.70（10 次） | 90.82（17 次） | 只在成功 episode 内统计，反映成功时的执行速度。 |
| 含失败 horizon 的平均总步数 | 432.85 | 185.20 | 失败记满 720 步，因此同时受成功率和速度影响。 |
| 超时失败 | 10/20 | 3/20 | 所有失败均为任务谓词在 720 步内未完成；运行错误为 0。 |

逐项解释：仅交换长程列表顺序后，原本稳定的 Task 8 丢失了 10 次成功，而原本困难的 Task 7 新增了 14 次成功，且没有任何 seed 出现相反方向的 Task 7 退化。这强烈表明动作头读取完整 Condition 时对 `LONG_TASK` 中的任务位置敏感。当前消融同时交换了绝对 Token 位置、`Task 1/Task 2` 序号和计划先后语义，因此还不能区分究竟是哪一个因素起主导作用。

### 4.5 C 组 CURRENT_TASK block 前置消融

该消融恢复 LONG_TASK 内部正序，只交换两个 block 的先后：

```text
<CURRENT_TASK>
<被评测的当前任务>
</CURRENT_TASK>

<LONG_TASK>
Task 1: Put the bowl on the plate.
Task 2: Turn on the stove.
</LONG_TASK>
```

| 独立任务 | 原 C：LONG→CURRENT | CURRENT-first C | SR 差值 | matched-seed 变化 | exact McNemar p | 怎么读 |
|---|---:|---:|---:|---|---:|---|
| Task 8 | 2/20 = 0.10 | 0/20 = 0.00 [0.000, 0.161] | -0.10 | 18 保持失败；2 成功→失败 | 0.5 | 前置 CURRENT 没有保住原来的两次偶发成功；不一致样本只有 2 个，不能声称稳健退化。 |
| Task 7 | 0/20 = 0.00 | 0/20 = 0.00 [0.000, 0.161] | 0.00 | 20 保持失败 | 1.0 | 前置 CURRENT 没有让任何固定起点恢复。 |

新版本两个任务的 40 个 episode 全部运行到 720-step horizon，失败原因分别为 20 次 `task8_timeout` 和 20 次 `task7_timeout`，运行、marker 与 routing 错误均为 0。80 个双视角视频均可解码。

逐项解释：这个结果排除了一个简单解释——C 的失败不只是因为 `<CURRENT_TASK>` 在完整 prompt 中排在 LONG_TASK 后面。虽然动作头最终只读取视觉与 CURRENT 内容，但 VLM hidden state 会受完整 prompt 的位置编码和上下文顺序影响；前移仍没有消除未经微调的 Condition 分布失配。由于两版动作头的选中 Token 语义相同但其 VLM 表征位置不同，这个实验不能证明 LONG_TASK 对动作头“完全无影响”。

### 4.6 B 组 CURRENT_TASK block 前置消融

该实验与 4.5 的 C 使用逐字符相同的 CURRENT-first prompt，唯一区别是动作头改回 `full` routing。

| 独立任务 | 原 B：LONG→CURRENT | CURRENT-first B | SR 差值 | matched-seed 变化 | exact McNemar p | 怎么读 |
|---|---:|---:|---:|---|---:|---|
| Task 8 | 20/20 = 1.00 | 0/20 = 0.00 [0.000, 0.161] | -1.00 | 20 成功→失败 | 0.00000191 | 所有固定起点都退化，说明 Task 8 的 full 模式也强烈依赖 block 模板顺序。 |
| Task 7 | 3/20 = 0.15 | 0/20 = 0.00 [0.000, 0.161] | -0.15 | 17 保持失败；3 成功→失败 | 0.25 | 没有观察到改善；仅 3 个 discordant pairs，不足以证明稳健下降。 |

两个任务全部运行到 720-step horizon，20 次 `task8_timeout`、20 次 `task7_timeout`，运行错误为 0；80 个双视角视频全部可解码。

| 同一 CURRENT-first prompt | Task 8 | Task 7 | 动作头 Condition |
|---|---:|---:|---|
| B_current_first | 0/20 | 0/20 | 完整 VLM sequence |
| C_current_first | 0/20 | 0/20 | 视觉 Token + CURRENT_TASK 内容 |

逐项解释：B 与 C 在该 prompt 下都落到成功率地板，说明 block 顺序造成的模板分布偏移足以让原本稳定的 B_task8 完全失效。这个表不能证明 `full` 与 `vision_current` 的动作相同或 routing 无效，因为二元成功率在 0 处已经无法反映两者轨迹差异；需要动作相似度、失败轨迹分类或其它未饱和任务才能比较它们。

## 5. 结果解读

本实验支持：

- 路由实现确实改变了动作头 Condition：真实 Qwen processor 下保留两幅图像的 162 个视觉 Token，文本仅保留 `CURRENT_TASK` 内容；checkpoint 单帧 B/C 输出最大绝对差约 0.131，且相同 seed 重复一致。
- 未微调的 C 不是一个可直接部署的改进：独立 Task 8 从 20/20 降至 2/20，独立 Task 7 从 B 的 3/20 进一步降至 0/20，组合 full success 从 B 的 15/20 降至 0/20。
- 结构化完整 prompt 本身也有任务相关影响：B_task8 保持 20/20，而 B_task7 只有 3/20。这说明长程文本干扰值得处理，但简单裁剪不能替代适配训练。
- B 顺序消融显示这种影响具有强烈的位置方向性：排在 `Task 1` 的技能表现更好，移到 `Task 2` 的技能表现更差。该结论覆盖当前两个任务和 prompt 模板，不等价于模型在所有列表中都只执行第一项。
- C block 位置消融没有恢复任何成功，说明只靠把 CURRENT_TASK 放到完整 prompt 前部不足以解决零训练路由问题；适配动作头的 D 组仍是尚未验证的关键变量。
- B block 位置消融把原本 20/20 的 Task 8 降到 0/20，证明 prompt block 顺序不仅影响裁剪后的 C，也会直接破坏 full 模式；模板位置应被视为训练/推理一致性的一部分。

本实验不能说明：

- 不能断言 Condition 隔离原则无效。C 改变了动作头训练时见到的序列长度、位置与 mask 分布；D 未运行，尚不知道微调后能否恢复并超过 B。
- 不能从 `B_task7=3/20` 与 `B_composite` 切换后 15/20 直接推断组合状态“帮助”了 Task 7：两者的机器人/物体状态和历史不同，不是只改变一个变量的比较。
- 顺序消融不能区分列表位置偏置、`Task 1/Task 2` 标签偏置与自然语言计划顺序偏置；需要分别固定标签或固定绝对位置的额外模板才能定位机制。
- C CURRENT-first 的 Task 8 从 2/20 到 0/20 只有两个 discordant seeds，统计证据不足以支持“前置一定更差”；结论限于“未观察到恢复”。
- CURRENT-first 下 B/C 都为 0/20 是成功率地板，不能从任务指标判断两种 routing 是否等价或哪一种更差。
- 不能推广到其它 LIBERO 任务、相反顺序、其它 checkpoint 或真实机器人。

可能的混杂因素与证据边界：当前只有 20 个固定状态，置信区间仍较宽；wrong-object 行为未做人工视频标注；没有记录独立的 stdout/stderr 日志；也未采集动作头 attention、hidden norm 或按 Token 类型的内部诊断。这些缺失不影响主成功率计数，但限制了对“究竟哪种分布偏移导致失败”的机制归因。

## 6. 运行、日志与产物索引

| 类型 | 路径/链接/命令 | 说明 |
|---|---|---|
| experiment | `experiments/long_task_condition_routing_v1/` | 独立实验目录，含配置、评测器、脚本、测试和本报告。 |
| implementation | `starVLA/model/framework/VLM4A/condition_routing.py` | 无参数、strict 的 `full` / `vision_current` 路由实现。 |
| integration | `starVLA/model/framework/VLM4A/QwenGR00T.py` | 训练与推理统一接入，并支持请求级 routing mode。 |
| command | `bash experiments/long_task_condition_routing_v1/scripts/run_formal.sh` | 正式 20-seed A/B/C 入口；支持断点续跑。 |
| command | `bash experiments/long_task_condition_routing_v1/scripts/run_reverse_b.sh` | B 组反序 LONG_TASK 的 2×20 matched-seed 正式入口。 |
| command | `bash experiments/long_task_condition_routing_v1/scripts/run_current_first_c.sh` | C 组 CURRENT-first block 位置消融的 2×20 正式入口。 |
| command | `bash experiments/long_task_condition_routing_v1/scripts/run_current_first_b.sh` | B 组 CURRENT-first block 位置消融的 2×20 正式入口。 |
| config | `experiments/long_task_condition_routing_v1/configs/eval.yaml` | horizon、chunk、hold、seed 数和服务地址。 |
| config template | `experiments/long_task_condition_routing_v1/configs/paths.example.yaml` | 本地路径模板；`paths.local.yaml` 因机器相关而忽略。 |
| resolved config | `outputs/long_task_condition_routing_v1/runs/formal_abc_20seeds/resolved_config.yaml` | 正式运行实际采用的完整配置。 |
| environment | `outputs/long_task_condition_routing_v1/runs/formal_abc_20seeds/environment.json` | Python、依赖、代码 revision 和 checkpoint 记录。 |
| summary | `outputs/long_task_condition_routing_v1/runs/formal_abc_20seeds/summary.json` | 聚合指标、Wilson CI、失败原因和 C−B 差值。 |
| metric table | `outputs/long_task_condition_routing_v1/runs/formal_abc_20seeds/summary.csv` | 每 condition 一行的可分析指标。 |
| action/episode log | `outputs/long_task_condition_routing_v1/runs/formal_abc_20seeds/episodes.jsonl` | 160 个 episode 的 prompt、切换、谓词、失败和视频索引。 |
| invocation log | `outputs/long_task_condition_routing_v1/runs/formal_abc_20seeds/logs/invocations.jsonl` | 正式运行及 resume 调用记录。 |
| videos | `outputs/long_task_condition_routing_v1/runs/formal_abc_20seeds/videos/<condition>/` | 320 个双视角 MP4；失败样本需据此人工复核误操作。 |
| order ablation | `outputs/long_task_condition_routing_v1/runs/formal_reverse_b_20seeds/` | 反序 B 的 `summary.json/csv`、40 条 `episodes.jsonl`、环境、配置、调用日志和 80 个双视角视频。 |
| block-position ablation | `outputs/long_task_condition_routing_v1/runs/formal_current_first_c_20seeds/` | CURRENT-first C 的 `summary.json/csv`、40 条 `episodes.jsonl`、环境、配置、调用日志和 80 个双视角视频。 |
| block-position ablation | `outputs/long_task_condition_routing_v1/runs/formal_current_first_b_20seeds/` | CURRENT-first B 的 `summary.json/csv`、40 条 `episodes.jsonl`、环境、配置、调用日志和 80 个双视角视频。 |
| checkpoint | `playground/Checkpoints/StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt` | A/B/C 共用权重。 |
| stdout/stderr log | 缺失 | 本轮未单独重定向；结构化 episode 与 invocation 日志完整，但无法逐行回看控制台输出。 |
| W&B | 未使用 | 本轮只有推理评测，没有 D 组训练。 |

补充验证：3-seed smoke 位于 `outputs/long_task_condition_routing_v1/runs/smoke_20260722/`，仅用于在正式运行前检查流水线，不作为上述结论的统计样本。
