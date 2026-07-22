# 实验报告：StarVLA Condition隔离D组 Step 1–2

最后更新：2026-07-22

## 0. 读者速览

- 本报告回答：保持VLM完整hidden sequence、只屏蔽动作头对LONG_TASK的直接cross-attention，能否降低未经训练的路由分布偏移。
- 被测系统：`Qwen2.5-VL-GR00T-LIBERO-4in1` checkpoint，LIBERO Goal Task 8与Task 7。
- Step 1已完成`vision_current_masked`，训练/推理共用实现，指引列出的10类测试全部通过，并增加1个真实action-head共享flow回归测试。
- Step 2共完成`4 routes × 2 tasks × 20 seeds = 160`个无训练episode，errors=`0/160`。
- Task 8结果为C1=`3/20`、C2=`2/20`、C3=`2/20`、C4=`3/20`；Task 7四组均为`0/20`。
- 一句话结论：mask routing保持了位置统计，但无训练时仍无法恢复短任务能力；按指引的优先规则，后续D训练起点选择C4。

## 1. 实验目的

- 工程问题：新增`vision_current_masked`，使动作头只读取视觉token、CURRENT_TASK正文以及可选的结束标签，同时不压缩或重排hidden。
- 实验问题：比较compact/masked与是否包含`</CURRENT_TASK>`结束标签的四种无训练路由。
- 本阶段不回答：D1/D2训练是否有效、组合任务成功率、LONG_TASK顺序鲁棒性；这些属于Step 3以后，均未运行。

## 2. 背景与术语

完整结构化prompt先由Qwen2.5-VL处理，因此CURRENT_TASK表示仍可以吸收前面的LONG_TASK信息。路由只控制GR00T动作头能直接cross-attend到哪些VLM位置。

| 术语 | 白话解释 | 本实验中的作用 |
|---|---|---|
| compact routing | 抽取可见token后重新拼接、重新padding。 | C1/C2使用；会改变动作头condition长度和位置。 |
| masked routing | 保持完整hidden不动，只把不可见位置的动作头mask设为false。 | C3/C4使用；用于隔离“位置变化”和“可见内容变化”。 |
| full教师 | 同一观测、同一request seed下，用短prompt和`full` routing得到的动作。 | 提供action MSE、余弦相似度和第一动作差异参照。 |
| success rate | 环境谓词连续满足10步的次数/20个rollout。 | 主指标；高于离线动作相似度。 |
| visible tokens | 动作头cross-attention mask为true的位置数。 | 验证LONG/chat/padding确实不可见。 |

## 3. 实验设置

| 项目 | 设置 | 这是什么 | 为什么重要 | 注意事项 |
|---|---|---|---|---|
| 代码基线 | branch `initial/libero-composition-20260722`，V1 commit `22f486a` | 本次改动开始前的版本。 | 固定V1兼容基线。 | 本报告对应其后的D组改动。 |
| 模型 | Qwen2.5-VL-3B + GR00T DiT-B | 视觉语言骨干和动作头。 | masked只影响二者之间的condition mask。 | 未新增special token、VLM或可训练路由参数。 |
| checkpoint | `playground/Checkpoints/StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt` | 固定原始权重。 | Step 2必须是无训练比较。 | 四组加载同一权重。 |
| prompt | LONG_TASK在前、CURRENT_TASK在后，Task 8→Task 7正序 | 结构化长任务输入。 | 固定文本内容，只比较路由。 | 教师使用对应短prompt。 |
| C1/C2 | `vision_current_compact`，结束标签false/true | 压缩后路由。 | 提供V1式compact对照。 | legacy `vision_current`仍严格映射到C1语义。 |
| C3/C4 | `vision_current_masked`，结束标签false/true | 原位置mask路由。 | 检验保持位置是否减小偏移。 | hidden对象、长度、顺序均不变。 |
| tasks | Task 8 `Put the bowl on the plate.`；Task 7 `Turn on the stove.` | 两个独立LIBERO任务。 | 是后续组合Task 8→Task 7的基本能力门禁。 | 本阶段不跑组合任务。 |
| trials | 每condition 20，合计160 | 独立闭环rollout数量。 | 所有condition有相同分母。 | horizon=720，action chunk=8，hold=10。 |
| seeds | `20250717..20250736`，绑定init state `0..19` | 随机性和初始状态控制。 | condition间做matched-seed比较。 | 每次候选/教师请求也共享request seed。 |
| 硬件 | GPU 1跑Task8，GPU 2跑Task7；均为RTX 4090 D | 双服务并行推理。 | 降低总耗时且同task四组在同一GPU。 | GPU 0的既有用户进程未改动。 |
| 日志 | 本地JSONL；W&B关闭；正式run不保存视频 | 逐episode和逐请求原始记录。 | 可复查所有动作诊断并断点续跑。 | 无视频，因此失败行为不能做视觉归因。 |

实际正式运行入口为`condition_routing_d.evaluator`；Task8/Task7分别连接端口5561/5562，完成后由`condition_routing_d.merge_runs`合并。

## 4. 实验结果

### 4.1 Step 1工程验收

| 验收项 | 结果 | 怎么读 |
|---|---:|---|
| 指引10类单元测试 | `10/10`通过 | 覆盖shape、原位置、LONG/CURRENT/vision/padding、full回归、梯度、冻结教师、共享flow随机条件。 |
| V1+D测试总数 | `23/23`通过 | 12个V1回归测试和11个D测试同时通过。 |
| 真实Qwen tokenizer | 通过 | Task8序列长257；C3可见169，C4可见173；LONG与chat tail不可见。 |
| checkpoint单帧 | 通过 | C1–C4均输出finite `(1,8,7)`动作；full同seed重复max abs diff=`0.0`。 |
| 参数与词表 | 无新增 | 路由函数无参数，不调用`add_special_tokens`或`resize_token_embeddings`。 |

### 4.2 Step 2闭环主结果

| Condition | Task 8 | Task 7 | Mean steps T8/T7 | Teacher MSE T8/T7 | Cosine T8/T7 | First-action MAE T8/T7 |
|---|---:|---:|---:|---:|---:|---:|
| C1 compact正文 | 3/20 | 0/20 | 650.85 / 720.00 | 0.030241 / 0.015367 | 0.706284 / 0.844627 | 0.110259 / 0.066217 |
| C2 compact正文+end | 2/20 | 0/20 | 677.30 / 720.00 | 0.027003 / 0.016664 | 0.750152 / 0.872460 | 0.097126 / 0.066672 |
| C3 masked正文 | 2/20 | 0/20 | 675.80 / 720.00 | 0.028632 / 0.014893 | 0.696057 / 0.860975 | 0.106159 / 0.064607 |
| C4 masked正文+end | 3/20 | 0/20 | 648.70 / 720.00 | 0.030828 / 0.016783 | 0.709658 / 0.883095 | 0.111282 / 0.067218 |

成功率是主指标：例如C4_task8的`3/20=0.15`表示20个固定初始状态中成功3次、失败17次；Task7的`0/20`表示没有一个路由达到独立任务能力门禁。Mean steps把失败按720计入，所以越低通常表示成功更多或更早。

Teacher MSE和First-action MAE越低、Cosine越高，表示候选动作更接近短prompt/full教师；它们基于候选自身闭环轨迹上的每次请求，合计13,836次配对。它们是诊断指标，不保证环境成功：例如C4_task7余弦最高（0.883095），仍为0/20。

### 4.3 Token与路由分解

| Task | 原序列长度 | C1/C3可见 | C2/C4可见 | Vision | CURRENT正文 | End增量 |
|---|---:|---:|---:|---:|---:|---:|
| Task 8 | 257 | 169 | 173 | 162 | 7 | 4 |
| Task 7 | 255 | 167 | 171 | 162 | 5 | 4 |

masked模式下原序列长度保持257/255，只有169/173或167/171个位置对动作头可见。真实Qwen tokenizer把结束标签末尾`>`与CoT模板紧随的`.`合并为一个`>.` token，因此end版本不可避免包含这个合并token，但没有开放后续chat token。

### 4.4 路由选择

按两个task合计，C1和C4均为`3/40`成功，C2和C3均为`2/40`。依据指引“优先masked + CURRENT正文 + 结束标签，除非另一版本明确更好”的规则，选择 **C4** 作为后续D训练起点。这里的选择来自结构优先级和成功数并列，不代表C4的教师MSE最佳；四组整体都远低于18/20独立任务门禁。

## 5. 结果解读

本实验支持：

- `vision_current_masked`工程实现满足“不压缩、不重排、只改mask”的要求，并可被训练/推理共同调用。
- 保持原位置本身不足以在无训练条件下恢复能力；Task7四组均0/20，Task8最多3/20。
- 结束标签的影响依赖路由和任务，不能从动作相似度单独推断成功率。
- C4是合理的D训练起点，因为它满足目标结构，并在成功数上与本轮最高值并列。

本实验不能说明：

- C4经过D1/D2训练后一定优于C1/C2/C3；训练尚未运行。
- 模型是否能完成Task 8→Task 7组合任务；组合评测按指引尚未解锁。
- 哪些具体物体误操作导致失败；正式run未保存视频，且未启用cross-attention权重debug。

可能的混杂因素：

- V1报告中的legacy `C_task8`为2/20，本次C1为3/20；共同成功seed为7/17，本次另有seed16翻转。路由级单元测试和同进程full回归均严格通过，因此该1个episode差异按跨进程/GPU闭环数值扰动处理，不据此声称C1提升。
- Task8和Task7分别运行在GPU 1/2，但同一task内部四组始终在同一服务、同一GPU、同一20 seeds上比较。
- 未记录velocity MSE和cross-attention权重；需要训练阶段或专用debug artifact才能补充，不能从action chunk指标反推。

## 6. 运行、日志与产物索引

| 类型 | 路径/链接/命令 | 说明 |
|---|---|---|
| implementation | `starVLA/model/framework/VLM4A/condition_routing.py` | full/compact/masked共用路由与token统计。 |
| model integration | `starVLA/model/framework/VLM4A/QwenGR00T.py` | 训练和推理共用路由；推理可返回诊断。 |
| tests | `experiments/long_task_condition_routing_d/tests/test_masked_routing.py` | 第二版指引10类测试。 |
| config | `experiments/long_task_condition_routing_d/configs/eval.yaml` | horizon、seed、hold、端口等设置。 |
| tracked metric table | `experiments/long_task_condition_routing_d/results/step2_summary.csv` | 可提交的8-condition摘要。 |
| output root | `outputs/long_task_condition_routing_d/runs/step2_c1_c4_20seeds/` | 合并后的正式160-episode run。 |
| episode log | `outputs/long_task_condition_routing_d/runs/step2_c1_c4_20seeds/episodes.jsonl` | 160条，唯一key完整，errors=0。 |
| request log | `outputs/long_task_condition_routing_d/runs/step2_c1_c4_20seeds/requests.jsonl` | 13,836条候选/教师配对诊断。 |
| summary | `outputs/long_task_condition_routing_d/runs/step2_c1_c4_20seeds/summary.json` | 完整精度聚合与选择结果。 |
| checkpoint | `playground/Checkpoints/StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt` | 固定无训练权重。 |
| video | 缺失（正式run使用`--no-save-video`） | 不影响成功谓词和动作统计，但限制失败视觉归因。 |
| W&B | 未使用 | 本阶段按约定只写本地日志。 |
