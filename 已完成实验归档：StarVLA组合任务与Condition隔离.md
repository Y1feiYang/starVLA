# 已完成实验归档：StarVLA 组合任务与 Condition 隔离

最后更新：2026-07-23

## 1. 归档范围

本文件取代以下三份阶段性指导文档：

- `跨项目复现实验指导.md`
- `StarVLA长程任务子任务Condition隔离：第一版实现指引.md`
- `第二版指引：StarVLA Condition隔离D组适配训练.md`

这些指导对应的已执行工作已经固化为代码、配置、测试和实验报告，不再需要继续把
“待办方案”与“已完成事实”混在一起维护。原文件在 Git 历史中仍可恢复。

从 2026-07-23 起，停止第二版 D 组的 Step 3–8，不再进行 D1/D2/D3
Condition-routing 适配训练、教师动作蒸馏或 VLM 末层解冻。新的研究路线以
`离线提前运行教师模型并缓存 Teacher Condition：Codex 实施指导.md` 为准。

## 2. 已完成实验一：LIBERO 短任务组合

目标是判断 StarVLA 已掌握的两个 LIBERO-Goal 短任务能否在同一 episode 内稳定
串联，并分离长 prompt、物体状态和机器人姿态带来的影响。

已完成内容：

- 建立独立的组合任务评测目录、三组组合 BDDL、顺序状态机、断点续跑、结构化
  JSONL、视频保存和结果汇总。
- 对 `goal_bowl_plate_then_stove` 运行 13 个 condition × 20 个配对 seed，共
  260 个有效 episode；运行错误为 0，520 个双视角视频均通过解码检查。
- 单任务 A/B 均为 `20/20`，直接长指令组合 C3 为 `0/20`，
  `CompositionGap=1.0`。
- 完成 A 后保留机器人姿态的 C4.1 为 `8/20`；相同物体状态下恢复 home pose 的
  C8 为 `20/20`，说明机器人姿态是显著因素。
- 在相同 robot-home 状态下，短 B prompt 的 C8 为 `20/20`，显式描述 A 已完成的
  C7 为 `6/20`，证明旧任务文本也会改变动作行为。

权威报告与入口：

- `experiments/libero_composition/RESULTS.md`
- `experiments/libero_composition/README.md`
- `experiments/libero_composition/DISCOVERY_REPORT.md`
- `experiments/libero_composition/PROGRESS.md`

## 3. 已完成实验二：Condition 隔离 V1

目标是在不修改 checkpoint 的条件下，比较动作头读取完整 VLM sequence 与只读取
视觉 token + `CURRENT_TASK` token 的表现。

已完成内容：

- 实现无参数、严格校验的 `full`、`vision_current` /
  `vision_current_compact` 路由，训练 `forward()` 与推理
  `predict_action()` 共用实现。
- 完成 A/B/C 主实验、B 组 LONG_TASK 顺序反转、C 组 CURRENT_TASK 前置和 B 组
  CURRENT_TASK 前置消融。
- 主实验 8 个 condition × 20 seeds，共 160 个 episode；运行错误为 0。
- 短 prompt 基线 Task 8/7 均为 `20/20`；结构化 full 的 B_task8 为 `20/20`，
  B_task7 为 `3/20`；零训练 compact 隔离的 C_task8 为 `2/20`，
  C_task7 为 `0/20`。
- B 组 LONG_TASK 从 Task 8→7 改为 Task 7→8 后，Task 8 从 `20/20` 降至
  `10/20`，Task 7 从 `3/20` 升至 `17/20`，表明 full Condition 对列表位置高度
  敏感。
- CURRENT_TASK block 前置时，B 与 C 的 Task 8/7 都落到 `0/20`，说明训练/推理
  prompt 模板位置一致性不可忽略。

结论是：路由在工程上正确生效，但未经适配会造成严重输入分布偏移；这些结果不能
解释为“Condition 隔离原则无效”。

权威报告与入口：

- `experiments/long_task_condition_routing_v1/RESULTS.md`
- `experiments/long_task_condition_routing_v1/README.md`
- `starVLA/model/framework/VLM4A/condition_routing.py`
- `starVLA/model/framework/VLM4A/QwenGR00T.py`

## 4. 已完成实验三：D 组 Step 1–2

第二版指导原计划继续做适配训练，但实际只完成并验收 Step 1 和 Step 2。

已完成内容：

- 新增 `vision_current_masked`：保持完整 hidden sequence 的长度、顺序和位置不变，
  只用 action-head cross-attention mask 隐藏 LONG_TASK、chat tail 和 padding。
- 比较四个无训练路由：C1 compact 正文、C2 compact 正文+结束标签、C3 masked
  正文、C4 masked 正文+结束标签。
- 单元与回归测试共 `23/23` 通过；正式实验 4 routes × 2 tasks × 20 seeds，共
  160 个 episode，运行错误为 0，并记录 13,836 次候选/短 prompt 教师配对请求。
- Task 8 的 C1/C2/C3/C4 分别为 `3/20`、`2/20`、`2/20`、`3/20`；Task 7
  四组均为 `0/20`。保持位置统计仍不足以在无训练时恢复短任务能力。
- 按当时指导的结构优先级曾选择 C4 作为后续训练起点；该选择现仅作为历史实验
  结论保留，不再触发后续训练。

权威报告与入口：

- `experiments/long_task_condition_routing_d/RESULTS_STEP1_STEP2.md`
- `experiments/long_task_condition_routing_d/README.md`
- `experiments/long_task_condition_routing_d/results/step2_summary.csv`

## 5. 明确废弃的未执行范围

以下内容没有完成，也不再属于当前路线：

- D1：只使用原始动作损失进行 routing 适配。
- D2：加入短 prompt 教师动作/速度蒸馏。
- D3：少量解冻 VLM 末层。
- D 组的渐进式 full→masked 训练、独立任务门禁、顺序鲁棒性训练后评测和组合任务
  训练后评测。

没有生成这些阶段对应的 checkpoint、W&B run 或训练结果；后续文档不得把它们写成
已完成实验。

## 6. 当前路线

当前工作转向：冻结原始短 prompt 教师模型，离线计算并缓存动作头实际消费的
CURRENT task text Condition。缓存只包含任务正文 token 的 VLM 最后一层表示和
必要元数据，不缓存动作、flow-matching 噪声、时间步或长 prompt 表示。

实施、验证和验收标准见：

- `离线提前运行教师模型并缓存 Teacher Condition：Codex 实施指导.md`
