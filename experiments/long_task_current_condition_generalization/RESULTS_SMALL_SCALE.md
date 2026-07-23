# 实验报告：Teacher Condition 小规模缓存门禁

最后更新：2026-07-23

## 1. 实验目的

在启动 49,046 条全量离线缓存前，用覆盖全部 10 个 LIBERO-Goal 任务的 100 条样本验证：

- 短 prompt、图像预处理和 Condition 抽取与原模型一致；
- 缓存能完整恢复 token 与 hidden；
- 冻结、确定性、分片、resume、reader 和 prompt 诊断满足实施指导。

本阶段没有进行学生训练，也没有生成动作或环境 rollout 指标。

## 2. 实验设置

| 项目 | 设置 | 作用 |
|---|---|---|
| checkpoint | `steps_30000_pytorch_model.pt` | 固定原始 StarVLA 教师 |
| 数据 | LIBERO-Goal，10 tasks × 10 episodes | 每任务都有 decode 与重算覆盖 |
| 样本位置 | 每个入选 episode 的有效区间中点 | 避免只检查 episode 首帧 |
| 有效窗口 | action horizon=8，排除末7帧 | 与训练动作块定义一致 |
| 输入 | primary + wrist，两路 224×224 | 保持训练视角顺序 |
| prompt | checkpoint 原始 CoT + 数据集短任务 | 不使用长 prompt 生成教师 |
| Condition | Qwen最后一层 task正文，`[N,2048]` | 动作头实际 cross-attention 空间 |
| dtype | bfloat16 | 控制磁盘体积并保持模型原精度 |
| encoding batch | 16 | 写入metadata，重算恢复相同batch分组 |
| shard | 1000 records上限 | 小实验实际为1个shard |
| 随机增强 | 无 | 保证同一样本可复算 |

## 3. 结果

| 验收项 | 结果 |
|---|---:|
| 索引/缓存覆盖 | 100/100，sample IDs严格相等 |
| 每任务记录 | 10 |
| Condition维度 | 2048 |
| token数范围 | 4–9 |
| 平均token数 | 7.2 |
| finite检查 | 100/100通过 |
| decode检查 | 每任务10/10通过 |
| 随机重算 | 100/100 |
| 重算最大绝对差 | 0.0 |
| token IDs重算一致 | 100/100 |
| Teacher trainable参数 | 0 |
| batch padding | `[8,9,2048]` + `[8,9]` mask，通过 |
| resume复跑 | 跳过100/100，不重新加载模型 |
| 测试 | 新旧实验合计30/30通过 |

提交绑定版本的缓存运行约 23.6 秒；resume 运行显示 `processed=0`、
`resumed_records=100`。机器有约 10 TB 可用空间，小缓存保守估算只需 4.9 MB
（含安全系数）。

关键 hash：

| 对象 | SHA-256 |
|---|---|
| checkpoint | `26b36799a702ca920467c987096a8ccb5f476c6965af6c7f2fd419ecb6893bf2` |
| processor | `c4caaa319816a4c6d1e1e98b1526a1e0791f3e7ccada78031b97b8a137597295` |
| tokenizer | `e46b88e58c2a23a5b48d213ceab2a38f9352dfc2c81c765df0d40c5babf2e0e1` |
| image transform | `e9383c1b3ba3f07c56a8bc4f593be4f1e4742e4a29471b2abda2effd73b24521` |
| small index | `0521ef03338dea6bc2f31f6d79e74eb5930d7eb38140eb6037e4265caf8b2407` |
| full index | `d496293cd96c21cb347518bd421633884e365a72dc782bed8db957ab099e5988` |

## 4. Prompt诊断

10 个任务的短 prompt 与结构化长 prompt 都有 128 个视觉 token，且视觉 token
位置逐项一致；结构化 prompt 只增加文本长度。

Teacher/Student 正文 token 数对 10 个任务都一致，但 token IDs 并非逐项一致：
每个任务的第一个词不同。例如 Task 0 的 teacher 首 token 为 `2182`（带前导空格的
` put`），student 首 token 为 `628`（换行后的 `put`），其余 token 相同。

这说明：

- 当前离线 Teacher Condition 缓存本身是准确、可复算的；
- 后续把 Condition 用到 student 时，不能假设 teacher/student token ID 逐项相等；
- 目前所有任务 token 数相同，因此可按正文相对位置做第一版对齐，但训练实现仍应
  显式读取两侧 token 数和 decode 诊断，不能静默假设。

## 5. 产物

- 小索引：`outputs/long_task_current_condition_generalization/indexes/libero_goal_small.jsonl`
- 全索引：`outputs/long_task_current_condition_generalization/indexes/libero_goal_full.jsonl`
- 小缓存：`outputs/long_task_current_condition_generalization/cache_small/`
- 小缓存验证：`outputs/long_task_current_condition_generalization/validation/small_cache.json`
- 模型检查：`outputs/long_task_current_condition_generalization/inspection/teacher_path.json`

小规模门禁全部通过，因此已允许启动全量缓存。全量完成前不得把
`cache_full/` 标记为可用数据集；唯一完成标志是该目录的 `_SUCCESS`。
