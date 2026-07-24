# 实验报告：LIBERO-Goal Teacher Condition 全量缓存验收

最后更新：2026-07-24

## 0. 读者速览

- 本报告验证冻结 StarVLA 短 prompt 教师生成的全量 Condition 缓存是否完整、可读、可复算。
- 全量索引和缓存均为 `49,046` 条，sample ID 集合逐项相等；50 个 shard 均存在，`_SUCCESS` 已生成。
- 全部 49,046 条记录均通过 task decode、shape 和 finite 检查；五类关键 SHA-256 独立重算全部一致。
- 随机选择 100 条目标样本，恢复其所属原始 batch 后实际重算 1,536 条，目标 Condition 最大绝对差为 `0.0`。
- 一句话结论：该全量缓存通过当前指导规定的硬门禁，可作为后续学生训练的数据源；这不等于学生对齐方案或训练效果已经验证。

## 1. 实验目的

- 工程问题：确认离线缓存没有缺失、重复、损坏、版本漂移或不可复算样本。
- 验证假设：相同 checkpoint、processor、图像变换、sample index 和原始 batch 分组下，缓存 Condition 应与重新前向逐元素一致。
- 本实验不回答：如何训练学生模型、采用逐 token 还是 pooling 对齐，以及对齐后能否改善长程任务成功率。

## 2. 背景与术语

Teacher Condition 是 Qwen2.5-VL 最后一层中属于原始短任务正文 token 的表示，shape
为 `[N_current,2048]`。它未经 projector，直接处在 GR00T 动作头
cross-attention 使用的空间中。

| 术语 | 白话解释 | 在本报告中为什么重要 |
|---|---|---|
| sample index | 固定每条 `(task, episode, frame)` 的清单。 | 定义缓存应覆盖的精确全集。 |
| shard | 将多条记录合并保存的分片文件。 | 避免每个样本一个文件，并支持断点续跑。 |
| manifest | 缓存的记录数、分片和版本元数据。 | reader 用它检查完整性和版本匹配。 |
| `_SUCCESS` | 只有缓存集合与索引严格相等后才写入的完成标志。 | 缺失时不得将缓存用于训练。 |
| recompute | 重新加载图像并运行冻结教师，与缓存比较。 | 检查缓存是否可由声明的模型路径复现。 |

## 3. 实验设置

| 项目 | 设置 | 这是什么 | 为什么重要 | 注意事项 |
|---|---|---|---|---|
| 代码 | commit `69f592da61ddc7a65736ecdad9fd4bf0093a62fd`，dirty=false | 生成缓存的实现版本。 | 固定 token 定位、解码和存储语义。 | 后续代码变更不会自动更新已有缓存。 |
| checkpoint | `steps_30000_pytorch_model.pt` | 冻结 StarVLA 教师权重。 | Condition 数值直接由它决定。 | SHA-256 已独立复核。 |
| 数据 | LIBERO-Goal 10 tasks，428 episodes | 两路相机演示数据。 | 定义任务和 observation 范围。 | action horizon=8，因此每个 episode 末7帧排除。 |
| 样本数 | 49,046 | 具有完整未来8步动作窗口的基础帧。 | 是覆盖检查的分母。 | 本缓存不保存动作窗口本身。 |
| Prompt | checkpoint 原始 CoT + `meta/tasks.jsonl` 短任务 | Teacher 的文本输入。 | 不把 student LONG_TASK 混入教师目标。 | 任务文本保持数据集小写形式。 |
| Condition | layer=-1、dim=2048、bfloat16、projected=false | 动作头前的 task正文 token 表示。 | 是后续表示对齐的教师目标。 | token数随任务为4–9。 |
| 图像 | primary→wrist；ffmpeg RGB24；PIL resize 224×224；无随机增强 | 确定性图像预处理。 | 随机增强会使离线目标不稳定。 | 图像变换 hash 已复核。 |
| encoding batch | 16 | 生成 hidden 时的原始 batch 分组。 | BF16/SDPA 数值可能受 padding batch 形状影响。 | 重算按原分组恢复，不能任意重新组 batch。 |
| 随机抽样 | seed `20260723`，目标100条 | 重算样本的固定选择。 | 使验收可重复。 | 目标分布在96个原始 batch，共需编码1,536条。 |
| 硬件 | NVIDIA GeForce RTX 4090 D，GPU 1 | 缓存和重算设备。 | 影响运行时间及低精度数值路径。 | 未比较跨GPU架构误差。 |

关键验收命令：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. \
/media/liang/12T/shared/conda_envs/basic_env/bin/python \
experiments/long_task_current_condition_generalization/scripts/validate_teacher_cache.py \
  --index outputs/long_task_current_condition_generalization/indexes/libero_goal_full.jsonl \
  --cache outputs/long_task_current_condition_generalization/cache_full \
  --output outputs/long_task_current_condition_generalization/validation/full_cache.json \
  --recompute-count 100
```

## 4. 实验结果

### 4.1 总体验收

| 指标 | 结果 | 怎么读 | 说明了什么 | 不能说明什么 |
|---|---:|---|---|---|
| 索引/缓存覆盖 | `49,046/49,046` | 所有应缓存的 sample ID 都存在。 | 没有缺失或额外记录。 | 不单独证明 tensor 数值正确。 |
| shard | manifest=50，磁盘=50 | 两边分片数完全一致。 | 没有 manifest 指向缺失 shard。 | 不代表每个 tensor 可复算。 |
| `_SUCCESS` | 存在 | writer 已通过集合相等门禁。 | 缓存完成而非中断状态。 | 仍需独立验证，不能只信标志文件。 |
| decode/finite | `49,046/49,046` | 每条 task token 可还原原任务，Condition 无 NaN/Inf。 | token 定位和基础数值完整性通过。 | 不衡量表示是否适合学生训练。 |
| Condition shape | `[N,2048]`，`N=4..9`，均值7.324 | 每条保留 token 级表示。 | 未错误池化成单向量，维度一致。 | token语义对齐仍需学生侧处理。 |
| 随机重算 | `100/100`，max abs diff=`0.0` | 100个目标逐元素等于缓存；越接近0越好。 | 声明的同批处理路径可精确复现。 | 不是对49,046条全部重新前向。 |
| token IDs重算 | `100/100` | 重算任务 token IDs 全相等。 | tokenizer和正文定位没有漂移。 | 不表示teacher/student首token ID相同。 |
| 哈希 | `5/5`一致 | checkpoint、processor、tokenizer、图像变换、索引均匹配manifest。 | 没有发现版本或输入定义漂移。 | 不覆盖CUDA/驱动等所有环境因素。 |
| 回归测试 | `30/30`通过 | 新缓存测试及V1/D路由测试同时通过。 | 新接口未破坏已有路由单测。 | 单测不能替代实际训练评测。 |

### 4.2 每任务覆盖

| task_index | 任务 | 缓存/decode通过 |
|---:|---|---:|
| 0 | put the bowl on the plate | 4,220/4,220 |
| 1 | put the wine bottle on the rack | 5,972/5,972 |
| 2 | open the top drawer and put the bowl inside | 6,905/6,905 |
| 3 | put the cream cheese in the bowl | 3,923/3,923 |
| 4 | put the wine bottle on top of the cabinet | 4,675/4,675 |
| 5 | push the plate to the front of the stove | 4,759/4,759 |
| 6 | turn on the stove | 4,104/4,104 |
| 7 | put the bowl on the stove | 4,518/4,518 |
| 8 | put the bowl on top of the cabinet | 4,252/4,252 |
| 9 | open the middle drawer of the cabinet | 5,718/5,718 |

十个任务合计49,046条。各任务分母不同来自episode数量和轨迹长度不同，不应将数量差
解释为任务能力或数据质量差异。

### 4.3 存储、运行与诊断

- 50个 shard 的 tensor 数据合计 `1,509,230,798` bytes；整个 cache 目录为
  `1,512,140,795` bytes（约1.41 GiB）。
- 全量生成耗时 `1,680.49` 秒，约28.0分钟；启动前保守估算约2.01 GB，安全系数后
  要求2.41 GB，当时可用空间约10.0 TB。
- 短/结构化 prompt 在十个任务上均有128个视觉token且位置相同。
- Teacher/Student正文token数在十个任务上相同，但首token ID均不同，来源是短
  prompt中的前导空格与结构化prompt中的换行上下文。后续不能把“token数相同”误写成
  “token IDs逐项相同”。

## 5. 结果解读

本实验支持：

- 全量缓存满足当前指导定义的完整性、可读性、版本一致性和抽样可复算门禁。
- `cache_full/` 可以作为后续学生训练的只读 Teacher Condition 数据源。
- reader 应继续按 `sample_id` 读取并使用 ragged padding mask，不能假设所有任务
  token数固定。

本实验不能说明：

- Condition监督一定能提高 Task 8→Task 7 或其它长程任务成功率；尚未训练学生。
- 逐相对位置对齐一定优于pooling或其它对齐方式；首token ID差异仍需训练设计处理。
- 跨checkpoint、processor版本、GPU架构或不同batch分组仍会保持逐元素零误差。

可能的混杂因素：

- 数值重算覆盖100个随机目标而非49,046条全部重算；全量其余样本使用
  decode/shape/finite和hash检查。
- stdout/stderr未单独保存为日志文件；结构化`cache_run.json`和
  `full_cache.json`完整，但无法逐行回看控制台输出。

## 6. 运行、日志与产物索引

| 类型 | 路径/链接/命令 | 说明 |
|---|---|---|
| experiment | `experiments/long_task_current_condition_generalization/` | 实现、配置、测试和报告 |
| config | `experiments/long_task_current_condition_generalization/configs/cache.yaml` | 缓存参数 |
| full index | `outputs/long_task_current_condition_generalization/indexes/libero_goal_full.jsonl` | 49,046条稳定索引 |
| cache | `outputs/long_task_current_condition_generalization/cache_full/` | 50 shards、manifest和`_SUCCESS` |
| cache summary | `outputs/long_task_current_condition_generalization/cache_full/cache_run.json` | 耗时、空间门禁和完整metadata |
| validation | `outputs/long_task_current_condition_generalization/validation/full_cache.json` | 本次机器可读验收结果 |
| inspection | `outputs/long_task_current_condition_generalization/inspection/teacher_path.json` | 模型Condition链路检查 |
| checkpoint | `playground/Checkpoints/StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt` | 冻结教师权重 |
| stdout/stderr | 缺失 | 未单独重定向，不影响结构化验收，但缺少逐行控制台档案 |
| W&B | 未使用 | 本阶段无训练 |
| video | 不适用 | 离线缓存验收，不产生rollout视频 |
