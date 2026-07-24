# 实验报告：StarVLA-GR00T Current-Task Condition Adapter 验收

最后更新：2026-07-24

## 0. 读者速览

- 本报告验证在VLM Condition与GR00T动作头之间加入逐Token残差Adapter后，是否保持旧模型默认行为。
- Adapter维度由真实Qwen2.5-VL读取为2048，bottleneck为256，共1,054,976个参数。
- 真实旧checkpoint可加载；同帧、同short prompt、同seed的修改前后动作逐元素完全相同，最大误差为0。
- 54/54项新旧单元测试通过；Teacher缓存、Student、Adapter和动作头均处于同一2048维空间。
- 一句话结论：模型侧接口已通过当前验收，可供后续Student输入和训练代码接入，但尚未训练Adapter。

## 1. 实验目的

- 工程问题：只修正Student VLM输出中的CURRENT_TASK正文Token，同时保持视觉、LONG_TASK、padding和序列位置不变。
- 验证假设：零初始化残差Adapter、默认禁用和mask缺失三种情况不会改变已发布checkpoint行为。
- 本实验不回答：Student Prompt/Mask如何生成、Adapter训练是否改善长程任务成功率、Condition loss权重如何选择。

## 2. 背景与术语

| 术语 | 白话解释 | 在本报告中为什么重要 |
|---|---|---|
| Condition | Qwen最后层输出、直接进入GR00T cross-attention的`[B,S,D]`表示。 | Adapter必须在同一空间工作，不能新增projector。 |
| CURRENT_TASK mask | 最终多模态序列坐标中属于当前任务正文的位置。 | 只有这些位置允许被修改。 |
| action condition mask | 动作头允许读取的位置。 | 后续用于屏蔽LONG_TASK和无关模板Token。 |
| zero-init | Adapter最后一个up projection初始化为全零。 | 新模块初始时是严格恒等映射。 |
| pooled loss | 分别对Student/Teacher有效Token做均值后对齐。 | 当前Teacher/Student首Token ID不同，不能默认使用tokenwise。 |

## 3. 实验设置

| 项目 | 设置 | 这是什么 | 为什么重要 | 注意事项 |
|---|---|---|---|---|
| 代码 | `feat/current-task-condition-adapter`，基线`main@fda67c1` | 修改前后代码版本。 | 用独立未修改worktree做真实跨版本比较。 | 对应提交以该分支Git历史为准。 |
| 模型 | `Qwen_GR00T` + `CurrentTaskConditionAdapter` | Qwen2.5-VL和FlowmatchingActionHead之间的残差模块。 | 是本次唯一新增的表示变换。 | 动作头内部未修改。 |
| checkpoint | `steps_30000_pytorch_model.pt` | 已发布的LIBERO-4in1旧权重。 | 原权重不含Adapter参数，是兼容性的真实测试。 | checkpoint hash沿用缓存manifest的`26b36799...9bf2`。 |
| 样本 | `libero_goal/task_00/episode_000000/frame_000052` | 两路真实相机图像和短任务。 | 检查真实processor、VLM、动作头全链路。 | 只做1条回归，不是任务成功率评测。 |
| seed | `20260724` | 固定GR00T推理噪声。 | 保证修改前后动作可逐元素比较。 | 两次进程均在predict前重置全部RNG。 |
| Adapter | hidden=2048、bottleneck=256、dropout=0、up=0 | 逐TokenLayerNorm→down→GELU→up残差。 | 保证shape不变和初始恒等。 | 没有gate或self-attention。 |
| routing | 真实回归为`full` | 动作头读取原short prompt完整有效序列。 | 与发布checkpoint默认行为相同。 | 外部最终坐标mask禁止与compact route混用。 |
| 硬件 | NVIDIA GeForce RTX 4090 D，GPU 1，BF16 | 真实checkpoint运行设备。 | 决定低精度和SDPA数值路径。 | 环境无flash-attn，使用SDPA fallback。 |

关键命令见本目录`README.md`。

## 4. 实验结果

| 指标 | 结果 | 怎么读 | 说明了什么 | 不能说明什么 |
|---|---:|---|---|---|
| 新旧回归测试 | `54/54`通过 | 20项Adapter新测试加34项既有缓存/routing测试全部通过。 | 新接口和旧路由单测未发现回归。 | 单测不等于正式训练。 |
| 修改前后真实动作 | max abs=`0.0`，SHA-256相同 | 同checkpoint、帧、prompt、seed的`[1,8,7]`动作逐元素一致。 | 默认禁用Adapter保持发布模型行为。 | 只覆盖一个short-prompt样本。 |
| enabled+mask=None | 相对disabled max abs=`0.0` | 即使本次请求要求启用Adapter，没有current mask仍走恒等路径。 | mask缺失向后兼容通过。 | 不验证非零Adapter。 |
| zero-init+6-token mask | 动作max abs=`0.0`，Condition delta=`0.0` | 真实6个任务正文位置经过零初始化Adapter后数值不变。 | 零初始化恒等成立。 | 训练后Adapter会有非零delta。 |
| 非零Adapter位置隔离 | 选中max delta=`0.01957899`；非选中=`0.0` | 人工令up非零后，4096/4096个选中标量改变，其他位置严格不变。 | Adapter只修改mask位置。 | 该delta不是训练结果。 |
| Condition shape | raw/adapted均`[1,187,2048]` BF16 | 序列长、顺序、隐藏维度都不变。 | 未压缩或重排Token。 | 不衡量表示质量。 |
| 空间一致性 | Teacher=Student=Adapter=action head=`2048` | 四个接口最后一维完全一致。 | 无需也不允许新增projector。 | 不证明tokenwise语义对齐。 |
| Adapter参数量 | `1,054,976` | 约105万参数，相对3B VLM较小。 | 满足轻量模块目标。 | 未测训练吞吐和显存增量。 |
| checkpoint兼容 | 真实旧权重加载通过 | 旧权重完整缺失Adapter时使用零初始化。 | 发布checkpoint可继续使用。 | 尚无正式训练后的新checkpoint。 |

逐项解释：

- 修改前动作来自独立`main@fda67c1` worktree，修改后动作来自当前功能分支，不是同一代码内的自比较。
- `return_condition_outputs=True`时返回的Condition不detach，集成测试确认可反向传播到Adapter。
- 两步梯度测试中up和down均获得非零梯度；冻结的VLM/动作头和Teacher均无梯度。
- checkpoint单测还确认：只缺部分Adapter、缺其它模型参数或出现unexpected key都会硬失败。

## 5. 结果解读

本实验支持：

- Adapter位于routing后的动作头Condition入口，完整`[B,S,D]`序列保持不变。
- 外部`current_task_mask`和`action_condition_mask`可分别控制修改位置和动作头可见位置。
- Adapter默认禁用、mask缺失和零初始化均保持旧模型数值行为。
- 旧checkpoint可按精确规则加载，配置中的enabled/bottleneck/dropout可保存恢复。

本实验不能说明：

- Adapter训练后能提高Task 7/8或其它长程任务成功率；本次没有训练或rollout。
- 当前离线Teacher可直接做tokenwise loss。已有诊断表明结构化Student与短prompt Teacher首Token ID不同，除非后续显式解决Token对齐，否则应使用pooled模式。
- DDP、训练checkpoint resume、吞吐和显存开销尚未用真实训练任务验证。

可能的混杂因素：

- 真实动作回归只有一个样本；其余shape、mask、梯度和checkpoint错误分支由合成单测覆盖。
- SDPA/BF16结果针对当前RTX 4090 D环境，未比较其它GPU或flash-attn。

## 6. 运行、日志与产物索引

| 类型 | 路径/链接/命令 | 说明 |
|---|---|---|
| requirement | `StarVLA-GR00T Current-Task Condition Adapter 模型修改指导.md` | 本次实现规范 |
| inspection | `experiments/current_task_condition_adapter/INSPECTION_REPORT.md` | 编码前真实路径和空间 |
| config | `experiments/current_task_condition_adapter/configs/student_adapter.yaml` | 默认关闭的Adapter配置片段 |
| implementation | `starVLA/model/modules/current_task_condition_adapter.py` | Adapter和mask校验 |
| implementation | `starVLA/training/current_task_condition.py` | pack、两类loss、冻结和统计 |
| implementation | `starVLA/model/checkpoint_compat.py` | 旧checkpoint精确兼容 |
| real validation | `outputs/current_task_condition_adapter/real_checkpoint.json` | 真实checkpoint结构和零初始化回归 |
| before action | `outputs/current_task_condition_adapter/action_before.json` | 修改前short-prompt动作 |
| after action | `outputs/current_task_condition_adapter/action_after.json` | 修改后short-prompt动作 |
| checkpoint | `playground/Checkpoints/StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt` | 真实旧权重 |
| training log | 未产生 | 本阶段按范围不运行训练 |
| W&B | 未使用 | 本阶段无训练 |
| video | 不适用 | 模型接口和离线回归，不做rollout |
