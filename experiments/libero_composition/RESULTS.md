# StarVLA × LIBERO 短任务组合：首轮结果

## 范围

- checkpoint：`Qwen2.5-VL-GR00T-LIBERO-4in1`
- suite / pair：`libero_goal` / `goal_bowl_plate_then_stove`
- 规模：13 conditions × 20 个配对 seed，共 260 个有效 episode
- 运行状态：`errors=0`；520 个 agent/wrist 视频均通过解码检查

## 核心结论

单任务 A 和 B 都是 `20/20`，但直接组合长指令 C3 是 `0/20`，因此
`CompositionGap = 1.0`。这说明当前 checkpoint 的主要问题不是短任务本身不会做，
而是两个已掌握技能没有可靠地串联起来。

机器人完成 A 后的姿态是一个显著因素。在相同 seed、物体状态和
`Turn on the stove.` prompt 下，保留 A 完成姿态的 C4.1 为 `8/20`，将机器人恢复
到 home pose 的 C8 为 `20/20`；配对 McNemar `p=0.000488`。

prompt 中旧任务信息也会明显改变行为。在相同 robot-home 状态上，C8 的简短
single-B prompt 为 `20/20`，显式描述 A 已完成的 C7 为 `6/20`，加入旧任务物体词
的 C7.2 为 `12/20`，只有物体词而没有 B 动作指令的 C7.3 为 `2/20`。

## 解释边界

结果只覆盖一个 checkpoint、一个 LIBERO task pair 和 20 个 seeds，不能直接外推
到其它 VLA、任务或真实机器人。S2 robot-home state 是 simulator state 拼接，不是
连续真实轨迹。完整 episode JSONL、状态、视频和机器相关配置保留在本地
`outputs/libero_composition/`，不进入普通 Git 仓库。

评测协议、condition 定义和复现命令见 `README.md`，实现与验收历程见
`DISCOVERY_REPORT.md` 和 `PROGRESS.md`。
