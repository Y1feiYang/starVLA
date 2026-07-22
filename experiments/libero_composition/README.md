# StarVLA × LIBERO 短任务组合评测

本目录实现 LIBERO-Goal 两个短任务按顺序组合的可复现实验。模型核心、共享 checkpoint 和官方 LIBERO BDDL 均不修改；自定义 BDDL、固定初始状态、逐 episode 日志和视频保存在独立实验/输出目录。

## 配置

复制 `configs/paths.example.yaml` 为 `configs/paths.local.yaml`，填写本机的 StarVLA、LIBERO、checkpoint、实验、输出、LIBERO config 和 Python 路径。本地路径配置已被 Git 忽略。

默认科学参数在 `configs/eval_default.yaml`：单任务预算 `H=720`、组合预算 `2H=1440`、action chunk 8、20 个固定初始状态、256×256 双视角。任务组合和 C6 的显式完成提示只在 `configs/pairs_goal.yaml` 中声明；当前包含 P1、P2、P3。

运行前先检查环境和固定的 LIBERO-Goal 任务映射：

```bash
bash experiments/libero_composition/scripts/preflight.sh
```

## 运行

生成全部组合 BDDL：

```bash
.venv/bin/python experiments/libero_composition/scripts/generate_composite_bddl.py \
  --paths experiments/libero_composition/configs/paths.local.yaml \
  --config experiments/libero_composition/configs/pairs_goal.yaml \
  --all
```

在一个终端启动模型服务；可用 `CUDA_VISIBLE_DEVICES` 和 `SERVER_PORT` 覆盖设备与端口：

```bash
CUDA_VISIBLE_DEVICES=1 SERVER_PORT=5556 \
  bash experiments/libero_composition/scripts/launch_server.sh
```

另一个终端跑 P1 八条件 smoke：

```bash
bash experiments/libero_composition/scripts/run_smoke_test.sh \
  --pair-id goal_bowl_plate_then_stove
```

正式运行单个 pair：

```bash
.venv/bin/python -m experiments.libero_composition.libero_composition.evaluator \
  --paths experiments/libero_composition/configs/paths.local.yaml \
  --pairs experiments/libero_composition/configs/pairs_goal.yaml \
  --eval-config experiments/libero_composition/configs/eval_default.yaml \
  --pair-id goal_bowl_plate_then_stove \
  --conditions single_a single_b composite_full oracle_switch a_reprompt_from_a_state b_after_a_explicit b_after_a_explicit_robot_home single_b_from_a_robot_home \
  --episodes 20 \
  --server-host 127.0.0.1 --server-port 5556 --save-video
```

P1 还定义了两个 C1-final prompt ablation（P2/P3 没有自动编造对应文本）：

```bash
.venv/bin/python -m experiments.libero_composition.libero_composition.evaluator \
  --paths experiments/libero_composition/configs/paths.local.yaml \
  --pairs experiments/libero_composition/configs/pairs_goal.yaml \
  --eval-config experiments/libero_composition/configs/eval_default.yaml \
  --pair-id goal_bowl_plate_then_stove \
  --conditions b_after_a_generic_done b_after_a_object_cue \
  --episodes 20 --server-host 127.0.0.1 --server-port 5556 --save-video
```

P1 的 C4.1 从 C1-final（保留 C1 完成时机械臂姿态）直接执行 single-B：

```bash
.venv/bin/python -m experiments.libero_composition.libero_composition.evaluator \
  --paths experiments/libero_composition/configs/paths.local.yaml \
  --pairs experiments/libero_composition/configs/pairs_goal.yaml \
  --eval-config experiments/libero_composition/configs/eval_default.yaml \
  --pair-id goal_bowl_plate_then_stove \
  --conditions single_b_from_a_state \
  --episodes 20 --server-host 127.0.0.1 --server-port 5556 --save-video
```

P1 的 C7.1/C7.2/C7.3 复用已有 A-complete + robot-home states：

```bash
.venv/bin/python -m experiments.libero_composition.libero_composition.evaluator \
  --paths experiments/libero_composition/configs/paths.local.yaml \
  --pairs experiments/libero_composition/configs/pairs_goal.yaml \
  --eval-config experiments/libero_composition/configs/eval_default.yaml \
  --pair-id goal_bowl_plate_then_stove \
  --conditions b_after_last_task_robot_home b_after_object_cue_robot_home object_cue_only_robot_home \
  --episodes 20 --server-host 127.0.0.1 --server-port 5556 --save-video
```

C7.4 同样复用 robot-home states，并使用包含场景外物体词的 object-only prompt：

```bash
.venv/bin/python -m experiments.libero_composition.libero_composition.evaluator \
  --paths experiments/libero_composition/configs/paths.local.yaml \
  --pairs experiments/libero_composition/configs/pairs_goal.yaml \
  --eval-config experiments/libero_composition/configs/eval_default.yaml \
  --pair-id goal_bowl_plate_then_stove \
  --conditions cream_cheese_bowl_cue_robot_home \
  --episodes 20 --server-host 127.0.0.1 --server-port 5556 --save-video
```

跑 YAML 中全部 pair（默认每条件 20，可用 `EPISODES=3` 做扩展 smoke）：

```bash
EPISODES=20 bash experiments/libero_composition/scripts/run_all_pairs.sh
```

汇总一个 run：

```bash
.venv/bin/python experiments/libero_composition/scripts/summarize_results.py \
  --run-dir outputs/libero_composition/latest
```

## 断点续跑与输出

evaluator 的 `--run-dir <已有目录>` 会读取 `episodes.jsonl`，跳过同一 pair/condition/init-state/seed 下已经无错误完成的 episode，仅重试错误或缺失项。不要把不同科学配置续到同一目录。

每个 run 保存：

- `resolved_config.yaml`、`environment.json` 和逐 episode `episodes.jsonl`；
- `summary.csv`、`summary.json` 与中文 `REPORT.md`；
- C5 的 Task-A-final simulator states；
- 文件名含 pair、condition、init-state、success 的 agent/wrist H.264 视频。

固定原始状态位于 `outputs/libero_composition/init_states/<pair_id>/`，C1–C4 复用相同的 20 个 state。C1 成功时另存 `states/c1_final/`；C4.1/C5/C6 对每个 seed 复用同一个 C1-final state。C7/C8 复用 `states/a_complete_robot_home/` 中的完全配对状态：保留 C1-final 物体状态，把 robot/gripper qpos/qvel 恢复为逐 seed 原始值。C3/C4 使用严格 A→B 状态机；C4 在 A 完成时清空旧 action queue 并切换语言。

- C4.1 `single_b_from_a_state`：A 已完成、机械臂保持 C1 完成姿态，直接给 C2 single-B；与 C8 配对比较 robot-home 效应。
- C5 `a_reprompt_from_a_state`：A 已完成后再次给 Task A，运行完整 H；主指标是 A 是否全程保持，并额外记录终点 A、A-true fraction 和 EEF 运动。模型没有 done head，因此这只是完成判断的行为代理。
- C6 `b_after_a_explicit`：A 已完成后直接提示“Task A 已成功，现在做 Task B”；报告 raw B success 和终点保持 A 的 strict A+B success。
- C6.1 `b_after_a_generic_done`：与 C6 使用同一批 C1-final states，提示 `You have finish the current task. Now turn on the stove.`。
- C6.2 `b_after_a_object_cue`：与 C6/C6.1 使用同一批 C1-final states，提示 `bowl and plate. Now turn on the stove.`。
- C7 `b_after_a_explicit_robot_home`：A 已完成且机械臂归位，使用与 C6 相同的显式 A-done prompt。
- C7.1 `b_after_last_task_robot_home`：同一 robot-home states，提示 `You have finish the last task. Now turn on the stove.`。
- C7.2 `b_after_object_cue_robot_home`：同一 robot-home states，提示 `bowl and plate. Now turn on the stove.`。
- C7.3 `object_cue_only_robot_home`：同一 robot-home states，只提示 `bowl and plate. `，配置会保留末尾空格。
- C7.4 `cream_cheese_bowl_cue_robot_home`：同一 robot-home states，只提示 `cream_cheese and bowl.`；`cream_cheese_1` 在 P1 场景中，但不属于当前 A/B 评分目标。
- C7.5 `wine_bottle_rack_cue_robot_home`：同一 robot-home states，只提示 `wine bottle and rack.`；两个对象均在 P1 场景中，但不属于当前 A/B 评分目标。
- C7.6 `wine_bottle_rack_negation_then_stove_robot_home`：同一 robot-home states，提示 `you do not need put the wine bottle on the rack, you should turn on the stove now.`。

正式 run 的视频按主实验编号保存到 `videos/C1/`–`videos/C8/`。C4.1 归入 C4，C6/C6.1/C6.2 归入 C6，C7/C7.1–C7.6 归入 C7；文件名继续保留完整 condition、state、success 和 view。
- C8 `single_b_from_a_robot_home`：与 C7 使用完全相同的 state/seed/预算，只把 prompt 换成 C2 single-B；C7-C8 是机械臂归位后的配对 prompt ablation。

旧版 `b_from_a_state` 已删除出正式条件。对已有 run 可先运行 `scripts/migrate_old_c5.py`，将旧 episodes、视频和 states 归档后再追加新 C5/C6。

## 测试

无需加载大模型：

```bash
.venv/bin/python -m pytest -q experiments/libero_composition/tests
.venv/bin/python -m compileall -q experiments/libero_composition
```

阶段证据见 `DISCOVERY_REPORT.md` 和 `PROGRESS.md`；首轮归档结论见 `RESULTS.md`。完整逐 episode 日志、状态和视频位于本地 `outputs/libero_composition/`，不进入 Git。
