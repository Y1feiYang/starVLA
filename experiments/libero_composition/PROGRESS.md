# Experiment Progress

## Phase 0 — Complete (2026-07-15)

- 创建 `exp/libero-short-task-composition` 分支。
- 确认 GR00T、shared LIBERO 和 checkpoint 路径及 Git revisions。
- 创建不修改 shared 环境的项目私有 `.venv`，对齐评测运行依赖。
- `run_gr00t_server.py --help` 通过。
- `Gr00tPolicy`、processor 和 sim wrapper 完整加载通过。
- official Goal Task 8 BDDL、raw env reset、可信固定 init state 恢复通过。
- 确定独立 evaluator + 现有 server/client + 官方 LIBERO predicate 的集成方案。
- 详细证据见 `DISCOVERY_REPORT.md`。

## Phase 1 — Complete (2026-07-15)

- tmux server session：`libero_comp_server`，checkpoint server 监听 `0.0.0.0:5556`，GPU 显存约 7.1 GB。
- tmux client session：`libero_comp_smoke`，official Goal Task 8，1 episode。
- 参数：`H=720`、`n_action_steps=8`、`n_envs=1`。
- 结果：1/1 success；client 总耗时约 11.145 秒。
- 视频：H.264，512×256，40 帧，2 秒；现有 recorder 保存两个 256×256 视角的并排画面。
- 持久视频：`outputs/libero_composition/phase1_smoke/videos/task8_episode0_success.mp4`
- 视频 SHA-256：`3d0a646ab19bb012dd70ed7cad79b48fe0bf88a70d0e521ee1915977c4a70510`
- 日志：`outputs/libero_composition/phase1_smoke/logs/{server.log,client_task8.log}`

实际 server 命令核心：

```bash
.venv/bin/python -m gr00t.eval.run_gr00t_server \
  --model-path /media/liang/12T/shared/models/GR00T-N1.6-LIBERO \
  --embodiment-tag LIBERO_PANDA \
  --use-sim-policy-wrapper \
  --port 5556
```

实际 client 命令核心：

```bash
.venv/bin/python gr00t/eval/rollout_policy.py \
  --n_episodes 1 \
  --policy_client_host 127.0.0.1 \
  --policy_client_port 5556 \
  --max_episode_steps 720 \
  --env_name libero_sim/put_the_bowl_on_the_plate \
  --n_action_steps 8 \
  --n_envs 1
```

## Phase 2 — In Progress

- 目标：生成并验证 P1 BDDL，实现配置、官方谓词适配、严格 stage tracker 和无需大模型的单元测试。
- 已新增统一 paths/eval/pair 配置（P1–P3），本地路径文件由 `.gitignore` 排除。
- 已实现 BDDL section-preserving builder、官方 `_eval_predicate` 适配器、严格 stage tracker、单环境 policy batch/action queue 适配、复用 `LiberoEnv` 的低层环境适配和独立双视角 H.264 recorder。
- 首轮单测 8 passed / 1 failed；失败揭示 YAML 将未加引号的 `On` 解析为布尔值。已修为显式字符串并在 loader 增加拒绝保护，待重测。
- 修复后单测 9/9 passed。首次直接运行 BDDL 生成脚本因 repo root 不在 sys.path 失败，已按目标 CLI 修正脚本入口。
- P1 BDDL 生成成功；首次 10-reset 验证发现官方 `_eval_predicate` 位于 `OffScreenRenderEnv.env` 的 problem 层，已修适配器解包逻辑，待重跑。
- P1 parser + 10 fixed-state resets 已通过，两个低层目标在所有初始状态均为 false。
- 已实现可信官方 init-state store（20 states/metadata）、逐低层步 evaluator、五条件控制流、阶段边界 queue 清空/client reset、断点续跑 JSONL 和双视角视频命名。
- tmux P1 `single_a` 实际链路探针通过：固定 state 0、73 个低层步成功、A 终态为 true、JSONL schema 完整。
- 单任务条件也改为连续 `hold_steps` 判定，与组合 stage tracker 一致。

## Phase 2 — Complete (2026-07-15)

- 9/9 无模型单测、compileall、CLI help 通过。
- P1 自动 BDDL 生成和 10 次 fixed-state reset 通过。
- 实际 policy/server/custom-env P1 `single_a` 探针通过。

## Phase 3 — In Progress

- 先跑 P1 五条件各 3 episodes（保存双视角视频），审计阶段边界、queue 清空和结果 schema；通过后跑各 20 episodes。
- 首次 smoke：single A/B 各 3/3 成功；组合轨迹到 robosuite 内层默认 step 1000 后报 terminated episode。该运行已停止且不作为模型结果。
- 修复：raw problem `ignore_done=True`，由 evaluator 的 H/2H 预算唯一控制终止；准备新 run 重跑五条件。
- 修复后 P1 smoke run `20260715_171300` 完成，无异常、无 pending 视频：
  - single A: 3/3
  - single B: 3/3
  - composite full: 0/3（均 A 成功、B 在 2H 内失败）
  - oracle switch: 3/3
  - B from A state: 2/3
- 30 个独立 H.264 视频均落盘；oracle state 0 两视角均 256×256、459 帧、22.95 秒。
- 3 个 C5 Task-A-final simulator states 均保存；instruction history 精确记录 oracle queue clear 与 C5 client reset 边界。
- 结果检查通过，进入每条件 20 episodes 正式 P1 初步实验。

## Phase 3 — Complete (2026-07-15)

- 正式 run `20260715_181751` 在 tmux 完成 5×20=100 episodes，零 runtime error。
- C1/C2/C3/C4/C5 严格成功分别为 20/20、20/20、1/20、11/20、9/20。
- 200 个 agent/wrist H.264 256×256 视频全量 ffprobe 通过；20 个 C5 A-final states 齐全，0 pending。
- Oracle/C5 的 20 条 instruction histories 均精确记录阶段切换，且 switch step 等于 A finish step。
- 发现旧进程对两条“已完成 A/B 但终点丢失 A”的 oracle 失败把 `failure_stage` 留为 null；成功率始终正确。源码已修复，正式 JSONL 的两个派生标签透明修为 A，并保留修正前 JSONL 与 correction log。

## Phase 4 — Complete (2026-07-15)

- P2、P3 仅通过 `configs/pairs_goal.yaml` 增加 pair；未复制或分叉 evaluator。
- `generate_composite_bddl.py --all` 为 P1/P2/P3 生成独立 BDDL，未修改 shared LIBERO。
- P2/P3 均完成 20 个 fixed-state preparation；metadata 确认所有状态 A/B 初始谓词均为 false，覆盖并超过 parser/reset 10 次要求。
- 一键入口、README、preflight 和汇总脚本已补齐；9/9 无模型测试、compileall、preflight 全部通过。

## Phase 5 — Complete (2026-07-15)

- `REPORT.md`、`summary.csv`、`summary.json` 已在正式 run 与 `latest` 下生成。
- 正式指标：`S_A=1.00`、`S_B=1.00`、`S_AB_full=0.05`、`S_AB_oracle=0.55`、`S_B_from_A=0.45`、`S_B_given_A=1/19=0.0526`。
- `Expected_AB=1.00`、CompositionGap `0.95`、InstructionStageGap `0.50`、StateShiftGap `0.55`、TransitionHistoryGap `0.397`。
- 单任务 Wilson 下界乘积 `0.704` 高于 full 成功率 Wilson 上界 `0.236`；报告将其表述为强区间分离证据，不冒充 gap 专用显著性检验。
- 断点续跑验收再次启动同一 run，100/100 全部 `SKIP`、JSONL 仍为 100 行。
- 最终 10/10 无模型测试、compileall、shell syntax、git diff check、结构/预算/匹配 seed/instruction history 和 200-video decode 全部通过。

## C5/C6 Redesign — Complete (2026-07-16)

- 按用户要求删除 active 旧 C5 `b_from_a_state`，完整归档其 20 episodes、40 videos、20 states 和迁移前报告。
- 新 C5 `a_reprompt_from_a_state`：从验证过的 C1-final state 再给 A，运行 H=720；主指标为 A 全程保持，另报终点 A、A-true fraction、首次失效步和 EEF 运动。
- 新 C6 `b_after_a_explicit`：同一 C1-final state，提示 `The bowl is already on the plate. Now turn on the stove.`；报告 raw B 与 strict A+B。
- 首轮尝试复用旧 C5 saved states 时 reload 仅 15/20 A=true，已拒绝并保留 rejection metadata。随后独立重跑 C1，要求 A 连续 10 步成立才保存；20/20 reload A=true/B=false。
- 正式结果：C5 全程保持 `0/20`、终点 A `12/20`、mean A-true fraction `0.782`；C6 raw B `0/20`、strict A+B `0/20`、终点 A `4/20`。
- active run `20260715_181751` 现有 C1–C6 共 120 episodes、零 error、240 active H.264 videos；新断点续跑 40/40 SKIP。
- 12/12 tests、compileall、shell syntax、diff check、state pairing/provenance/archive 和 240-video decode 全部通过；报告/CSV/JSON 已更新。
- 最终重建正式报告后再验收：12/12 tests，compileall、shell syntax、`git diff --check` 与 120-episode 指标/schema 断言全部通过。

## C7/C8 Robot-home Prompt Ablation — Complete (2026-07-16)

- C7/C8 共享逐 seed A-complete + robot-home state：保留 C1-final 物体状态，用 robosuite model indexes 恢复原始 robot/gripper qpos/qvel。
- 20/20 states reload 后 A=true/B=false，robot qpos/qvel 最大误差 0.0；provenance 记录索引、源路径和 SHA-256。
- C7 `b_after_a_explicit_robot_home`：`The bowl is already on the plate. Now turn on the stove.`，raw B/strict A+B 均 `2/20=0.10`。
- C8 `single_b_from_a_robot_home`：`Turn on the stove.`，raw B/strict A+B 均 `20/20=1.00`。
- C7-C8 strict/raw gap 均 `-0.90`；paired discordance 为 explicit-only 0、single-B-only 18，exact McNemar `p=7.62939453125e-06`。
- active run 为 C1–C8 各 20，共 160 episodes、零 error、320 videos、零 pending；40/40 resume SKIP。
- 14/14 tests、compileall、shell syntax、diff check、320-video ffprobe 和全量 schema/state/hash/prompt 断言通过；server 已关闭并释放 GPU。

## C6.1/C6.2 C1-final Prompt Ablation — Complete (2026-07-16)

- C6.1 `b_after_a_generic_done`：从与 C6 相同的 C1-final states 开始，prompt 为 `You have finish the current task. Now turn on the stove.`。
- C6.2 `b_after_a_object_cue`：从同一批 C1-final states 开始，prompt 为 `bowl and plate. Now turn on the stove.`。
- 正式结果：C6.1 raw B/strict A+B 均 `1/20=0.05`，终点 A `8/20`；C6.2 raw B/strict 均 `0/20`，终点 A `2/20`。
- C6/C6.1/C6.2 strict 分别为 0/20、1/20、0/20；C6.1-C6.2 gap=0.05，exact McNemar p=1.0，当前样本不支持两新 prompt 有稳定差异。
- active run 为 10 条件各 20，共 200 episodes、零 error、400 videos、零 pending；40/40 resume SKIP。
- 16/16 tests、compileall、shell syntax、diff check、400-video ffprobe 和全量 schema/state/prompt 断言通过；server 已关闭并释放 GPU。

## C4.1 C1-final Single-B — Complete (2026-07-16)

- C4.1 `single_b_from_a_state` 从逐 seed C1-final state 开始，保留 C1 完成时机械臂姿态，exact prompt 为 `Turn on the stove.`。
- 正式 raw B/strict A+B 均 `8/20=0.40`（Wilson 95% `[0.219, 0.613]`），终点 A=true `11/20`，零 error。
- 与同 prompt 的 C8 robot-home 配对比较：C8-C4.1 raw/strict gap 均 `+0.60`；C4.1-only 0、C8-only 12，exact McNemar `p=0.00048828125`。
- active run 为 11 条件各 20，共 220 episodes、零 error、440 videos、零 pending；C4.1 resume 20/20 SKIP。
- 17/17 tests、compileall、shell syntax、diff check、全量 schema/state/prompt 和 440-video ffprobe 均通过；报告/CSV/JSON 已更新。

## C7.1/C7.2/C7.3 Robot-home Prompt Ablation — Complete (2026-07-16)

- 三条件逐 seed 复用 C7/C8 的 A-complete + robot-home states，H=720，exact prompts（含 C7.3 trailing space）均经 instruction history 验证。
- C7.1 `b_after_last_task_robot_home`：raw/strict `17/20=0.85`，终点 A `20/20`。
- C7.2 `b_after_object_cue_robot_home`：raw/strict `1/20=0.05`，终点 A `7/20`。
- C7.3 `object_cue_only_robot_home`：raw/strict `0/20`，终点 A `6/20`。
- 相对 C8=20/20：C7.1/C7.2/C7.3 strict gaps 为 -0.15/-0.95/-1.0，exact McNemar p 分别为 0.25/3.8147e-06/1.9073e-06。
- active run 为 14 条件各 20，共 280 episodes、零 error、560 videos、零 pending；60/60 resume SKIP。
- 18/18 tests、compileall、shell syntax、diff check、全量 prompt/state/schema 和 560-video ffprobe 通过；REPORT/CSV/JSON 已更新。

## C7.4 Alternate-task Object Cue — Complete (2026-07-16)

- C7.4 `cream_cheese_bowl_cue_robot_home` 逐 seed 复用 A-complete + robot-home states，exact prompt=`cream_cheese and bowl.`；`cream_cheese_1` 在 P1 场景中，但不属于当前 A/B 评分目标。
- 正式 raw B/strict A+B `0/20`，终点 A `7/20`，mean A-true fraction `0.6645`，零 error。
- 与 C7.3 strict 配对均为 0/20（gap=0，p=1）；与 C8 配对 gap=-1、C8-only 20、p=1.9073e-06。
- active run 为 15 条件各 20，共 300 episodes、零 error、600 videos、零 pending；20/20 resume SKIP。
- 18/18 tests、compileall、shell syntax、diff check、全量 prompt/state/schema 和 600-video ffprobe 通过；REPORT/CSV/JSON 已更新。

## C7.5/C7.6 Wine-task Prompt Ablation — Complete (2026-07-17)

- 两条件逐 seed 复用 A-complete + robot-home states，H=720；`wine_bottle_1`/`wine_rack_1` 在场景中，但不属于当前 A/B 评分目标。
- C7.5 `wine_bottle_rack_cue_robot_home`：exact prompt=`wine bottle and rack.`，raw/strict `0/20`，终点 A `20/20`；视频中可见 wine-bottle/rack 操作。
- C7.6 `wine_bottle_rack_negation_then_stove_robot_home`：exact prompt=`you do not need put the wine bottle on the rack, you should turn on the stove now.`，raw/strict `2/20`，终点 A `17/20`。
- C7.6−C7.5 strict gap=+0.10（C7.5-only 0/C7.6-only 2，McNemar p=0.5）；C7.6 vs C8 gap=-0.90（C8-only 18，p=7.6294e-06）。
- active run 为 17 conditions×20=340 episodes、零 error、680 videos、40/40 resume SKIP；新增 80/80 视频 H.264 256×256，18/18 tests 与静态验收通过；REPORT/CSV/JSON/新研究已更新。

## Formal Video Grouping — Complete (2026-07-17)

- 正式 run 的 680 个视频已按主编号整理为 `videos/C1/`–`videos/C8/`；C4.1→C4，C6/C6.1/C6.2→C6，C7/C7.1–C7.6→C7。
- 目录计数为 40/40/40/80/40/120/280/40，根目录零 MP4；迁移前后内容清单 SHA-256 摘要一致。
- active `episodes.jsonl` 的 680 个绝对路径和 REPORT 的 25 个相对视频链接全部验证存在；旧索引与 grouping manifest 均已归档。
- evaluator 后续新视频会直接写入对应 C 目录；迁移工具幂等且拒绝覆盖冲突。21/21 tests、compileall、shell syntax、diff check 通过。
