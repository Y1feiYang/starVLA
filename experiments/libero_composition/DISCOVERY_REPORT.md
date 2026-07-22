# GR00T N1.6 × LIBERO Composition Discovery Report

生成日期：2026-07-15（Asia/Shanghai）

## 1. Source Revisions and Working Tree

| Component | Path | Branch | Commit | Initial state |
|---|---|---|---|---|
| GR00T N1.6 | `/media/liang/12T/users/lxl/Isaac-GR00T` | `exp/libero-short-task-composition` | `5dc80c4afd726b34faad1d8f7e007a13b34e4c88` | 指引文件为用户提供的未跟踪文件；本实验规划文件随后新增 |
| LIBERO | `/media/liang/12T/shared/projects/LIBERO` | `master` | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | 已有未跟踪 `libero/__init__.py`、`libero/config.yaml`；本实验只读使用 |

共享模型和 LIBERO 仓库均不写入；实验代码、配置和生成 BDDL 仅放在 GR00T 仓库的独立实验目录。

## 2. Paths and Checkpoint

- `GR00T_ROOT`: `/media/liang/12T/users/lxl/Isaac-GR00T`
- `LIBERO_ROOT`: `/media/liang/12T/shared/projects/LIBERO`
- `MODEL_ROOT`: `/media/liang/12T/shared/models/GR00T-N1.6-LIBERO`
- `EXP_ROOT`: `${GR00T_ROOT}/experiments/libero_composition`
- `OUTPUT_ROOT`: `${GR00T_ROOT}/outputs/libero_composition`

`MODEL_ROOT` 本身就是 checkpoint 根，包含：

- `config.json`
- `processor_config.json`
- `statistics.json`
- `embodiment_id.json`
- `model-00001-of-00002.safetensors`
- `model-00002-of-00002.safetensors`
- `model.safetensors.index.json`

两片权重合计约 9.8 GB。配置声明 GR00T N1.6、bf16、transformers 4.51.3、action horizon 50、4 个 inference timesteps 和 `use_flash_attention=true`。

## 3. Runtime Environment

仓库原本没有 `.venv`。为避免修改 shared conda 环境，创建了项目私有 `.venv`，并只读复用 `/media/liang/12T/shared/conda_envs/lerobot` 中的 torch/CUDA 与仿真基础包；当前评测需要的锁定包安装在私有层。

| Component | Version |
|---|---|
| Python | 3.10.20 |
| PyTorch | 2.7.1+cu126 |
| CUDA runtime reported by PyTorch | 12.6 |
| NVIDIA driver | 580.159.03 |
| GPU | 4× RTX 4090 D physically reported; PyTorch exposes 3 devices |
| NumPy | 1.26.4 |
| transformers | 4.51.3 |
| flash-attn | 2.7.4.post1 prebuilt for cu12 / torch 2.7 / CPython 3.10 |
| MuJoCo | 3.8.1 |
| robosuite | 1.4.0 |
| LIBERO | shared source at commit above; package metadata 0.1.0 |
| gym / gymnasium | 0.25.2 / 1.2.2 |
| OpenCV | 4.11.0 |
| PyAV | 16.1.0 |
| tmux | 3.2a |

`pip check` 仍会报告两类非阻塞差异：完整 GR00T 项目元数据包含本评测不使用的训练/导出包（deepspeed、onnx、tensorrt），而 system-site-packages 继承的 lerobot/rerun 等分发要求较新的 NumPy 或不同的 datasets/av/wandb。评测关键包的实际 import 路径和版本已单独核对；后续以 server、client、env 和 rollout smoke 作为运行验收。

网络直连现有清华 PyPI 镜像和 GitHub 成功，本阶段未启用 `127.0.0.1:10808` 代理。

## 4. Model Load Verification

已在单张 RTX 4090 D 上完成：

```text
Gr00tPolicy(
  embodiment_tag=LIBERO_PANDA,
  model_path=/media/liang/12T/shared/models/GR00T-N1.6-LIBERO,
  device=cuda:0,
  strict=True,
)
```

- 完整模型和 processor 加载成功，耗时约 7.582 秒。
- 模型类：`Gr00tN1d6`
- processor 类：`Gr00tN1d6Processor`
- 已分配 GPU 显存约 6.60 GB，reserved 约 6.69 GB。
- `Gr00tSimPolicyWrapper` 构造成功。
- LIBERO modality：
  - video: `image`, `wrist_image`, delta `[0]`
  - state: `x`, `y`, `z`, `roll`, `pitch`, `yaw`, `gripper`, delta `[0]`
  - action: 同上 7 keys，delta `[0..15]`
  - language: `annotation.human.action.task_description`, delta `[0]`

`python -m gr00t.eval.run_gr00t_server --help` 也已通过。真实 server 默认端口为 5555；本实验会显式使用 5556。

## 5. Existing Evaluation and Client Interfaces

现有入口和关键职责：

- `gr00t/eval/run_gr00t_server.py`
  - tyro `ServerConfig`；支持 `--model-path`、`--embodiment-tag`、`--device`、`--port`、`--use-sim-policy-wrapper`。
- `gr00t/eval/rollout_policy.py`
  - 创建 gym env、`PolicyClient(host, port)`、multi-step 和视频 wrappers；LIBERO 示例使用 `H=720`、`n_action_steps=8`。
- `gr00t/policy/server_client.py`
  - `PolicyClient.get_action(observation)` 请求动作；`PolicyClient.reset()` 重置服务端策略状态。
- `gr00t/eval/sim/LIBERO/libero_env.py`
  - 将 `OffScreenRenderEnv` 转成 GR00T sim observation/action；负责图像方向、EEF axis-angle 和 gripper action 变换。

语言在 observation 的 `annotation.human.action.task_description` 处写入，经过 sim wrapper 传给 processor。现有通用 rollout 只跟踪环境整体 `success`，不能表达固定 simulator state、A/B 独立谓词、严格顺序和 oracle 队列清空。

## 6. LIBERO State and Predicate Interfaces

- Goal BDDL 模板：`${LIBERO_ROOT}/libero/libero/bddl_files/libero_goal/`
- Goal init states：`${LIBERO_ROOT}/libero/libero/init_files/libero_goal/`
- raw env：`libero.libero.envs.OffScreenRenderEnv`
- 固定状态恢复：`env.set_init_state(state)`
- 完整当前状态：`env.sim.get_state().flatten()`
- 官方成功判断：问题类 `_check_success()` 遍历 `parsed_problem["goal_state"]`
- 官方低层谓词：问题类 `_eval_predicate(state)` 调用 LIBERO `eval_predicate_fn`

Task 8 官方 `.pruned_init` 包含 50 个 `(79,)` simulator states。使用可信本地文件并显式 `torch.load(path, weights_only=False)` 后，`set_init_state`、观测生成和初始 `success=False` 已验证。该局部兼容是为处理 PyTorch 2.6+ 将 `torch.load` 默认改为 `weights_only=True`；不会全局 monkeypatch，也不会修改 shared LIBERO。

Task 6 存在本地命名差异：任务名/指引使用 “in the bowl”，官方 BDDL 的 `:language` 写 “on the bowl”，目标谓词实际为 `On(cream_cheese, bowl)`。框架将保存 resolved instruction 和实际谓词，避免静默混用。

## 7. Selected Integration Design

采用独立 experiment evaluator，并复用：

1. 现有 GR00T model server 和 `PolicyClient` 网络协议；
2. `LiberoEnv` 的 observation/action 转换逻辑；
3. raw `OffScreenRenderEnv` 的 simulator state；
4. LIBERO `_eval_predicate` 和 BDDL parser；
5. 项目现有视频编码能力。

不直接复用 `MultiStepWrapper.step()` 执行组合轨迹，因为它会在一次调用内消费整个 action chunk，无法在检测到 A 成功的同一个低层步边界立即丢弃旧动作。独立 evaluator 将自己维护 action queue，每个仿真步检查谓词；oracle switch 时清空队列并立即用 B 指令重新推理。

## 8. Planned Files

预计只新增 `experiments/libero_composition/` 下的：

- `README.md`
- `configs/{paths.example.yaml,paths.local.yaml,pairs_goal.yaml,eval_default.yaml}`
- `bddl/libero_goal_composite/*.bddl`（由脚本生成）
- `scripts/{preflight.sh,generate_composite_bddl.py,inspect_goal_tasks.py,launch_server.sh,run_smoke_test.sh,run_all_pairs.sh,summarize_results.py}`
- `libero_composition/{config.py,bddl_builder.py,predicates.py,stage_tracker.py,policy_client_adapter.py,composite_env.py,evaluator.py,video.py,metrics.py}`
- `tests/test_*.py`

Phase 0 不修改任何 `gr00t/` 模型核心文件。

## 9. Phase 0 Conclusion

路径、版本、checkpoint、真实 CLI、model/processor 加载、Goal BDDL、固定 simulator state 和官方谓词接口均已验证。下一阶段按门禁先在 tmux 中复现一个官方 Goal Task 8（1–3 episodes），确认 server/client/动作/成功检测/视频后再开始自定义组合 BDDL。
