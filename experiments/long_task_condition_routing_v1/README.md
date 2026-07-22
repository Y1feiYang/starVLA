# StarVLA 长程任务子任务 Condition 隔离 V1

本实验在同一 `Qwen2.5-VL-GR00T-LIBERO-4in1` checkpoint 上比较：

- A：短任务 prompt，动作头读取完整 VLM sequence；
- B：`LONG_TASK + CURRENT_TASK`，动作头读取完整 VLM sequence；
- C：相同结构化 prompt，动作头只读取视觉 Token 与 CURRENT_TASK 内容 Token。

D 组继续微调按当前实验决定暂不执行。

组合任务固定为 LIBERO-Goal Task 8（bowl→plate）后接 Task 7（turn on stove）。Task 8 连续成立 3 个 simulator steps 后清空旧动作队列，只更新 CURRENT_TASK，不 reset 环境、机器人或物体。每组复用相同 20 个固定初始状态，单任务预算 720，组合预算 1440，action chunk 为 8。

## 运行

复制并填写 `configs/paths.example.yaml` 为 `configs/paths.local.yaml`，然后启动同一 checkpoint server：

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/long_task_condition_routing_v1/scripts/launch_server.sh
```

先运行 3-seed smoke：

```bash
bash experiments/long_task_condition_routing_v1/scripts/run_smoke.sh
```

通过后运行正式 20-seed A/B/C：

```bash
bash experiments/long_task_condition_routing_v1/scripts/run_formal.sh
```

只把 B 组 `LONG_TASK` 顺序反转为 Task 7→Task 8，并复用相同 20 seeds 运行顺序消融：

```bash
bash experiments/long_task_condition_routing_v1/scripts/run_reverse_b.sh
```

保持 LONG_TASK 内部正序，但把 `CURRENT_TASK` block 放到 `LONG_TASK` block 前面，运行 C 组位置消融：

```bash
bash experiments/long_task_condition_routing_v1/scripts/run_current_first_c.sh
```

在同一 CURRENT-first prompt 上使用 B 的完整 Condition：

```bash
bash experiments/long_task_condition_routing_v1/scripts/run_current_first_b.sh
```

结果保存到 `outputs/long_task_condition_routing_v1/`。每个 episode 记录 routing mode、完整 prompt history、Oracle 切换时刻、Task 8/7 完成时刻、prefix/full success、提前 stove 谓词、Task 8 是否被破坏、失败原因和双视角视频。

正式 20-seed 结果、解释边界与完整产物索引见 [`RESULTS.md`](RESULTS.md)。

## 测试

```bash
python -m pytest -q experiments/long_task_condition_routing_v1/tests
python -m compileall -q experiments/long_task_condition_routing_v1
```
