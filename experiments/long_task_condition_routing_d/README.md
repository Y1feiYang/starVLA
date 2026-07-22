# StarVLA Condition隔离D组

当前目录只覆盖第二版指引的Step 1和Step 2：

- `vision_current_masked`保持VLM hidden sequence长度、顺序和位置不变，仅修改动作头cross-attention mask；
- C1/C2为compact正文/正文+结束标签；
- C3/C4为masked正文/正文+结束标签；
- 四组均在Task 8和Task 7的相同20 seeds上做无训练评测；
- 每次候选路由请求都以相同观测和随机种子配对一次短提示词、full routing教师请求。

已完成结果见[`RESULTS_STEP1_STEP2.md`](RESULTS_STEP1_STEP2.md)：正式160个episode全部有效，后续训练路由选择C4。

启动模型服务：

```bash
CUDA_VISIBLE_DEVICES=1 bash experiments/long_task_condition_routing_d/scripts/launch_server.sh
```

先运行1-seed smoke，再运行正式实验：

```bash
bash experiments/long_task_condition_routing_d/scripts/run_step2_smoke.sh
bash experiments/long_task_condition_routing_d/scripts/run_step2_formal.sh
```

正式结果默认保存在`outputs/long_task_condition_routing_d/runs/step2_c1_c4_20seeds/`。

正式运行可以在两个独立run目录中按Task 8/7并行，随后使用
`condition_routing_d.merge_runs`合并；合并器会拒绝重复episode key。
