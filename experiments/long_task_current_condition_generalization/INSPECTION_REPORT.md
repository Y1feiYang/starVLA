# Teacher Condition 链路检查报告

最后更新：2026-07-23

## 1. 检查结论

本实验应缓存 Qwen2.5-VL 最后一层中与原始短任务正文 token 对应的 hidden states。
这些表示没有经过额外 projector，直接进入 GR00T DiT 的 cross-attention。

真实 checkpoint 单样本检查结果：

| 项目 | 结果 |
|---|---|
| framework | `Qwen_GR00T` |
| VLM | `Qwen2_5_VLForConditionalGeneration` |
| VLM输出 | 最后一层 `hidden_states[-1]` |
| 完整hidden shape | `[1, 187, 2048]` |
| 动作头输入 | `FlowmatchingActionHead(..., vl_embs=last_hidden)` |
| DiT参数 | `encoder_hidden_states=vl_embs` |
| cross-attention dim | 2048 |
| VLM与动作头之间的projector | 无 |
| 动作头mask | Qwen `attention_mask`，shape `[1, 187]` |
| Task 0正文Condition | `[6, 2048]` |
| Task 0 token IDs | `[2182, 279, 19212, 389, 279, 11968]` |
| decode | ` put the bowl on the plate` |
| 两路视觉token | 128 |
| pixel values | `[512, 1176]` |
| image grid | 两个 `[1,16,16]` |

原始机器可读记录位于：

- `outputs/long_task_current_condition_generalization/inspection/teacher_path.json`

## 2. 真实短Prompt

checkpoint 中的 CoT 模板为：

```text
Your task is {instruction}. To identify the key objects for your task. Locate their bounding boxes in [x1,y1,x2,y2] format.
```

任务文本直接取 `meta/tasks.jsonl`，保持数据集中的小写形式。例如：

```text
put the bowl on the plate
```

Qwen processor 会在两路图像之后插入该文本，并使用原始 chat template 和 assistant
generation prompt。缓存脚本复用同一个
`build_qwenvl_inputs_with_prompt_metadata()`，没有单独实现第二套 tokenization。

## 3. Task正文定位

定位流程为：

1. 在渲染后的完整 chat 字符串中记录原始任务正文的字符区间。
2. 对完整渲染字符串请求 tokenizer offset mapping。
3. 将渲染 token 流与 processor 最终多模态 token 流逐项对齐。
4. 对 `<|image_pad|>` 允许一对多展开；其它 token 必须严格逐项相等。
5. 将与任务字符区间重叠的 token 映射到最终 hidden sequence 的位置。
6. decode 后必须与原始任务正文（忽略首尾空白）严格相等，否则停止。

因此缓存不依赖 hard-coded token range、forward hook 或“在最终序列中搜索一段可能重复
的子序列”。

## 4. 图像和样本单位

- 每条样本由 `(task, episode, frame)` 唯一确定。
- 视角顺序固定为 primary image、wrist image。
- 使用系统 ffmpeg 逐视角完整解码 episode 为 RGB24，按 `meta/info.json` 校验
  256×256×3 字节布局，再按 frame index 读取；不依赖当前环境中不稳定的 PyAV
  AV1 binding。
- 与训练 dataloader 一致，使用 `PIL.Image.resize((224,224))`。
- 没有 crop、color jitter 或其它随机增强。
- 同一帧重复加载的图像 bytes 相等，重复 processor 的 pixel tensor 逐元素相等。
- action horizon 为 8；每条 episode 最后 7 帧没有完整未来动作窗口，因此不进入索引。

## 5. 冻结和随机性

- Teacher 使用原始 `steps_30000_pytorch_model.pt`。
- 加载后执行 `requires_grad_(False)` 和 `eval()`。
- 所有抽取在 `torch.inference_mode()` 内完成。
- 单样本检查中 trainable parameter count 为 0，Condition 全部 finite。
- 不计算或缓存 action、velocity、flow-matching noise、time/timestep。
