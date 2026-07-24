# Current-Task Condition Adapter 编码前路径检查

检查日期：2026-07-24

| 项目 | 真实结果 |
|---|---|
| 模型主类 | `Qwen_GR00T` |
| 模型文件 | `starVLA/model/framework/VLM4A/QwenGR00T.py` |
| VLM 输出变量 | `outputs.hidden_states[-1]`，随后保存为 `original_hidden` |
| 动作头前变量 | routing 后的 `encoded["hidden_states"]`，在调用处命名为 `last_hidden` |
| VLM Condition shape | 真实 short-prompt 单样本为 `[1,187,2048]`；通用布局 `[B,S,D]` |
| VLM Condition dtype | 真实 checkpoint 前向为 `torch.bfloat16` |
| 动作头类 | `FlowmatchingActionHead` |
| 动作头调用位置 | `QwenGR00T.py` 的训练 `forward()` 与推理 `predict_action()` |
| 动作头 Condition 参数 | 位置参数 `vl_embs`，内部传为 DiT `encoder_hidden_states=vl_embs` |
| 动作头 attention mask | `backbone_attention_mask` → `encoder_attention_mask` |
| VLM 与动作头之间是否存在变换 | 可选 full/compact/masked routing；无 projector、norm、reshape 或 dtype cast |
| 动作头隐藏维度 | 当前 checkpoint 为2048，由实际 VLM `model.config.hidden_size`决定 |
| Teacher缓存空间 | `qwen2_5_vl_last_hidden_pre_action_cross_attention`、layer=-1、dim=2048、projected=false |

Adapter 插入点应位于 routing 产生动作头 Condition 之后、重复
`repeated_diffusion_steps` 之前。Student 路径必须使用不压缩序列的 `full` 或
`vision_current_masked`；若把最终多模态坐标的外部 mask 与 legacy compact routing
混用，shape 检查必须失败。

教师缓存抽样记录为 `[6,2048]` BF16 且 finite；全量 manifest 为49,046条。
这与 Student VLM最后层和动作头cross-attention空间一致，不需要也不允许新增projector。
