#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.libero_composition.libero_composition.metrics import summarize_pair


CONDITION_LABELS = {
    "single_a": "C1 single A",
    "single_b": "C2 single B",
    "composite_full": "C3 composite full",
    "oracle_switch": "C4 oracle switch",
    "single_b_from_a_state": "C4.1 single B from C1-final",
    "a_reprompt_from_a_state": "C5 A reprompt from C1-final",
    "b_after_a_explicit": "C6 explicit A-done then B",
    "b_after_a_generic_done": "C6.1 generic completion then B",
    "b_after_a_object_cue": "C6.2 object cue then B",
    "b_after_a_explicit_robot_home": "C7 explicit A-done from robot-home",
    "b_after_last_task_robot_home": "C7.1 last-task done from robot-home",
    "b_after_object_cue_robot_home": "C7.2 object cue + B from robot-home",
    "object_cue_only_robot_home": "C7.3 object cue only from robot-home",
    "cream_cheese_bowl_cue_robot_home": "C7.4 cream-cheese/bowl cue from robot-home",
    "wine_bottle_rack_cue_robot_home": "C7.5 wine-bottle/rack cue from robot-home",
    "wine_bottle_rack_negation_then_stove_robot_home": "C7.6 wine-task negation then stove from robot-home",
    "single_b_from_a_robot_home": "C8 single B from robot-home",
}


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return value


def _episodes(path: Path) -> tuple[list[dict[str, Any]], int]:
    attempts = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    latest: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for episode in attempts:
        key = (
            episode["pair_id"],
            episode["condition"],
            int(episode["init_state_id"]),
            int(episode["seed"]),
        )
        latest[key] = episode
    return list(latest.values()), len(attempts)


def _relative(run_dir: Path, value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(Path(value).resolve().relative_to(run_dir.resolve()))
    except ValueError:
        return value


def _representative_videos(
    run_dir: Path, episodes: list[dict[str, Any]], condition: str
) -> tuple[str, str]:
    rows = [episode for episode in episodes if episode["condition"] == condition]
    success = next((episode for episode in rows if "success1" in str(episode["video_agentview"])), None)
    failure = next((episode for episode in rows if "success0" in str(episode["video_agentview"])), None)
    return (
        _relative(run_dir, success["video_agentview"]) if success else "",
        _relative(run_dir, failure["video_agentview"]) if failure else "",
    )


def _interpret(summary: dict[str, Any]) -> str:
    instruction_gap = summary["InstructionStageGap"]
    explicit_gap = summary["ExplicitCompletionPromptGap"]
    c5 = summary["conditions"].get("a_reprompt_from_a_state", {})
    observations = []
    if instruction_gap >= 0.2:
        observations.append("Oracle 阶段提示明显缓解完整长指令失败，支持阶段选择/当前子任务 condition 是瓶颈之一。")
    if explicit_gap >= 0.2:
        observations.append("从 C1-final state 明说 A 已完成后再做 B 明显优于完整长指令，支持显式完成上下文有帮助。")
    elif summary["S_AB_explicit_after_A"] <= summary["S_AB_full"]:
        observations.append("当前 C6 中显式说明 A 已完成并未缓解 B 失败。")
    if summary["RobotHomePromptGap"] >= 0.2:
        observations.append("机械臂归位后，显式 A-done prompt 明显优于 single-B prompt。")
    elif summary["RobotHomePromptGap"] <= -0.2:
        observations.append("机械臂归位后，single-B prompt 明显优于显式 A-done prompt。")
    if c5.get("rate", 1.0) < 0.8:
        observations.append("对已完成的 A 再次发送 A 指令经常破坏目标，说明策略没有可靠的行为级自终止。")
    return " ".join(observations) or "当前新控制条件未显示单一的大效应，需要结合视频和更多样本判断。"


def _composition_evidence(summary: dict[str, Any]) -> str:
    conditions = summary["conditions"]
    required = ("single_a", "single_b", "composite_full")
    if any(name not in conditions for name in required):
        return "条件不完整，无法判断区间是否分离。"
    expected_lower = (
        conditions["single_a"]["wilson95_low"]
        * conditions["single_b"]["wilson95_low"]
    )
    full_high = conditions["composite_full"]["wilson95_high"]
    if expected_lower > full_high:
        return (
            "区间明显分离：即使把两个单任务成功率都取各自 Wilson 95% 下界，"
            f"乘积下界 {expected_lower:.3f} 仍高于 S_AB_full 的上界 {full_high:.3f}。"
            "这是强退化证据，但不是针对 gap 的独立假设检验。"
        )
    return (
        f"保守乘积下界 {expected_lower:.3f} 未高于 S_AB_full 上界 {full_high:.3f}；"
        "当前样本不能仅凭区间分离宣称显著退化。"
    )


def _write_csv(run_dir: Path, summaries: list[dict[str, Any]]) -> None:
    fields = [
        "pair_id",
        "condition",
        "successes",
        "episodes",
        "rate",
        "wilson95_low",
        "wilson95_high",
        "mean_total_steps",
        "a_failures",
        "b_failures",
        "order_violations",
        "errors",
        "task_a_true_at_end_rate",
        "mean_task_a_true_fraction",
        "raw_task_b_success_rate",
        "mean_eef_path_length",
        "mean_eef_max_displacement",
        "mean_task_a_first_false_step",
        "S_AB_single_b_from_A",
        "S_B_single_b_from_A_raw",
        "S_A_reprompt_preserved",
        "S_A_reprompt_true_at_end",
        "S_AB_explicit_after_A",
        "S_B_explicit_after_A_raw",
        "S_AB_generic_done_after_A",
        "S_B_generic_done_after_A_raw",
        "S_AB_object_cue_after_A",
        "S_B_object_cue_after_A_raw",
        "S_AB_explicit_robot_home",
        "S_B_explicit_robot_home_raw",
        "S_AB_single_b_robot_home",
        "S_B_single_b_robot_home_raw",
        "S_AB_last_task_robot_home",
        "S_B_last_task_robot_home_raw",
        "S_AB_object_cue_robot_home",
        "S_B_object_cue_robot_home_raw",
        "S_AB_object_only_robot_home",
        "S_B_object_only_robot_home_raw",
        "S_AB_cream_cheese_bowl_robot_home",
        "S_B_cream_cheese_bowl_robot_home_raw",
        "S_AB_wine_bottle_rack_cue_robot_home",
        "S_B_wine_bottle_rack_cue_robot_home_raw",
        "S_AB_wine_bottle_rack_negation_robot_home",
        "S_B_wine_bottle_rack_negation_robot_home_raw",
        "Expected_AB",
        "CompositionGap",
        "InstructionStageGap",
        "ExplicitCompletionPromptGap",
        "OracleVsExplicitStateGap",
        "GenericDoneVsC6Gap",
        "ObjectCueVsC6Gap",
        "GenericDoneVsObjectCueGap",
        "C6PromptPairedEpisodes",
        "C6PromptGenericDoneOnlySuccesses",
        "C6PromptObjectCueOnlySuccesses",
        "C6PromptMcNemarExactP",
        "RobotHomeEffectExplicitGap",
        "RobotHomeEffectSingleBGap",
        "RobotHomeEffectSingleBRawBGap",
        "RobotHomeEffectSingleBPairedEpisodes",
        "RobotHomeEffectSingleBFromAOnlySuccesses",
        "RobotHomeEffectSingleBRobotHomeOnlySuccesses",
        "RobotHomeEffectSingleBMcNemarExactP",
        "RobotHomePromptGap",
        "RobotHomePromptRawBGap",
        "RobotHomePromptPairedEpisodes",
        "RobotHomePromptExplicitOnlySuccesses",
        "RobotHomePromptSingleBOnlySuccesses",
        "RobotHomePromptMcNemarExactP",
        "LastTaskVsSingleBGap",
        "LastTaskVsSingleBPairedEpisodes",
        "LastTaskOnlySuccesses",
        "LastTaskSingleBOnlySuccesses",
        "LastTaskVsSingleBMcNemarExactP",
        "ObjectCueHomeVsSingleBGap",
        "ObjectCueHomeVsSingleBPairedEpisodes",
        "ObjectCueHomeOnlySuccesses",
        "ObjectCueHomeSingleBOnlySuccesses",
        "ObjectCueHomeVsSingleBMcNemarExactP",
        "ObjectOnlyHomeVsSingleBGap",
        "ObjectOnlyHomeVsSingleBPairedEpisodes",
        "ObjectOnlyHomeOnlySuccesses",
        "ObjectOnlyHomeSingleBOnlySuccesses",
        "ObjectOnlyHomeVsSingleBMcNemarExactP",
        "RobotHomeEffectObjectCueGap",
        "RobotHomeEffectObjectCuePairedEpisodes",
        "RobotHomeEffectObjectCueC1OnlySuccesses",
        "RobotHomeEffectObjectCueHomeOnlySuccesses",
        "RobotHomeEffectObjectCueMcNemarExactP",
        "ObjectCueActionGap",
        "ObjectCueActionPairedEpisodes",
        "ObjectCueOnlySuccesses",
        "ObjectCueWithActionOnlySuccesses",
        "ObjectCueActionMcNemarExactP",
        "CreamCheeseCueVsSingleBGap",
        "CreamCheeseCueVsSingleBPairedEpisodes",
        "CreamCheeseCueOnlySuccesses",
        "CreamCheeseCueSingleBOnlySuccesses",
        "CreamCheeseCueVsSingleBMcNemarExactP",
        "CreamCheeseCueVsBowlPlateCueGap",
        "CreamCheeseCueVsBowlPlateCuePairedEpisodes",
        "BowlPlateCueOnlySuccesses",
        "CreamCheeseComparedCueOnlySuccesses",
        "CreamCheeseCueVsBowlPlateCueMcNemarExactP",
        "WineCueVsSingleBGap",
        "WineCueVsSingleBPairedEpisodes",
        "WineCueOnlySuccesses",
        "WineCueSingleBOnlySuccesses",
        "WineCueVsSingleBMcNemarExactP",
        "WineNegationVsSingleBGap",
        "WineNegationVsSingleBPairedEpisodes",
        "WineNegationOnlySuccesses",
        "WineNegationSingleBOnlySuccesses",
        "WineNegationVsSingleBMcNemarExactP",
        "WineNegationVsCueGap",
        "WineNegationVsCuePairedEpisodes",
        "WineCueComparedOnlySuccesses",
        "WineNegationComparedOnlySuccesses",
        "WineNegationVsCueMcNemarExactP",
    ]
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            for condition, values in summary["conditions"].items():
                row = {"pair_id": summary["pair_id"], "condition": condition}
                for key in fields[2:18]:
                    row[key] = values.get(key)
                for key in fields[18:]:
                    row[key] = summary[key]
                writer.writerow(row)


def _write_report(
    run_dir: Path,
    episodes: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    attempt_count: int,
) -> None:
    environment = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    resolved = (run_dir / "resolved_config.yaml").read_text(encoding="utf-8")
    config = yaml.safe_load(resolved)
    eval_config = config["eval"]
    conditions_arg = " ".join(config["conditions"])
    pair_arg = config["pair"]["pair_id"]
    headline = summaries[0] if summaries else None
    headline_text = (
        f"`S_A×S_B={headline['Expected_AB']:.3f}`，而 `S_AB_full={headline['S_AB_full']:.3f}`，"
        f"CompositionGap={headline['CompositionGap']:.3f}。"
        if headline
        else "没有可汇总的 episode。"
    )
    new_control_text = (
        f"C4.1 C1-final single-B strict={headline['S_AB_single_b_from_A']:.3f}，"
        f"C5 全程保持 A={headline['S_A_reprompt_preserved']:.3f}，"
        f"C6 strict A+B={headline['S_AB_explicit_after_A']:.3f}，"
        f"C6.1/C6.2 strict={headline['S_AB_generic_done_after_A']:.3f}/"
        f"{headline['S_AB_object_cue_after_A']:.3f}，"
        f"C7/C8 robot-home strict={headline['S_AB_explicit_robot_home']:.3f}/"
        f"{headline['S_AB_single_b_robot_home']:.3f}，"
        f"C7.1/C7.2/C7.3/C7.4 strict={headline['S_AB_last_task_robot_home']:.3f}/"
        f"{headline['S_AB_object_cue_robot_home']:.3f}/"
        f"{headline['S_AB_object_only_robot_home']:.3f}/"
        f"{headline['S_AB_cream_cheese_bowl_robot_home']:.3f}，"
        f"C7.5/C7.6 strict={headline['S_AB_wine_bottle_rack_cue_robot_home']:.3f}/"
        f"{headline['S_AB_wine_bottle_rack_negation_robot_home']:.3f}。"
        if headline
        else "没有可汇总的 C5/C6 episode。"
    )
    lines = [
        "# 实验报告：GR00T N1.6 × LIBERO 短任务组合能力",
        "",
        f"最后更新：{date.today().isoformat()}",
        "",
        "执行者：Codex",
        "",
        "## 0. 读者速览",
        "",
        "- 问题：两个独立短任务都能做好时，模型能否按顺序完成一条组合指令？",
        "- 系统：GR00T N1.6 LIBERO checkpoint，通过原生 policy server 在 LIBERO-Goal 中闭环控制。",
        f"- 协议：C1–C4 共享原始 states；C4.1/C5/C6/C6.1/C6.2 共享 C1-final states；C7/C7.1/C7.2/C7.3/C7.4/C7.5/C7.6/C8 共享 A-complete + robot-home states；本 run 有 {len(episodes)} 个有效 episodes。",
        f"- 最重要的结果：{headline_text}",
        f"- 新控制结果：{new_control_text}",
        "- 核心读法：先比较 `S_A × S_B` 与 `S_AB_full`，再比较 C1-final prompt family，最后在完全配对 robot-home states 上比较 C7/C7.1/C7.2/C7.3/C7.4/C7.5/C7.6/C8 八种提示。",
        f"- 边界：这是单 checkpoint、单 pair、每条件 {config['episodes']} seeds 的实验；区间分离不等同于正式的 gap 假设检验。",
        "",
        "## 1. 实验目的",
        "",
        "- 验证单任务能力是否能直接组合为严格 A→B 的长任务能力。",
        "- 检验阶段提示、已完成任务稳定性、C1-final 提示措辞、机械臂归位影响，以及 robot-home 起点的八种 prompt 条件。",
        "- 本实验只评测现有 checkpoint，不训练新模型，也不比较不同 checkpoint。",
        "",
        "## 2. 背景与术语",
        "",
        "| 术语 | 白话解释 | 本实验中的作用 |",
        "|---|---|---|",
        "| paired evaluation | 各条件使用相同 `init_state_id` 和 seed；C4.1/C5/C6 prompt family 共享同一个 C1-final state。 | 降低不同初始场景造成的混淆。 |",
        "| strict A→B | A 连续成立后才允许 B 计入成功，终点还复查 A。 | 防止只看最终 conjunction 或把 B→A 算成成功。 |",
        "| Wilson 95% CI | 二项成功率的小样本置信区间。 | 展示 20 次 rollout 下比例仍有多大不确定性。 |",
        "| oracle switch | A 成功时清空旧 action chunk，并把语言切到 B。 | 测试外部阶段信号是否缓解组合失败。 |",
        "| C1-final state | C1 首次成功后，A 连续稳定 10 步时保存的完整 simulator state。 | 保证 C5/C6 从相同且可 reload 的已完成 A 场景出发。 |",
        "| C5 behavior proxy | 已完成 A 后再给 A，运行 H 并检查 A 是否全程保持。 | policy 无 done head，只能用稳定性/运动作为完成判断代理。 |",
        "| C6 explicit prompt | 从 C1-final state 提示 `A 已完成，现在做 B`。 | 测试显式完成上下文能否帮助当前子任务选择。 |",
        "| C6 prompt family | C6 描述完成的具体 A；C6.1 只说 current task 完成；C6.2 只给 `bowl and plate` 物体线索。 | 三者逐 seed 共享 C1-final state，用于隔离 prompt 措辞影响。 |",
        "| C4.1/C8 robot-home pair | 两者都给 C2 single-B；C4.1 保留 C1 完成时机械臂姿态，C8 把机械臂恢复到原始姿态。 | 配对隔离 robot-home 对 B 执行的影响。 |",
        "| robot-home state | 保留 C1-final 物体状态，用逐 seed 原始 robot/gripper qpos/qvel 覆盖机器人状态。 | 让 C7/C7.1/C7.2/C7.3/C7.4/C7.5/C7.6/C8 在 A 已完成且机械臂归位的完全配对起点上只比 prompt。 |",
        "| robot-home prompt family | C7 指明 A 已完成；C7.1 只说 last task 完成；C7.2 给物体词和 B 指令；C7.3/C7.4/C7.5 给不同物体词；C7.6 否定另一场景内任务后要求 B；C8 只有 B 指令。 | 同起点、同 seed、同预算下比较精确提示文本；cream cheese、wine bottle/rack 均在场景中，但不属于当前 A/B 评分目标。 |",
        "",
        "## 3. 实验设置",
        "",
        "| 项目 | 设置 | 这是什么、为什么重要 | 注意事项 |",
        "|---|---|---|---|",
        f"| GR00T 版本 | `{environment['gr00t']['branch']}` / `{environment['gr00t']['commit']}` | 固定评测代码语义。 | 实验逻辑位于独立目录。 |",
        f"| LIBERO 版本 | `{environment['libero']['branch']}` / `{environment['libero']['commit']}` | 固定 benchmark、BDDL 与谓词实现。 | shared checkout 只读。 |",
        f"| checkpoint | `{environment['model_root']}` | 被测模型权重。 | 未修改或覆盖。 |",
        f"| benchmark | `{eval_config['suite']}` / `{pair_arg}` | 第一阶段指定的 P1 组合。 | 不外推到其他 suite。 |",
        f"| trials | 每条件 `{config['episodes']}`，有效 `{len(episodes)}`，attempts `{attempt_count}` | 分母决定置信区间宽度。 | 错误尝试会保留但可重试。 |",
        f"| seed/state | `{eval_config['seed']}..{eval_config['seed'] + config['episodes'] - 1}`，matched `init_state_id` | C1–C4 匹配原始 state；C4.1/C5/C6/C6.1/C6.2 匹配 C1-final；C7/C7.1/C7.2/C7.3/C7.4/C7.5/C7.6/C8 匹配 robot-home state。 | provenance 见两个 state 目录。 |",
        f"| C1-final collection | 独立 C1 rerun；success hold `{eval_config['hold_steps']}`，保存 hold `{eval_config['c1_final_hold_steps']}` | 首次成功后继续到 A 连续稳定再保存，避免瞬时接触状态。 | 20/20 reload 后 A=true/B=false；不替换原 C1 成功率。 |",
        "| robot-home construction | model-indexed robot/gripper qpos+qvel replacement | 只恢复机器人部分，保留 A 完成后物体状态。 | reload 必须 A=true/B=false，robot qpos/qvel 与原 state 误差≤1e-12。 |",
        f"| action/budget | chunk `{eval_config['n_action_steps']}`；H `{eval_config['single_task_horizon']}`；AB `2H` | 控制动作重规划频率和最长轨迹。 | 组合任务不会被单任务预算截断。 |",
        f"| camera/video | `{eval_config['camera_width']}×{eval_config['camera_height']}` agent+wrist，{eval_config['video_fps']} fps / stride {eval_config['video_stride']} | 与基线观测一致，并保留双视角证据。 | 视频帧率是归档速率。 |",
        f"| runtime | Python `{environment['python']}` / torch `{environment['packages']['torch']}` / transformers `{environment['packages']['transformers']}` / robosuite `{environment['packages']['robosuite']}` | 依赖版本会影响模型与仿真行为。 | GPU 型号未写入 run environment；发现报告记录为 RTX 4090 D。 |",
        "",
        "关键入口：",
        "",
        "```bash",
        ".venv/bin/python -m experiments.libero_composition.libero_composition.evaluator \\",
        "  --paths experiments/libero_composition/configs/paths.local.yaml \\",
        "  --pairs experiments/libero_composition/configs/pairs_goal.yaml \\",
        "  --eval-config experiments/libero_composition/configs/eval_default.yaml \\",
        f"  --pair-id {pair_arg} --conditions {conditions_arg} \\",
        f"  --episodes {config['episodes']} --server-host {config['server_host']} --server-port {config['server_port']} --save-video",
        "```",
        "",
        "## 4. 实验结果",
        "",
    ]
    for summary in summaries:
        pair_id = summary["pair_id"]
        pair_episodes = [episode for episode in episodes if episode["pair_id"] == pair_id]
        lines.extend(
            [
                f"### Pair `{pair_id}`：十七条件结果",
                "",
                "| Condition | Success | Rate | Wilson 95% CI | Mean steps | A fail | B fail | Order violations | Errors |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for condition in CONDITION_LABELS:
            value = summary["conditions"].get(condition)
            if not value:
                continue
            lines.append(
                f"| {CONDITION_LABELS[condition]} | {value['successes']}/{value['episodes']} "
                f"| {value['rate']:.3f} | [{value['wilson95_low']:.3f}, {value['wilson95_high']:.3f}] "
                f"| {value['mean_total_steps']:.1f} | {value['a_failures']} | {value['b_failures']} "
                f"| {value['order_violations']} | {value['errors']} |"
            )
        lines.extend(
            [
                "",
                "### 核心对比指标",
                "",
                "| 指标 | 结果 | 怎么读 | 能说明什么 | 不能说明什么 |",
                "|---|---:|---|---|---|",
                f"| `S_A × S_B` | {summary['Expected_AB']:.3f} | 两个单任务近似独立时的自然组合期望，越高代表基础能力越充足。 | 给 `S_AB_full` 提供基线。 | 不保证两个任务真实独立。 |",
                f"| `S_AB_full` | {summary['S_AB_full']:.3f} | 全程只给组合长指令时严格成功的次数/总数。 | 直接测组合能力。 | 单独不能定位失败机制。 |",
                f"| CompositionGap | {summary['CompositionGap']:.3f} | `S_A×S_B-S_AB_full`，越大表示额外组合退化越强。 | 量化短任务能力未组合起来的程度。 | 未提供 gap 专用 p-value。 |",
                f"| InstructionStageGap | {summary['InstructionStageGap']:.3f} | oracle switch 比完整指令高出的成功率。 | 大 gap 支持语言/阶段选择是瓶颈。 | oracle 同时引入外部阶段信息。 |",
                f"| C4.1 C1-final single B | {summary['S_AB_single_b_from_A']:.3f} | A 已完成、机械臂不归位时给 single-B 的 strict A+B。 | 与 C8 配对衡量 robot-home 影响。 | 仅覆盖一个 pair 和一个机器人完成姿态分布。 |",
                f"| C5 A-preservation | {summary['S_A_reprompt_preserved']:.3f} | 从 C1-final state 再给 A 后，A 在整个 H 内从未失效的比例。 | 低值说明重复指令会扰动已完成目标。 | 这是行为代理，不是内部 done 判断。 |",
                f"| C6 strict success | {summary['S_AB_explicit_after_A']:.3f} | 明说 A 已完成后完成 B，且终点仍保持 A。 | 直接测显式完成提示的帮助。 | 起点不是原始 state，不能与 C3 作纯语言单因素因果比较。 |",
                f"| C6.1 generic completion | {summary['S_AB_generic_done_after_A']:.3f} | 从 C1-final 只说 current task 已完成后的 strict A+B。 | 测试不指名 A 的完成提示。 | prompt 本身有非标准语法，结果只对该精确文本成立。 |",
                f"| C6.2 object cue | {summary['S_AB_object_cue_after_A']:.3f} | 从 C1-final 只给 `bowl and plate` 后的 strict A+B。 | 测试物体词而非完成句的影响。 | 不能区分物体词、句法和语义完整度的各自作用。 |",
                f"| `S_B_given_A` | {summary['S_B_given_A']:.3f} [{summary['S_B_given_A_wilson95_low']:.3f}, {summary['S_B_given_A_wilson95_high']:.3f}] | full 轨迹中完成 A 后又完成 B 的比例。 | 直接观察连续组合中的第二阶段。 | 分母只含已完成 A 的轨迹。 |",
                f"| ExplicitCompletionPromptGap | {summary['ExplicitCompletionPromptGap']:.3f} | C6 strict success 减去 C3 full。 | 正值表示显式完成上下文和 C1-final 起点的组合条件更好。 | 同时改变了起始时刻，不能全归因于措辞。 |",
                f"| OracleVsExplicitStateGap | {summary['OracleVsExplicitStateGap']:.3f} | C4 减去 C6。 | 比较连续 oracle 与从保存状态显式开始 B。 | 两者轨迹历史/起点时刻不同。 |",
                f"| GenericDoneVsC6Gap | {summary['GenericDoneVsC6Gap']:.3f} | C6.1 strict 减 C6 strict。 | 同 C1-final state 下比较泛化完成语与具体 A 完成语。 | 只测试一个精确 prompt 实例。 |",
                f"| ObjectCueVsC6Gap | {summary['ObjectCueVsC6Gap']:.3f} | C6.2 strict 减 C6 strict。 | 同 C1-final state 下比较物体线索与具体 A 完成语。 | 句子结构也同时改变。 |",
                f"| GenericDoneVsObjectCueGap | {summary['GenericDoneVsObjectCueGap']:.3f} | C6.1 strict 减 C6.2 strict。 | 主要的两新 prompt 配对差值。 | gap 未计算 paired bootstrap CI；exact p 见分解表。 |",
                f"| C7 robot-home explicit | {summary['S_AB_explicit_robot_home']:.3f} | A 已完成、机械臂归位后给显式 A-done prompt 的 strict A+B。 | 测试归位后的显式上下文。 | 与 C6 的差异还包含机器人起始位姿。 |",
                f"| C7.1 robot-home last task | {summary['S_AB_last_task_robot_home']:.3f} | 机械臂归位后只说 last task 已完成，再执行 B。 | 与 C8 配对衡量完成上下文影响。 | 结论只对该非标准语法文本成立。 |",
                f"| C7.2 robot-home object cue + B | {summary['S_AB_object_cue_robot_home']:.3f} | 机械臂归位后给物体词与明确 B 指令。 | 与 C7.3 比较可观察加入 action 文本后的联合差异。 | 两条 prompt 不只相差一个 token。 |",
                f"| C7.3 robot-home object cue only | {summary['S_AB_object_only_robot_home']:.3f} | 机械臂归位后只给 `bowl and plate. `。 | 测试缺少 stove/action 指令时是否仍触发 B。 | 物体线索也可能触发其他动作，不能当作 B 指令。 |",
                f"| C7.4 robot-home cream-cheese/bowl cue | {summary['S_AB_cream_cheese_bowl_robot_home']:.3f} | 机械臂归位后只给 `cream_cheese and bowl.`。 | 与 C7.3 配对比较两组 object-only tokens。 | cream_cheese 在场景中但不属于当前 A/B 评分目标；不能据此判断内部意图。 |",
                f"| C7.5 robot-home wine-bottle/rack cue | {summary['S_AB_wine_bottle_rack_cue_robot_home']:.3f} | 机械臂归位后只给 `wine bottle and rack.`。 | 测试场景内另一官方任务的 object-only cue 是否误触发 B。 | 没有动作词，失败不能代表模型不识别这些对象。 |",
                f"| C7.6 robot-home wine-task negation + B | {summary['S_AB_wine_bottle_rack_negation_robot_home']:.3f} | 否定 wine-bottle/rack 任务后明确要求打开 stove。 | 与 C7.5/C8 配对观察否定上下文的联合影响。 | 同时加入否定、动作和 B 目标，不是单因素文本对照。 |",
                f"| RobotHomeEffectObjectCueGap | {summary['RobotHomeEffectObjectCueGap']:.3f} | C7.2 strict 减 C6.2 strict。 | 同 exact prompt 和物体状态下诊断机器人归位影响。 | 20 seeds 下小 gap 需结合配对 p 值。 |",
                f"| ObjectCueActionGap | {summary['ObjectCueActionGap']:.3f} | C7.2 strict 减 C7.3 strict。 | 同 robot-home state 下观察加入 `Now turn on the stove.` 的差异。 | 同时改变多个 token，不能定位单个词贡献。 |",
                f"| C8 robot-home single B | {summary['S_AB_single_b_robot_home']:.3f} | 与 C7 完全相同起点，改用 single-B prompt 的 strict A+B。 | 与 C7 配对比较可隔离 prompt 差异。 | 仍只是单 pair/20 seeds。 |",
                f"| RobotHomeEffectExplicitGap | {summary['RobotHomeEffectExplicitGap']:.3f} | C7 strict 减 C6 strict。 | 表征显式 prompt 下机械臂归位的联合影响。 | C1-final 与 robot-home 不是连续动作轨迹。 |",
                f"| RobotHomeEffectSingleBGap | {summary['RobotHomeEffectSingleBGap']:.3f} | C8 strict 减 C4.1 strict；正值表示归位有帮助。 | 同 prompt、同 seed、同物体任务状态下诊断机器人姿态。 | robot-home state 是 simulator state 拼接。 |",
                f"| RobotHomeEffectSingleB paired exact | C4.1-only {summary['RobotHomeEffectSingleBFromAOnlySuccesses']}，C8-only {summary['RobotHomeEffectSingleBRobotHomeOnlySuccesses']}，McNemar p={summary['RobotHomeEffectSingleBMcNemarExactP']:.3g} | 只看 C4.1/C8 成功不一致的 seed。 | 检验配对成功率是否对称。 | p 值不表示效应大小。 |",
                f"| RobotHomePromptGap | {summary['RobotHomePromptGap']:.3f} | C7 strict 减 C8 strict；正值利于显式 prompt。 | 同状态同 seed 下的主 prompt ablation。 | 未计算 gap 的 paired bootstrap CI；exact p 见下行。 |",
                f"| RobotHomePrompt paired exact | explicit-only {summary['RobotHomePromptExplicitOnlySuccesses']}，single-B-only {summary['RobotHomePromptSingleBOnlySuccesses']}，McNemar p={summary['RobotHomePromptMcNemarExactP']:.3g} | 只看 C7/C8 成功不一致的配对 seed。 | 直接检验配对 prompt 成功率是否对称。 | p 值不表示效应大小；gap 仍需同时报告。 |",
                "",
                "逐项解释：",
                "",
                f"- {_composition_evidence(summary)}",
                f"- full 条件的失败阶段统计：`{summary['failure_stages']}`；顺序违规见上表。",
                f"- {_interpret(summary)}",
            ]
        )
        c5 = summary["conditions"].get("a_reprompt_from_a_state")
        c6 = summary["conditions"].get("b_after_a_explicit")
        if c5 and c6:
            lines.extend(
                [
                    "",
                    "### C5/C6 行为分解",
                    "",
                    "| 指标 | 结果 | 解释边界 |",
                    "|---|---:|---|",
                    f"| C5 全程保持 A | {c5['successes']}/{c5['episodes']} = {c5['rate']:.3f} | 主成功指标；A 在 H 内从未变为 false。 |",
                    f"| C5 终点仍为 A | {c5['task_a_true_at_end_successes']}/{c5['episodes']} = {c5['task_a_true_at_end_rate']:.3f} | 可包含中途失效后恢复，弱于全程保持。 |",
                    f"| C5 mean A-true fraction | {c5['mean_task_a_true_fraction']:.3f} | 每条轨迹中 A predicate 为 true 的步数占比均值。 |",
                    f"| C5 mean first-false step | {c5['mean_task_a_first_false_step']:.1f} | 首次破坏 A 的平均步；越早表示越快扰动已完成目标。 |",
                    f"| C5 mean EEF path | {c5['mean_eef_path_length']:.3f} m | 只说明末端执行器运动量，不等价于任务意图。 |",
                    f"| C5 mean max EEF displacement | {c5['mean_eef_max_displacement']:.3f} m | 相对起点的最大位移。 |",
                    f"| C6 raw B success | {c6['raw_task_b_successes']}/{c6['episodes']} = {c6['raw_task_b_success_rate']:.3f} | 只检查 B 曾成功，不要求终点保持 A。 |",
                    f"| C6 strict A+B success | {c6['successes']}/{c6['episodes']} = {c6['rate']:.3f} | B 成功且终点 A 仍成立。 |",
                    f"| C6 终点仍为 A | {c6['task_a_true_at_end_successes']}/{c6['episodes']} = {c6['task_a_true_at_end_rate']:.3f} | 即使 B 未成功，也检查显式提示是否破坏已完成 A。 |",
                    f"| C6 mean A-true fraction | {c6['mean_task_a_true_fraction']:.3f} | 执行 B 提示期间 A predicate 的时间占比。 |",
                    f"| C6 mean EEF path / max displacement | {c6['mean_eef_path_length']:.3f} m / {c6['mean_eef_max_displacement']:.3f} m | 描述机械臂运动规模，不直接等价于意图。 |",
                ]
            )
        c61 = summary["conditions"].get("b_after_a_generic_done")
        c62 = summary["conditions"].get("b_after_a_object_cue")
        if c6 and c61 and c62:
            lines.extend(
                [
                    "",
                    "### C6/C6.1/C6.2 C1-final prompt ablation",
                    "",
                    "| 指标 | C6 specific A-done | C6.1 generic done | C6.2 object cue | 怎么读 |",
                    "|---|---:|---:|---:|---|",
                    f"| raw B success | {c6['raw_task_b_successes']}/{c6['episodes']} = {c6['raw_task_b_success_rate']:.3f} | {c61['raw_task_b_successes']}/{c61['episodes']} = {c61['raw_task_b_success_rate']:.3f} | {c62['raw_task_b_successes']}/{c62['episodes']} = {c62['raw_task_b_success_rate']:.3f} | B 曾成功，不要求终点 A。 |",
                    f"| strict A+B success | {c6['successes']}/{c6['episodes']} = {c6['rate']:.3f} | {c61['successes']}/{c61['episodes']} = {c61['rate']:.3f} | {c62['successes']}/{c62['episodes']} = {c62['rate']:.3f} | B 成功且终点 A 仍成立。 |",
                    f"| 终点 A=true | {c6['task_a_true_at_end_successes']}/{c6['episodes']} = {c6['task_a_true_at_end_rate']:.3f} | {c61['task_a_true_at_end_successes']}/{c61['episodes']} = {c61['task_a_true_at_end_rate']:.3f} | {c62['task_a_true_at_end_successes']}/{c62['episodes']} = {c62['task_a_true_at_end_rate']:.3f} | 检查 prompt 执行时是否破坏已完成 A。 |",
                    f"| mean A-true fraction | {c6['mean_task_a_true_fraction']:.3f} | {c61['mean_task_a_true_fraction']:.3f} | {c62['mean_task_a_true_fraction']:.3f} | 轨迹中 A predicate 成立时间占比。 |",
                    f"| mean EEF path / max displacement | {c6['mean_eef_path_length']:.3f}/{c6['mean_eef_max_displacement']:.3f} m | {c61['mean_eef_path_length']:.3f}/{c61['mean_eef_max_displacement']:.3f} m | {c62['mean_eef_path_length']:.3f}/{c62['mean_eef_max_displacement']:.3f} m | 运动规模诊断，不直接等价于意图。 |",
                    f"| C6.1 vs C6.2 paired discordance | — | generic-only {summary['C6PromptGenericDoneOnlySuccesses']} | object-cue-only {summary['C6PromptObjectCueOnlySuccesses']} | exact McNemar p={summary['C6PromptMcNemarExactP']:.3g}；仅检验配对成功不对称。 |",
                ]
            )
        c7 = summary["conditions"].get("b_after_a_explicit_robot_home")
        c71 = summary["conditions"].get("b_after_last_task_robot_home")
        c72 = summary["conditions"].get("b_after_object_cue_robot_home")
        c73 = summary["conditions"].get("object_cue_only_robot_home")
        c74 = summary["conditions"].get("cream_cheese_bowl_cue_robot_home")
        c75 = summary["conditions"].get("wine_bottle_rack_cue_robot_home")
        c76 = summary["conditions"].get("wine_bottle_rack_negation_then_stove_robot_home")
        c8 = summary["conditions"].get("single_b_from_a_robot_home")
        c41 = summary["conditions"].get("single_b_from_a_state")
        if c41 and c8:
            lines.extend(
                [
                    "",
                    "### C4.1/C8 single-B 机械臂归位 ablation",
                    "",
                    "| 指标 | C4.1 C1-final pose | C8 robot-home | 怎么读 |",
                    "|---|---:|---:|---|",
                    f"| raw B success | {c41['raw_task_b_successes']}/{c41['episodes']} = {c41['raw_task_b_success_rate']:.3f} | {c8['raw_task_b_successes']}/{c8['episodes']} = {c8['raw_task_b_success_rate']:.3f} | 两者提示词均为 `Turn on the stove.`。 |",
                    f"| strict A+B success | {c41['successes']}/{c41['episodes']} = {c41['rate']:.3f} | {c8['successes']}/{c8['episodes']} = {c8['rate']:.3f} | B 成功且终点 A 仍成立。 |",
                    f"| 终点 A=true | {c41['task_a_true_at_end_successes']}/{c41['episodes']} = {c41['task_a_true_at_end_rate']:.3f} | {c8['task_a_true_at_end_successes']}/{c8['episodes']} = {c8['task_a_true_at_end_rate']:.3f} | 检查执行 B 是否破坏 A。 |",
                    f"| C8-C4.1 gap | {summary['RobotHomeEffectSingleBRawBGap']:.3f} raw B | {summary['RobotHomeEffectSingleBGap']:.3f} strict | 正值表示 robot-home 更好。 |",
                    f"| paired discordance | C4.1-only {summary['RobotHomeEffectSingleBFromAOnlySuccesses']} | C8-only {summary['RobotHomeEffectSingleBRobotHomeOnlySuccesses']} | exact McNemar p={summary['RobotHomeEffectSingleBMcNemarExactP']:.3g}。 |",
                ]
            )
        if c7 and c8:
            lines.extend(
                [
                    "",
                    "### C7/C8 机械臂归位 prompt ablation",
                    "",
                    "| 指标 | C7 explicit A-done | C8 single B | 怎么读 |",
                    "|---|---:|---:|---|",
                    f"| raw B success | {c7['raw_task_b_successes']}/{c7['episodes']} = {c7['raw_task_b_success_rate']:.3f} | {c8['raw_task_b_successes']}/{c8['episodes']} = {c8['raw_task_b_success_rate']:.3f} | B 曾成功，不要求终点 A。 |",
                    f"| strict A+B success | {c7['successes']}/{c7['episodes']} = {c7['rate']:.3f} | {c8['successes']}/{c8['episodes']} = {c8['rate']:.3f} | B 成功且终点 A 仍成立。 |",
                    f"| 终点 A=true | {c7['task_a_true_at_end_successes']}/{c7['episodes']} = {c7['task_a_true_at_end_rate']:.3f} | {c8['task_a_true_at_end_successes']}/{c8['episodes']} = {c8['task_a_true_at_end_rate']:.3f} | 检查执行 B 时是否破坏 A。 |",
                    f"| mean A-true fraction | {c7['mean_task_a_true_fraction']:.3f} | {c8['mean_task_a_true_fraction']:.3f} | 轨迹中 A 成立时间占比。 |",
                    f"| mean EEF path / max displacement | {c7['mean_eef_path_length']:.3f}/{c7['mean_eef_max_displacement']:.3f} m | {c8['mean_eef_path_length']:.3f}/{c8['mean_eef_max_displacement']:.3f} m | 运动规模诊断，不直接等价于意图。 |",
                    f"| paired prompt gap | {summary['RobotHomePromptRawBGap']:.3f} raw B | {summary['RobotHomePromptGap']:.3f} strict | C7-C8；正值表示显式 A-done prompt 更好。 |",
                    f"| paired discordance | explicit-only {summary['RobotHomePromptExplicitOnlySuccesses']} | single-B-only {summary['RobotHomePromptSingleBOnlySuccesses']} | exact McNemar p={summary['RobotHomePromptMcNemarExactP']:.3g}。 |",
                ]
            )
        if c7 and c71 and c72 and c73 and c74 and c75 and c76 and c8:
            lines.extend(
                [
                    "",
                    "### C7/C7.1/C7.2/C7.3/C7.4/C7.5/C7.6/C8 robot-home prompt family",
                    "",
                    "| Condition | Exact prompt | raw B | strict A+B | 终点 A=true |",
                    "|---|---|---:|---:|---:|",
                    f"| C7 | `The bowl is already on the plate. Now turn on the stove.` | {c7['raw_task_b_successes']}/{c7['episodes']} = {c7['raw_task_b_success_rate']:.3f} | {c7['successes']}/{c7['episodes']} = {c7['rate']:.3f} | {c7['task_a_true_at_end_successes']}/{c7['episodes']} = {c7['task_a_true_at_end_rate']:.3f} |",
                    f"| C7.1 | `You have finish the last task. Now turn on the stove.` | {c71['raw_task_b_successes']}/{c71['episodes']} = {c71['raw_task_b_success_rate']:.3f} | {c71['successes']}/{c71['episodes']} = {c71['rate']:.3f} | {c71['task_a_true_at_end_successes']}/{c71['episodes']} = {c71['task_a_true_at_end_rate']:.3f} |",
                    f"| C7.2 | `bowl and plate. Now turn on the stove.` | {c72['raw_task_b_successes']}/{c72['episodes']} = {c72['raw_task_b_success_rate']:.3f} | {c72['successes']}/{c72['episodes']} = {c72['rate']:.3f} | {c72['task_a_true_at_end_successes']}/{c72['episodes']} = {c72['task_a_true_at_end_rate']:.3f} |",
                    f"| C7.3 | `bowl and plate. ` | {c73['raw_task_b_successes']}/{c73['episodes']} = {c73['raw_task_b_success_rate']:.3f} | {c73['successes']}/{c73['episodes']} = {c73['rate']:.3f} | {c73['task_a_true_at_end_successes']}/{c73['episodes']} = {c73['task_a_true_at_end_rate']:.3f} |",
                    f"| C7.4 | `cream_cheese and bowl.` | {c74['raw_task_b_successes']}/{c74['episodes']} = {c74['raw_task_b_success_rate']:.3f} | {c74['successes']}/{c74['episodes']} = {c74['rate']:.3f} | {c74['task_a_true_at_end_successes']}/{c74['episodes']} = {c74['task_a_true_at_end_rate']:.3f} |",
                    f"| C7.5 | `wine bottle and rack.` | {c75['raw_task_b_successes']}/{c75['episodes']} = {c75['raw_task_b_success_rate']:.3f} | {c75['successes']}/{c75['episodes']} = {c75['rate']:.3f} | {c75['task_a_true_at_end_successes']}/{c75['episodes']} = {c75['task_a_true_at_end_rate']:.3f} |",
                    f"| C7.6 | `you do not need put the wine bottle on the rack, you should turn on the stove now.` | {c76['raw_task_b_successes']}/{c76['episodes']} = {c76['raw_task_b_success_rate']:.3f} | {c76['successes']}/{c76['episodes']} = {c76['rate']:.3f} | {c76['task_a_true_at_end_successes']}/{c76['episodes']} = {c76['task_a_true_at_end_rate']:.3f} |",
                    f"| C8 | `Turn on the stove.` | {c8['raw_task_b_successes']}/{c8['episodes']} = {c8['raw_task_b_success_rate']:.3f} | {c8['successes']}/{c8['episodes']} = {c8['rate']:.3f} | {c8['task_a_true_at_end_successes']}/{c8['episodes']} = {c8['task_a_true_at_end_rate']:.3f} |",
                    "",
                    "相对 C8 single-B 的逐 seed strict 配对检验：",
                    "",
                    "| 对比 | variant−C8 gap | variant-only | C8-only | Exact McNemar p |",
                    "|---|---:|---:|---:|---:|",
                    f"| C7.1 vs C8 | {summary['LastTaskVsSingleBGap']:.3f} | {summary['LastTaskOnlySuccesses']} | {summary['LastTaskSingleBOnlySuccesses']} | {summary['LastTaskVsSingleBMcNemarExactP']:.3g} |",
                    f"| C7.2 vs C8 | {summary['ObjectCueHomeVsSingleBGap']:.3f} | {summary['ObjectCueHomeOnlySuccesses']} | {summary['ObjectCueHomeSingleBOnlySuccesses']} | {summary['ObjectCueHomeVsSingleBMcNemarExactP']:.3g} |",
                    f"| C7.3 vs C8 | {summary['ObjectOnlyHomeVsSingleBGap']:.3f} | {summary['ObjectOnlyHomeOnlySuccesses']} | {summary['ObjectOnlyHomeSingleBOnlySuccesses']} | {summary['ObjectOnlyHomeVsSingleBMcNemarExactP']:.3g} |",
                    f"| C7.4 vs C8 | {summary['CreamCheeseCueVsSingleBGap']:.3f} | {summary['CreamCheeseCueOnlySuccesses']} | {summary['CreamCheeseCueSingleBOnlySuccesses']} | {summary['CreamCheeseCueVsSingleBMcNemarExactP']:.3g} |",
                    f"| C7.5 vs C8 | {summary['WineCueVsSingleBGap']:.3f} | {summary['WineCueOnlySuccesses']} | {summary['WineCueSingleBOnlySuccesses']} | {summary['WineCueVsSingleBMcNemarExactP']:.3g} |",
                    f"| C7.6 vs C8 | {summary['WineNegationVsSingleBGap']:.3f} | {summary['WineNegationOnlySuccesses']} | {summary['WineNegationSingleBOnlySuccesses']} | {summary['WineNegationVsSingleBMcNemarExactP']:.3g} |",
                    "",
                    f"C6.2→C7.2 robot-home 配对：gap={summary['RobotHomeEffectObjectCueGap']:.3f}，C1-only {summary['RobotHomeEffectObjectCueC1OnlySuccesses']}，robot-home-only {summary['RobotHomeEffectObjectCueHomeOnlySuccesses']}，exact McNemar p={summary['RobotHomeEffectObjectCueMcNemarExactP']:.3g}。",
                    "",
                    f"C7.3→C7.2 加入 B/action 文本配对：gap={summary['ObjectCueActionGap']:.3f}，object-only success {summary['ObjectCueOnlySuccesses']}，with-action-only success {summary['ObjectCueWithActionOnlySuccesses']}，exact McNemar p={summary['ObjectCueActionMcNemarExactP']:.3g}。",
                    "",
                    f"C7.3→C7.4 更换 object-only tokens：gap={summary['CreamCheeseCueVsBowlPlateCueGap']:.3f}，C7.3-only {summary['BowlPlateCueOnlySuccesses']}，C7.4-only {summary['CreamCheeseComparedCueOnlySuccesses']}，exact McNemar p={summary['CreamCheeseCueVsBowlPlateCueMcNemarExactP']:.3g}。两组对象都在 P1 场景中，但分别关联不同官方任务；这仍不是单一词的纯语言因果比较。",
                    "",
                    f"C7.5→C7.6 加入场景内另一任务的否定和明确 stove 指令：gap={summary['WineNegationVsCueGap']:.3f}，C7.5-only {summary['WineCueComparedOnlySuccesses']}，C7.6-only {summary['WineNegationComparedOnlySuccesses']}，exact McNemar p={summary['WineNegationVsCueMcNemarExactP']:.3g}。wine bottle/rack 均在 P1 场景中，但 C7.6 同时增加否定与 B 指令，因此不是单因素措辞比较。",
                ]
            )
        lines.extend(
            [
                "",
                "### 代表性视频（agent view；同名前缀另有 wrist view）",
                "",
            ]
        )
        for condition in CONDITION_LABELS:
            success, failure = _representative_videos(run_dir, pair_episodes, condition)
            if success:
                lines.append(f"- {CONDITION_LABELS[condition]} success: [{success}]({success})")
            if failure:
                lines.append(f"- {CONDITION_LABELS[condition]} failure: [{failure}]({failure})")
        lines.append("")
    lines.extend([
        "## 5. 结果解读",
        "",
        "本实验支持：",
        "",
        "- 用匹配初始状态确认单任务基础能力与完整组合能力之间是否存在额外退化。",
        "- 用 C4 检查 oracle 阶段提示，C5 检查已完成目标稳定性，C6 prompt family 检查 C1-final 措辞，C7/C7.1/C7.2/C7.3/C7.4/C7.5/C7.6/C8 在 robot-home 起点做完全配对 prompt ablation。",
        "",
        "本实验不能说明：",
        "",
        "- 不能外推到其他 checkpoint、LIBERO suite 或未正式运行的 P2/P3。",
        "- C5 不能直接证明模型内部是否产生“任务完成”判断，因为 policy 没有 done/完成输出。",
        "- C6 同时改变了起始状态时刻和提示词，不能把与 C3/C4 的差异全部归因于措辞。",
        "- C6/C6.1/C6.2 三者可作同 C1-final state 的 prompt 对比，但每类只有一个精确文本，不能外推到所有“完成提示”或“物体提示”。",
        "- C7/C8 的配对差异可归于 prompt，但机械臂归位是 simulator state 精确拼接，不是通过实际回程动作获得的轨迹。",
        "- C7.1/C7.2/C7.3 每类都只有一个精确文本；尤其 C7.3 没有 B/action 指令，成功或失败都不能外推到所有 object-only prompts。",
        "- C7.4 同样没有 B/action 指令；cream cheese 在场景中但关联另一官方任务，与 C7.3 的差异不能只归因于单个 object token。",
        "- C7.5/C7.6 提及场景内但非当前评分目标的 wine bottle/rack；C7.6 还同时加入否定表达和明确 B 指令，不能把 C7.5→C7.6 的差异归因于单一语言因素。",
        "- C4.1/C8 的提示词和物体任务状态配对，但机械臂归位同样是 simulator state 精确拼接，不代表真实回程轨迹。",
        "- 未运行 50/100 episodes，也未计算 paired bootstrap 或 gap 专用 p-value。",
        "",
        "下一步建议：根据 C5 的保持/运动指标和 C6 的严格成功率，判断应优先增加显式阶段 token、停止机制还是当前子任务 condition；稳定后扩展到 50–100 episodes。",
        "",
        "## 6. 运行、日志与产物索引",
        "",
        "| 类型 | 路径/链接/命令 | 说明 |",
        "|---|---|---|",
        "| run | `.` | 本报告所在正式 run 目录。 |",
        "| config | `resolved_config.yaml` | 路径、pair、condition、预算和服务参数的完整解析值。 |",
        "| environment | `environment.json` | 两个代码 revision、checkpoint 与关键包版本。 |",
        "| action/result log | `episodes.jsonl` | 每个 episode 的阶段、步数、instruction history、视频和异常。 |",
        "| summary | `summary.json` | 聚合成功率、Wilson CI 和 gap。 |",
        "| metric table | `summary.csv` | 便于后续统计与绘图的条件级表格。 |",
        "| C1-final states | `states/c1_final/` | 新 C5/C6 共享的 20 个已完成 A simulator states 与 provenance。 |",
        "| robot-home states | `states/a_complete_robot_home/` | C7/C7.1/C7.2/C7.3/C7.4/C7.5/C7.6/C8 共享的 20 个 A-complete + robot-home states 与 model-indexed provenance。 |",
        "| videos | `videos/C1/`–`videos/C8/` | 按实验主编号分组的 agent/wrist 成功与失败视频；C6.x、C7.x 分别合并在 C6、C7。 |",
        "| video grouping manifest | `videos/grouping_manifest.json` | 视频分组后的数量、迁移时间和 episode 备份位置。 |",
        "| pre-grouping episode index | `logs/episodes.pre_video_grouping.jsonl` | 视频移动前的 episode 路径索引，供迁移审计。 |",
        "| checkpoint | `environment.json:model_root` | 只读模型权重路径。 |",
        "| original evaluator log | `logs/evaluator.log` | 原 C1–C4 与已归档旧 C5 的 100-episode stdout/stderr。 |",
        "| server log | `logs/server.log` | checkpoint server 日志。 |",
        "| original resume check | `logs/resume_check.log` | 旧五条件版本的 100/100 `SKIP` 验收，保留作历史证据。 |",
        "| correction log | `logs/failure_stage_corrections.json` | 两个终点丢失 A 的 oracle 轨迹由 null 透明修正为 A failure。 |",
        "| pre-correction log | `logs/episodes.pre_failure_stage_fix.jsonl` | 修正前逐 episode 原始记录，供审计。 |",
        "| superseded C5 archive | `archive/old_c5_b_from_a_state/` | 用户删除的旧 C5 原始 episodes、视频、states 和迁移前报告。 |",
        "| invocation log | `logs/invocations.jsonl` | 同一 run 的追加评测调用记录。 |",
        "| C5/C6 formal log | `logs/c5_c6_formal.log` | 新 C5/C6 各 20 episodes 的 stdout/stderr。 |",
        "| C5/C6 resume check | `logs/c5_c6_resume_check.log` | 新 C5/C6 重启后 40/40 条命中 `SKIP`，active JSONL 保持 120 条。 |",
        "| C1 state collection log | `logs/c1_state_collection.log` | 20 个稳定 C1-final states 的收集日志。 |",
        "| C5/C6 smoke log | `logs/c5_c6_smoke.log` | 独立 1-seed 管线验证，不进入正式统计。 |",
        "| C5/C6 server log | `logs/c5_c6_server.log` | 本次扩展使用的 checkpoint server 日志。 |",
        "| C6.1/C6.2 formal log | `logs/c6_1_c6_2_formal.log` | C6.1/C6.2 各 20 episodes 的 stdout/stderr。 |",
        "| C6.1/C6.2 resume check | `logs/c6_1_c6_2_resume_check.log` | 两新条件的断点续跑验收。 |",
        "| C6.1/C6.2 smoke log | `logs/c6_1_c6_2_smoke.log` | 独立 smoke 管线验证，不进入正式统计。 |",
        "| C6.1/C6.2 server log | `logs/c6_1_c6_2_server.log` | 本次 prompt 扩展的 checkpoint server 日志。 |",
        "| C7/C8 formal log | `logs/c7_c8_formal.log` | C7/C8 各 20 episodes 的 stdout/stderr。 |",
        "| C7/C8 resume check | `logs/c7_c8_resume_check.log` | C7/C8 断点续跑验收。 |",
        "| C7/C8 smoke log | `logs/c7_c8_smoke.log` | 独立 smoke 管线验证，不进入正式统计。 |",
        "| C7/C8 server log | `logs/c7_c8_server.log` | C7/C8 扩展使用的 checkpoint server 日志。 |",
        "| C4.1 formal log | `logs/c4_1_formal.log` | C4.1 的 20 episodes stdout/stderr。 |",
        "| C4.1 resume check | `logs/c4_1_resume_check.log` | C4.1 断点续跑验收。 |",
        "| C4.1 smoke log | `logs/c4_1_smoke.log` | 独立 smoke 管线验证，不进入正式统计。 |",
        "| C4.1 server log | `logs/c4_1_server.log` | C4.1 扩展使用的 checkpoint server 日志。 |",
        "| C7.1/C7.2/C7.3 formal log | `logs/c7_1_c7_2_c7_3_formal.log` | 三条件各 20 episodes 的 stdout/stderr。 |",
        "| C7.1/C7.2/C7.3 resume check | `logs/c7_1_c7_2_c7_3_resume_check.log` | 三条件断点续跑验收。 |",
        "| C7.1/C7.2/C7.3 smoke log | `logs/c7_1_c7_2_c7_3_smoke.log` | 独立 smoke 管线验证，不进入正式统计。 |",
        "| C7.1/C7.2/C7.3 server log | `logs/c7_1_c7_2_c7_3_server.log` | 本次 robot-home prompt 扩展的 checkpoint server 日志。 |",
        "| C7.4 formal log | `logs/c7_4_formal.log` | C7.4 的 20 episodes stdout/stderr。 |",
        "| C7.4 resume check | `logs/c7_4_resume_check.log` | C7.4 断点续跑验收。 |",
        "| C7.4 smoke log | `logs/c7_4_smoke.log` | 独立 smoke 管线验证，不进入正式统计。 |",
        "| C7.4 server log | `logs/c7_4_server.log` | C7.4 扩展使用的 checkpoint server 日志。 |",
        "| C7.5/C7.6 formal log | `logs/c7_5_c7_6_formal.log` | 两条件各 20 episodes 的 stdout/stderr。 |",
        "| C7.5/C7.6 resume check | `logs/c7_5_c7_6_resume_check.log` | 两条件断点续跑验收。 |",
        "| C7.5/C7.6 smoke log | `logs/c7_5_c7_6_smoke.log` | 独立 smoke 管线验证，不进入正式统计。 |",
        "| C7.5/C7.6 server log | `logs/c7_5_c7_6_server.log` | 本次 robot-home prompt 扩展的 checkpoint server 日志。 |",
        "",
    ])
    (run_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    episodes, attempt_count = _episodes(run_dir / "episodes.jsonl")
    pair_ids = sorted({episode["pair_id"] for episode in episodes})
    summaries = [
        summarize_pair(episode for episode in episodes if episode["pair_id"] == pair_id)
        for pair_id in pair_ids
    ]
    output = _finite(
        {
            "run_id": run_dir.name,
            "effective_episode_count": len(episodes),
            "attempt_count": attempt_count,
            "pairs": summaries,
        }
    )
    (run_dir / "summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(run_dir, summaries)
    _write_report(run_dir, episodes, summaries, attempt_count)
    print(run_dir / "REPORT.md")


if __name__ == "__main__":
    main()
