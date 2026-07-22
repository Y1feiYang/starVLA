from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any, Iterable


RESULT_FIELDS = {
    "run_id",
    "pair_id",
    "condition",
    "init_state_id",
    "seed",
    "task_a_success",
    "task_b_success",
    "composite_success",
    "task_a_finish_step",
    "task_b_finish_step",
    "total_steps",
    "failure_stage",
    "order_violation",
    "task_a_true_at_end",
    "instruction_history",
    "video_agentview",
    "video_wrist",
    "error",
}


def validate_episode_result(result: dict[str, Any]) -> None:
    missing = RESULT_FIELDS - result.keys()
    if missing:
        raise ValueError(f"Episode result is missing fields: {sorted(missing)}")
    if result["condition"] not in {
        "single_a",
        "single_b",
        "composite_full",
        "oracle_switch",
        "single_b_from_a_state",
        "a_reprompt_from_a_state",
        "b_after_a_explicit",
        "b_after_a_generic_done",
        "b_after_a_object_cue",
        "b_after_a_explicit_robot_home",
        "b_after_last_task_robot_home",
        "b_after_object_cue_robot_home",
        "object_cue_only_robot_home",
        "cream_cheese_bowl_cue_robot_home",
        "wine_bottle_rack_cue_robot_home",
        "wine_bottle_rack_negation_then_stove_robot_home",
        "single_b_from_a_robot_home",
    }:
        raise ValueError(f"Unknown condition: {result['condition']}")
    if not isinstance(result["instruction_history"], list):
        raise TypeError("instruction_history must be a list")


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return math.nan, math.nan
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _mcnemar_exact_p(explicit_only: int, single_b_only: int) -> float:
    discordant = explicit_only + single_b_only
    if discordant == 0:
        return 1.0
    tail = min(explicit_only, single_b_only)
    return min(
        1.0,
        2.0
        * sum(math.comb(discordant, value) for value in range(tail + 1))
        / (2**discordant),
    )


def _condition_success(episode: dict[str, Any]) -> bool:
    condition = episode["condition"]
    if condition in {"single_a", "a_reprompt_from_a_state"}:
        return bool(episode["task_a_success"])
    if condition == "single_b":
        return bool(episode["task_b_success"])
    return bool(episode["composite_success"])


def _rate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    successes = sum(_condition_success(episode) for episode in episodes)
    total = len(episodes)
    low, high = wilson_interval(successes, total)
    values = {
        "successes": successes,
        "episodes": total,
        "rate": successes / total if total else math.nan,
        "wilson95_low": low,
        "wilson95_high": high,
        "mean_total_steps": (
            sum(episode["total_steps"] for episode in episodes) / total if total else math.nan
        ),
        "a_failures": sum(episode["failure_stage"] == "A" for episode in episodes),
        "b_failures": sum(episode["failure_stage"] == "B" for episode in episodes),
        "order_violations": sum(bool(episode["order_violation"]) for episode in episodes),
        "errors": sum(episode["error"] is not None for episode in episodes),
    }
    if any("task_a_true_fraction" in episode for episode in episodes):
        fractions = [
            float(episode["task_a_true_fraction"])
            for episode in episodes
            if episode.get("task_a_true_fraction") is not None
        ]
        path_lengths = [
            float(episode["eef_path_length"])
            for episode in episodes
            if episode.get("eef_path_length") is not None
        ]
        max_displacements = [
            float(episode["eef_max_displacement"])
            for episode in episodes
            if episode.get("eef_max_displacement") is not None
        ]
        first_false_steps = [
            int(episode["task_a_first_false_step"])
            for episode in episodes
            if episode.get("task_a_first_false_step") is not None
        ]
        a_end_successes = sum(bool(episode["task_a_true_at_end"]) for episode in episodes)
        raw_b_successes = sum(bool(episode["task_b_success"]) for episode in episodes)
        a_end_low, a_end_high = wilson_interval(a_end_successes, total)
        raw_b_low, raw_b_high = wilson_interval(raw_b_successes, total)
        values.update(
            mean_task_a_true_fraction=sum(fractions) / len(fractions),
            task_a_true_at_end_successes=a_end_successes,
            task_a_true_at_end_rate=a_end_successes / total,
            task_a_true_at_end_wilson95_low=a_end_low,
            task_a_true_at_end_wilson95_high=a_end_high,
            raw_task_b_successes=raw_b_successes,
            raw_task_b_success_rate=raw_b_successes / total,
            raw_task_b_wilson95_low=raw_b_low,
            raw_task_b_wilson95_high=raw_b_high,
            mean_eef_path_length=sum(path_lengths) / len(path_lengths),
            mean_eef_max_displacement=sum(max_displacements) / len(max_displacements),
            mean_task_a_first_false_step=(
                sum(first_false_steps) / len(first_false_steps)
                if first_false_steps
                else math.nan
            ),
        )
    return values


def summarize_pair(episodes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pair_id = None
    for episode in episodes:
        validate_episode_result(episode)
        pair_id = pair_id or episode["pair_id"]
        if episode["pair_id"] != pair_id:
            raise ValueError("summarize_pair received multiple pair_id values")
        grouped[episode["condition"]].append(episode)
    condition_summary = {condition: _rate(values) for condition, values in grouped.items()}

    def rate(condition: str) -> float:
        return condition_summary.get(condition, {}).get("rate", math.nan)

    def condition_value(condition: str, key: str) -> float:
        return condition_summary.get(condition, {}).get(key, math.nan)

    full = grouped.get("composite_full", [])
    a_successes = [episode for episode in full if episode["task_a_success"]]
    s_b_given_a = (
        sum(bool(episode["task_b_success"]) for episode in a_successes) / len(a_successes)
        if a_successes
        else math.nan
    )
    b_given_a_successes = sum(bool(episode["task_b_success"]) for episode in a_successes)
    b_given_a_low, b_given_a_high = wilson_interval(b_given_a_successes, len(a_successes))
    s_a = rate("single_a")
    s_b = rate("single_b")
    s_full = rate("composite_full")
    s_oracle = rate("oracle_switch")
    s_single_b_from_a = rate("single_b_from_a_state")
    s_a_reprompt = rate("a_reprompt_from_a_state")
    s_explicit = rate("b_after_a_explicit")
    s_generic_done = rate("b_after_a_generic_done")
    s_object_cue = rate("b_after_a_object_cue")
    s_explicit_home = rate("b_after_a_explicit_robot_home")
    s_last_task_home = rate("b_after_last_task_robot_home")
    s_object_cue_home = rate("b_after_object_cue_robot_home")
    s_object_only_home = rate("object_cue_only_robot_home")
    s_cream_cheese_home = rate("cream_cheese_bowl_cue_robot_home")
    s_wine_cue_home = rate("wine_bottle_rack_cue_robot_home")
    s_wine_negation_home = rate("wine_bottle_rack_negation_then_stove_robot_home")
    s_single_b_home = rate("single_b_from_a_robot_home")
    single_b_from_a = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("single_b_from_a_state", [])
    }
    explicit_home = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("b_after_a_explicit_robot_home", [])
    }
    single_b_home = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("single_b_from_a_robot_home", [])
    }

    def paired_against_single_b(condition: str) -> tuple[int, int, int, float]:
        variant = {
            (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
            for episode in grouped.get(condition, [])
        }
        keys = variant.keys() & single_b_home.keys()
        variant_only = sum(variant[key] and not single_b_home[key] for key in keys)
        single_b_only = sum(single_b_home[key] and not variant[key] for key in keys)
        return (
            len(keys),
            variant_only,
            single_b_only,
            _mcnemar_exact_p(variant_only, single_b_only) if keys else math.nan,
        )

    last_task_vs_single = paired_against_single_b("b_after_last_task_robot_home")
    object_cue_vs_single = paired_against_single_b("b_after_object_cue_robot_home")
    object_only_vs_single = paired_against_single_b("object_cue_only_robot_home")
    cream_cheese_vs_single = paired_against_single_b("cream_cheese_bowl_cue_robot_home")
    wine_cue_vs_single = paired_against_single_b("wine_bottle_rack_cue_robot_home")
    wine_negation_vs_single = paired_against_single_b(
        "wine_bottle_rack_negation_then_stove_robot_home"
    )
    object_cue_c1 = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("b_after_a_object_cue", [])
    }
    object_cue_home = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("b_after_object_cue_robot_home", [])
    }
    object_only_home = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("object_cue_only_robot_home", [])
    }
    cream_cheese_home = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("cream_cheese_bowl_cue_robot_home", [])
    }
    wine_cue_home = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("wine_bottle_rack_cue_robot_home", [])
    }
    wine_negation_home = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("wine_bottle_rack_negation_then_stove_robot_home", [])
    }

    def paired_counts(
        left: dict[tuple[int, int], bool], right: dict[tuple[int, int], bool]
    ) -> tuple[int, int, int, float]:
        keys = left.keys() & right.keys()
        left_only = sum(left[key] and not right[key] for key in keys)
        right_only = sum(right[key] and not left[key] for key in keys)
        return (
            len(keys),
            left_only,
            right_only,
            _mcnemar_exact_p(left_only, right_only) if keys else math.nan,
        )

    object_cue_robot_effect = paired_counts(object_cue_c1, object_cue_home)
    object_cue_action_effect = paired_counts(object_only_home, object_cue_home)
    cream_cheese_vs_bowl_plate = paired_counts(object_only_home, cream_cheese_home)
    wine_negation_vs_cue = paired_counts(wine_cue_home, wine_negation_home)
    paired_keys = explicit_home.keys() & single_b_home.keys()
    explicit_only = sum(explicit_home[key] and not single_b_home[key] for key in paired_keys)
    single_b_only = sum(single_b_home[key] and not explicit_home[key] for key in paired_keys)
    home_effect_keys = single_b_from_a.keys() & single_b_home.keys()
    from_a_only = sum(
        single_b_from_a[key] and not single_b_home[key] for key in home_effect_keys
    )
    robot_home_only = sum(
        single_b_home[key] and not single_b_from_a[key] for key in home_effect_keys
    )
    generic_done = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("b_after_a_generic_done", [])
    }
    object_cue = {
        (episode["init_state_id"], episode["seed"]): bool(episode["composite_success"])
        for episode in grouped.get("b_after_a_object_cue", [])
    }
    c6_prompt_paired_keys = generic_done.keys() & object_cue.keys()
    generic_done_only = sum(
        generic_done[key] and not object_cue[key] for key in c6_prompt_paired_keys
    )
    object_cue_only = sum(
        object_cue[key] and not generic_done[key] for key in c6_prompt_paired_keys
    )
    expected = s_a * s_b
    return {
        "pair_id": pair_id,
        "conditions": condition_summary,
        "S_A": s_a,
        "S_B": s_b,
        "S_AB_full": s_full,
        "S_AB_oracle_switch": s_oracle,
        "S_AB_single_b_from_A": s_single_b_from_a,
        "S_B_single_b_from_A_raw": condition_value(
            "single_b_from_a_state", "raw_task_b_success_rate"
        ),
        "S_A_reprompt_preserved": s_a_reprompt,
        "S_A_reprompt_true_at_end": condition_value(
            "a_reprompt_from_a_state", "task_a_true_at_end_rate"
        ),
        "S_AB_explicit_after_A": s_explicit,
        "S_B_explicit_after_A_raw": condition_value(
            "b_after_a_explicit", "raw_task_b_success_rate"
        ),
        "S_AB_generic_done_after_A": s_generic_done,
        "S_B_generic_done_after_A_raw": condition_value(
            "b_after_a_generic_done", "raw_task_b_success_rate"
        ),
        "S_AB_object_cue_after_A": s_object_cue,
        "S_B_object_cue_after_A_raw": condition_value(
            "b_after_a_object_cue", "raw_task_b_success_rate"
        ),
        "S_AB_explicit_robot_home": s_explicit_home,
        "S_B_explicit_robot_home_raw": condition_value(
            "b_after_a_explicit_robot_home", "raw_task_b_success_rate"
        ),
        "S_AB_single_b_robot_home": s_single_b_home,
        "S_B_single_b_robot_home_raw": condition_value(
            "single_b_from_a_robot_home", "raw_task_b_success_rate"
        ),
        "S_AB_last_task_robot_home": s_last_task_home,
        "S_B_last_task_robot_home_raw": condition_value(
            "b_after_last_task_robot_home", "raw_task_b_success_rate"
        ),
        "S_AB_object_cue_robot_home": s_object_cue_home,
        "S_B_object_cue_robot_home_raw": condition_value(
            "b_after_object_cue_robot_home", "raw_task_b_success_rate"
        ),
        "S_AB_object_only_robot_home": s_object_only_home,
        "S_B_object_only_robot_home_raw": condition_value(
            "object_cue_only_robot_home", "raw_task_b_success_rate"
        ),
        "S_AB_cream_cheese_bowl_robot_home": s_cream_cheese_home,
        "S_B_cream_cheese_bowl_robot_home_raw": condition_value(
            "cream_cheese_bowl_cue_robot_home", "raw_task_b_success_rate"
        ),
        "S_AB_wine_bottle_rack_cue_robot_home": s_wine_cue_home,
        "S_B_wine_bottle_rack_cue_robot_home_raw": condition_value(
            "wine_bottle_rack_cue_robot_home", "raw_task_b_success_rate"
        ),
        "S_AB_wine_bottle_rack_negation_robot_home": s_wine_negation_home,
        "S_B_wine_bottle_rack_negation_robot_home_raw": condition_value(
            "wine_bottle_rack_negation_then_stove_robot_home", "raw_task_b_success_rate"
        ),
        "S_B_given_A": s_b_given_a,
        "S_B_given_A_successes": b_given_a_successes,
        "S_B_given_A_episodes": len(a_successes),
        "S_B_given_A_wilson95_low": b_given_a_low,
        "S_B_given_A_wilson95_high": b_given_a_high,
        "Expected_AB": expected,
        "CompositionGap": expected - s_full,
        "InstructionStageGap": s_oracle - s_full,
        "ExplicitCompletionPromptGap": s_explicit - s_full,
        "OracleVsExplicitStateGap": s_oracle - s_explicit,
        "GenericDoneVsC6Gap": s_generic_done - s_explicit,
        "ObjectCueVsC6Gap": s_object_cue - s_explicit,
        "GenericDoneVsObjectCueGap": s_generic_done - s_object_cue,
        "C6PromptPairedEpisodes": len(c6_prompt_paired_keys),
        "C6PromptGenericDoneOnlySuccesses": generic_done_only,
        "C6PromptObjectCueOnlySuccesses": object_cue_only,
        "C6PromptMcNemarExactP": (
            _mcnemar_exact_p(generic_done_only, object_cue_only)
            if c6_prompt_paired_keys
            else math.nan
        ),
        "RobotHomeEffectExplicitGap": s_explicit_home - s_explicit,
        "RobotHomeEffectSingleBGap": s_single_b_home - s_single_b_from_a,
        "RobotHomeEffectSingleBRawBGap": condition_value(
            "single_b_from_a_robot_home", "raw_task_b_success_rate"
        )
        - condition_value("single_b_from_a_state", "raw_task_b_success_rate"),
        "RobotHomeEffectSingleBPairedEpisodes": len(home_effect_keys),
        "RobotHomeEffectSingleBFromAOnlySuccesses": from_a_only,
        "RobotHomeEffectSingleBRobotHomeOnlySuccesses": robot_home_only,
        "RobotHomeEffectSingleBMcNemarExactP": (
            _mcnemar_exact_p(from_a_only, robot_home_only)
            if home_effect_keys
            else math.nan
        ),
        "RobotHomePromptGap": s_explicit_home - s_single_b_home,
        "RobotHomePromptRawBGap": condition_value(
            "b_after_a_explicit_robot_home", "raw_task_b_success_rate"
        )
        - condition_value("single_b_from_a_robot_home", "raw_task_b_success_rate"),
        "RobotHomePromptPairedEpisodes": len(paired_keys),
        "RobotHomePromptExplicitOnlySuccesses": explicit_only,
        "RobotHomePromptSingleBOnlySuccesses": single_b_only,
        "RobotHomePromptMcNemarExactP": (
            _mcnemar_exact_p(explicit_only, single_b_only) if paired_keys else math.nan
        ),
        "LastTaskVsSingleBGap": s_last_task_home - s_single_b_home,
        "LastTaskVsSingleBPairedEpisodes": last_task_vs_single[0],
        "LastTaskOnlySuccesses": last_task_vs_single[1],
        "LastTaskSingleBOnlySuccesses": last_task_vs_single[2],
        "LastTaskVsSingleBMcNemarExactP": last_task_vs_single[3],
        "ObjectCueHomeVsSingleBGap": s_object_cue_home - s_single_b_home,
        "ObjectCueHomeVsSingleBPairedEpisodes": object_cue_vs_single[0],
        "ObjectCueHomeOnlySuccesses": object_cue_vs_single[1],
        "ObjectCueHomeSingleBOnlySuccesses": object_cue_vs_single[2],
        "ObjectCueHomeVsSingleBMcNemarExactP": object_cue_vs_single[3],
        "ObjectOnlyHomeVsSingleBGap": s_object_only_home - s_single_b_home,
        "ObjectOnlyHomeVsSingleBPairedEpisodes": object_only_vs_single[0],
        "ObjectOnlyHomeOnlySuccesses": object_only_vs_single[1],
        "ObjectOnlyHomeSingleBOnlySuccesses": object_only_vs_single[2],
        "ObjectOnlyHomeVsSingleBMcNemarExactP": object_only_vs_single[3],
        "RobotHomeEffectObjectCueGap": s_object_cue_home - s_object_cue,
        "RobotHomeEffectObjectCuePairedEpisodes": object_cue_robot_effect[0],
        "RobotHomeEffectObjectCueC1OnlySuccesses": object_cue_robot_effect[1],
        "RobotHomeEffectObjectCueHomeOnlySuccesses": object_cue_robot_effect[2],
        "RobotHomeEffectObjectCueMcNemarExactP": object_cue_robot_effect[3],
        "ObjectCueActionGap": s_object_cue_home - s_object_only_home,
        "ObjectCueActionPairedEpisodes": object_cue_action_effect[0],
        "ObjectCueOnlySuccesses": object_cue_action_effect[1],
        "ObjectCueWithActionOnlySuccesses": object_cue_action_effect[2],
        "ObjectCueActionMcNemarExactP": object_cue_action_effect[3],
        "CreamCheeseCueVsSingleBGap": s_cream_cheese_home - s_single_b_home,
        "CreamCheeseCueVsSingleBPairedEpisodes": cream_cheese_vs_single[0],
        "CreamCheeseCueOnlySuccesses": cream_cheese_vs_single[1],
        "CreamCheeseCueSingleBOnlySuccesses": cream_cheese_vs_single[2],
        "CreamCheeseCueVsSingleBMcNemarExactP": cream_cheese_vs_single[3],
        "CreamCheeseCueVsBowlPlateCueGap": s_cream_cheese_home - s_object_only_home,
        "CreamCheeseCueVsBowlPlateCuePairedEpisodes": cream_cheese_vs_bowl_plate[0],
        "BowlPlateCueOnlySuccesses": cream_cheese_vs_bowl_plate[1],
        "CreamCheeseComparedCueOnlySuccesses": cream_cheese_vs_bowl_plate[2],
        "CreamCheeseCueVsBowlPlateCueMcNemarExactP": cream_cheese_vs_bowl_plate[3],
        "WineCueVsSingleBGap": s_wine_cue_home - s_single_b_home,
        "WineCueVsSingleBPairedEpisodes": wine_cue_vs_single[0],
        "WineCueOnlySuccesses": wine_cue_vs_single[1],
        "WineCueSingleBOnlySuccesses": wine_cue_vs_single[2],
        "WineCueVsSingleBMcNemarExactP": wine_cue_vs_single[3],
        "WineNegationVsSingleBGap": s_wine_negation_home - s_single_b_home,
        "WineNegationVsSingleBPairedEpisodes": wine_negation_vs_single[0],
        "WineNegationOnlySuccesses": wine_negation_vs_single[1],
        "WineNegationSingleBOnlySuccesses": wine_negation_vs_single[2],
        "WineNegationVsSingleBMcNemarExactP": wine_negation_vs_single[3],
        "WineNegationVsCueGap": s_wine_negation_home - s_wine_cue_home,
        "WineNegationVsCuePairedEpisodes": wine_negation_vs_cue[0],
        "WineCueComparedOnlySuccesses": wine_negation_vs_cue[1],
        "WineNegationComparedOnlySuccesses": wine_negation_vs_cue[2],
        "WineNegationVsCueMcNemarExactP": wine_negation_vs_cue[3],
        "failure_stages": dict(
            Counter(episode["failure_stage"] for episode in full if episode["failure_stage"])
        ),
    }
