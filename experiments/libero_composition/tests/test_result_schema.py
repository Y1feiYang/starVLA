import math

import pytest

from experiments.libero_composition.libero_composition.metrics import (
    summarize_pair,
    validate_episode_result,
    wilson_interval,
)


def _result() -> dict:
    return {
        "run_id": "r",
        "pair_id": "p",
        "condition": "composite_full",
        "init_state_id": 0,
        "seed": 0,
        "task_a_success": True,
        "task_b_success": False,
        "composite_success": False,
        "task_a_finish_step": 1,
        "task_b_finish_step": None,
        "total_steps": 2,
        "failure_stage": "B",
        "order_violation": False,
        "task_a_true_at_end": True,
        "instruction_history": [],
        "video_agentview": "a.mp4",
        "video_wrist": "w.mp4",
        "error": None,
    }


def test_result_schema() -> None:
    validate_episode_result(_result())
    broken = _result()
    del broken["failure_stage"]
    with pytest.raises(ValueError):
        validate_episode_result(broken)


def test_wilson_interval() -> None:
    low, high = wilson_interval(20, 20)
    assert 0.83 < low < 0.84
    assert high == 1.0
    assert all(math.isnan(value) for value in wilson_interval(0, 0))


def test_composition_and_diagnostic_gaps() -> None:
    episodes = []
    outcomes = {
        "single_a": [(True, False), (True, False)],
        "single_b": [(False, True), (False, True)],
        "composite_full": [(True, False), (True, True)],
        "oracle_switch": [(True, True), (True, True)],
        "single_b_from_a_state": [(True, True), (True, False)],
        "a_reprompt_from_a_state": [(True, False), (False, False)],
        "b_after_a_explicit": [(True, True), (True, False)],
        "b_after_a_generic_done": [(True, True), (True, True)],
        "b_after_a_object_cue": [(True, True), (True, False)],
        "b_after_a_explicit_robot_home": [(True, True), (True, True)],
        "b_after_last_task_robot_home": [(True, True), (True, False)],
        "b_after_object_cue_robot_home": [(True, False), (True, False)],
        "object_cue_only_robot_home": [(True, False), (True, True)],
        "cream_cheese_bowl_cue_robot_home": [(True, False), (True, False)],
        "wine_bottle_rack_cue_robot_home": [(True, False), (True, True)],
        "wine_bottle_rack_negation_then_stove_robot_home": [(True, True), (True, True)],
        "single_b_from_a_robot_home": [(True, True), (True, False)],
    }
    for condition, values in outcomes.items():
        for state_id, (a_success, b_success) in enumerate(values):
            result = _result()
            result.update(
                condition=condition,
                init_state_id=state_id,
                seed=state_id,
                task_a_success=a_success,
                task_b_success=b_success,
                composite_success=(
                    condition
                    in {
                        "composite_full",
                        "oracle_switch",
                        "single_b_from_a_state",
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
                    }
                    and b_success
                ),
                failure_stage=None if (a_success or condition == "single_b") and b_success else "B",
            )
            if condition in {
                "a_reprompt_from_a_state",
                "single_b_from_a_state",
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
                result.update(
                    task_a_true_fraction=1.0 if a_success else 0.5,
                    eef_path_length=0.1,
                    eef_max_displacement=0.05,
                    task_a_true_at_end=a_success,
                )
            episodes.append(result)

    summary = summarize_pair(episodes)
    assert summary["Expected_AB"] == 1.0
    assert summary["S_AB_full"] == 0.5
    assert summary["CompositionGap"] == 0.5
    assert summary["InstructionStageGap"] == 0.5
    assert summary["S_AB_single_b_from_A"] == 0.5
    assert summary["S_B_single_b_from_A_raw"] == 0.5
    assert summary["S_A_reprompt_preserved"] == 0.5
    assert summary["S_A_reprompt_true_at_end"] == 0.5
    assert summary["S_AB_explicit_after_A"] == 0.5
    assert summary["S_B_explicit_after_A_raw"] == 0.5
    assert summary["S_AB_generic_done_after_A"] == 1.0
    assert summary["S_B_generic_done_after_A_raw"] == 1.0
    assert summary["S_AB_object_cue_after_A"] == 0.5
    assert summary["S_B_object_cue_after_A_raw"] == 0.5
    assert summary["GenericDoneVsC6Gap"] == 0.5
    assert summary["ObjectCueVsC6Gap"] == 0.0
    assert summary["GenericDoneVsObjectCueGap"] == 0.5
    assert summary["C6PromptPairedEpisodes"] == 2
    assert summary["C6PromptGenericDoneOnlySuccesses"] == 1
    assert summary["C6PromptObjectCueOnlySuccesses"] == 0
    assert summary["C6PromptMcNemarExactP"] == 1.0
    assert summary["ExplicitCompletionPromptGap"] == 0.0
    assert summary["OracleVsExplicitStateGap"] == 0.5
    assert summary["S_AB_explicit_robot_home"] == 1.0
    assert summary["S_B_explicit_robot_home_raw"] == 1.0
    assert summary["S_AB_single_b_robot_home"] == 0.5
    assert summary["S_B_single_b_robot_home_raw"] == 0.5
    assert summary["S_AB_last_task_robot_home"] == 0.5
    assert summary["S_B_last_task_robot_home_raw"] == 0.5
    assert summary["S_AB_object_cue_robot_home"] == 0.0
    assert summary["S_B_object_cue_robot_home_raw"] == 0.0
    assert summary["S_AB_object_only_robot_home"] == 0.5
    assert summary["S_B_object_only_robot_home_raw"] == 0.5
    assert summary["S_AB_cream_cheese_bowl_robot_home"] == 0.0
    assert summary["S_B_cream_cheese_bowl_robot_home_raw"] == 0.0
    assert summary["S_AB_wine_bottle_rack_cue_robot_home"] == 0.5
    assert summary["S_B_wine_bottle_rack_cue_robot_home_raw"] == 0.5
    assert summary["S_AB_wine_bottle_rack_negation_robot_home"] == 1.0
    assert summary["S_B_wine_bottle_rack_negation_robot_home_raw"] == 1.0
    assert summary["RobotHomeEffectExplicitGap"] == 0.5
    assert summary["RobotHomeEffectSingleBGap"] == 0.0
    assert summary["RobotHomeEffectSingleBRawBGap"] == 0.0
    assert summary["RobotHomeEffectSingleBPairedEpisodes"] == 2
    assert summary["RobotHomeEffectSingleBFromAOnlySuccesses"] == 0
    assert summary["RobotHomeEffectSingleBRobotHomeOnlySuccesses"] == 0
    assert summary["RobotHomeEffectSingleBMcNemarExactP"] == 1.0
    assert summary["RobotHomePromptGap"] == 0.5
    assert summary["RobotHomePromptRawBGap"] == 0.5
    assert summary["RobotHomePromptPairedEpisodes"] == 2
    assert summary["RobotHomePromptExplicitOnlySuccesses"] == 1
    assert summary["RobotHomePromptSingleBOnlySuccesses"] == 0
    assert summary["RobotHomePromptMcNemarExactP"] == 1.0
    assert summary["LastTaskVsSingleBGap"] == 0.0
    assert summary["LastTaskVsSingleBPairedEpisodes"] == 2
    assert summary["LastTaskOnlySuccesses"] == 0
    assert summary["LastTaskSingleBOnlySuccesses"] == 0
    assert summary["LastTaskVsSingleBMcNemarExactP"] == 1.0
    assert summary["ObjectCueHomeVsSingleBGap"] == -0.5
    assert summary["ObjectCueHomeOnlySuccesses"] == 0
    assert summary["ObjectCueHomeSingleBOnlySuccesses"] == 1
    assert summary["ObjectCueHomeVsSingleBMcNemarExactP"] == 1.0
    assert summary["ObjectOnlyHomeVsSingleBGap"] == 0.0
    assert summary["ObjectOnlyHomeOnlySuccesses"] == 1
    assert summary["ObjectOnlyHomeSingleBOnlySuccesses"] == 1
    assert summary["ObjectOnlyHomeVsSingleBMcNemarExactP"] == 1.0
    assert summary["RobotHomeEffectObjectCueGap"] == -0.5
    assert summary["RobotHomeEffectObjectCuePairedEpisodes"] == 2
    assert summary["RobotHomeEffectObjectCueC1OnlySuccesses"] == 1
    assert summary["RobotHomeEffectObjectCueHomeOnlySuccesses"] == 0
    assert summary["RobotHomeEffectObjectCueMcNemarExactP"] == 1.0
    assert summary["ObjectCueActionGap"] == -0.5
    assert summary["ObjectCueActionPairedEpisodes"] == 2
    assert summary["ObjectCueOnlySuccesses"] == 1
    assert summary["ObjectCueWithActionOnlySuccesses"] == 0
    assert summary["ObjectCueActionMcNemarExactP"] == 1.0
    assert summary["CreamCheeseCueVsSingleBGap"] == -0.5
    assert summary["CreamCheeseCueVsSingleBPairedEpisodes"] == 2
    assert summary["CreamCheeseCueOnlySuccesses"] == 0
    assert summary["CreamCheeseCueSingleBOnlySuccesses"] == 1
    assert summary["CreamCheeseCueVsSingleBMcNemarExactP"] == 1.0
    assert summary["CreamCheeseCueVsBowlPlateCueGap"] == -0.5
    assert summary["CreamCheeseCueVsBowlPlateCuePairedEpisodes"] == 2
    assert summary["BowlPlateCueOnlySuccesses"] == 1
    assert summary["CreamCheeseComparedCueOnlySuccesses"] == 0
    assert summary["CreamCheeseCueVsBowlPlateCueMcNemarExactP"] == 1.0
    assert summary["WineCueVsSingleBGap"] == 0.0
    assert summary["WineCueVsSingleBPairedEpisodes"] == 2
    assert summary["WineCueOnlySuccesses"] == 1
    assert summary["WineCueSingleBOnlySuccesses"] == 1
    assert summary["WineCueVsSingleBMcNemarExactP"] == 1.0
    assert summary["WineNegationVsSingleBGap"] == 0.5
    assert summary["WineNegationVsSingleBPairedEpisodes"] == 2
    assert summary["WineNegationOnlySuccesses"] == 1
    assert summary["WineNegationSingleBOnlySuccesses"] == 0
    assert summary["WineNegationVsSingleBMcNemarExactP"] == 1.0
    assert summary["WineNegationVsCueGap"] == 0.5
    assert summary["WineNegationVsCuePairedEpisodes"] == 2
    assert summary["WineCueComparedOnlySuccesses"] == 0
    assert summary["WineNegationComparedOnlySuccesses"] == 1
    assert summary["WineNegationVsCueMcNemarExactP"] == 1.0
    assert summary["S_B_given_A"] == 0.5
