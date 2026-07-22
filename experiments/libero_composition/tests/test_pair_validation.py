from pathlib import Path

from experiments.libero_composition.libero_composition.config import EvalConfig, load_pairs


ROOT = Path(__file__).parents[1]


def test_mvp_pairs_are_valid_and_unique() -> None:
    suite, pairs = load_pairs(ROOT / "configs/pairs_goal.yaml")
    assert suite == "libero_goal"
    assert list(pairs) == [
        "goal_bowl_plate_then_stove",
        "goal_stove_then_bowl_on_stove",
        "goal_bowl_plate_then_cream_cheese",
    ]
    assert all(pair.task_a_id != 3 and pair.task_b_id != 3 for pair in pairs.values())
    assert (
        pairs["goal_bowl_plate_then_stove"].task_b_after_a_instruction
        == "The bowl is already on the plate. Now turn on the stove."
    )
    assert (
        pairs["goal_bowl_plate_then_stove"].task_b_after_last_task_instruction
        == "You have finish the last task. Now turn on the stove."
    )
    assert (
        pairs["goal_bowl_plate_then_stove"].task_b_object_cue_only_instruction
        == "bowl and plate. "
    )
    assert (
        pairs["goal_bowl_plate_then_stove"].task_b_cream_cheese_bowl_cue_instruction
        == "cream_cheese and bowl."
    )
    assert (
        pairs["goal_bowl_plate_then_stove"].task_b_wine_bottle_rack_cue_instruction
        == "wine bottle and rack."
    )
    assert (
        pairs[
            "goal_bowl_plate_then_stove"
        ].task_b_wine_bottle_rack_negation_stove_instruction
        == "you do not need put the wine bottle on the rack, you should turn on the stove now."
    )


def test_eval_budget_and_state_count() -> None:
    config = EvalConfig.load(ROOT / "configs/eval_default.yaml")
    assert config.single_task_horizon == 720
    assert config.initial_state_count >= 20
    assert config.n_action_steps == 8
    assert config.c1_final_hold_steps == 10
