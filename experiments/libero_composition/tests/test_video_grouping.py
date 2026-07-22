import json
from pathlib import Path
from types import SimpleNamespace

from experiments.libero_composition.libero_composition import evaluator
from experiments.libero_composition.libero_composition.config import (
    CONDITIONS,
    CONDITION_VIDEO_GROUPS,
    condition_video_group,
)
from experiments.libero_composition.scripts.group_run_videos import group_run_videos


def test_every_condition_has_expected_main_number_group() -> None:
    assert set(CONDITION_VIDEO_GROUPS) == set(CONDITIONS)
    assert condition_video_group("single_b_from_a_state") == "C4"
    assert condition_video_group("b_after_a_generic_done") == "C6"
    assert condition_video_group("wine_bottle_rack_negation_then_stove_robot_home") == "C7"
    assert condition_video_group("single_b_from_a_robot_home") == "C8"


def test_evaluator_writes_new_videos_to_group_directory(tmp_path: Path) -> None:
    agent, wrist = evaluator._video_paths(
        tmp_path,
        SimpleNamespace(pair_id="p"),
        "b_after_a_generic_done",
        3,
    )
    assert agent.parent == wrist.parent == tmp_path / "videos" / "C6"
    assert "b_after_a_generic_done__state003" in agent.name


def test_group_run_videos_moves_files_and_is_idempotent(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    videos = run_dir / "videos"
    videos.mkdir(parents=True)
    rows = []
    for condition in ("b_after_a_explicit", "b_after_a_generic_done"):
        row = {"condition": condition}
        for field, view in (("video_agentview", "agent"), ("video_wrist", "wrist")):
            path = videos / f"{condition}__{view}.mp4"
            path.write_bytes(condition.encode())
            row[field] = str(path)
        rows.append(row)
    (run_dir / "episodes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    assert group_run_videos(run_dir) == {"C6": 4}
    updated = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines()]
    assert all(Path(row[field]).parent.name == "C6" for row in updated for field in ("video_agentview", "video_wrist"))
    assert (run_dir / "logs" / "episodes.pre_video_grouping.jsonl").is_file()
    assert group_run_videos(run_dir) == {"C6": 4}
