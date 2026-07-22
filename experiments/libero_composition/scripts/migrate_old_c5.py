#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil


OLD_CONDITION = "b_from_a_state"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Archive the superseded C5 and expose its A-final states as C1-final states."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--expected-episodes", type=int, default=20)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    episode_path = run_dir / "episodes.jsonl"
    rows = [json.loads(line) for line in episode_path.read_text(encoding="utf-8").splitlines() if line]
    old_rows = [
        row
        for row in rows
        if row["pair_id"] == args.pair_id and row["condition"] == OLD_CONDITION
    ]
    archive = run_dir / "archive" / "old_c5_b_from_a_state"
    if not old_rows:
        if (archive / "episodes.jsonl").is_file():
            print(f"Already migrated: {archive}")
            return
        raise ValueError(f"No {OLD_CONDITION} episodes found in {episode_path}")
    if len(old_rows) != args.expected_episodes:
        raise ValueError(f"Expected {args.expected_episodes} old C5 episodes, found {len(old_rows)}")

    required_files: list[Path] = []
    for row in old_rows:
        state_id = int(row["init_state_id"])
        required_files.append(
            run_dir / "states" / f"{args.pair_id}__state{state_id:03d}__task_a_final.npy"
        )
        required_files.extend(Path(row[key]) for key in ("video_agentview", "video_wrist"))
    missing = [path for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Migration inputs are missing: {missing}")

    archive.mkdir(parents=True, exist_ok=False)
    archive_videos = archive / "videos"
    archive_states = archive / "states"
    c1_final_dir = run_dir / "states" / "c1_final"
    archive_videos.mkdir()
    archive_states.mkdir()
    c1_final_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "old_condition": OLD_CONDITION,
        "replacement_conditions": ["a_reprompt_from_a_state", "b_after_a_explicit"],
        "pair_id": args.pair_id,
        "episode_count": len(old_rows),
        "c1_final_provenance": (
            "The superseded C5 executed the same Task-A instruction, seed, initial simulator state, "
            "policy reset, and action queue as C1 until Task A first became successful. Its saved "
            "A-final states are therefore reused as equivalent C1-final states for this existing run."
        ),
        "moved_videos": [],
        "moved_states": [],
    }
    _write_jsonl(archive / "episodes.jsonl", old_rows)
    for name in ("REPORT.md", "summary.json", "summary.csv", "resolved_config.yaml"):
        source = run_dir / name
        if source.is_file():
            shutil.copy2(source, archive / f"before_migration__{name}")

    for row in old_rows:
        state_id = int(row["init_state_id"])
        source_state = run_dir / "states" / f"{args.pair_id}__state{state_id:03d}__task_a_final.npy"
        c1_state = c1_final_dir / f"{args.pair_id}__state{state_id:03d}__c1_final.npy"
        shutil.copy2(source_state, c1_state)
        destination_state = archive_states / source_state.name
        shutil.move(source_state, destination_state)
        manifest["moved_states"].append(
            {"from": str(source_state), "archive": str(destination_state), "c1_final": str(c1_state)}
        )
        for key in ("video_agentview", "video_wrist"):
            source_video = Path(row[key])
            destination_video = archive_videos / source_video.name
            shutil.move(source_video, destination_video)
            manifest["moved_videos"].append(
                {"field": key, "from": str(source_video), "archive": str(destination_video)}
            )

    active_rows = [row for row in rows if row not in old_rows]
    _write_jsonl(episode_path, active_rows)
    (c1_final_dir / "provenance.json").write_text(
        json.dumps(
            {
                "pair_id": args.pair_id,
                "count": len(old_rows),
                "source_archive": str(archive),
                "explanation": manifest["c1_final_provenance"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (archive / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Archived {len(old_rows)} old C5 episodes in {archive}")
    print(f"Active episode count: {len(active_rows)}")


if __name__ == "__main__":
    main()
