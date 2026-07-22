from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import traceback
from typing import Any

import numpy as np
import yaml

from .config import CONDITIONS, EvalConfig, PairConfig, PathConfig, condition_video_group, load_pairs
from .composite_env import CompositeEnv
from .metrics import validate_episode_result
from .policy_client_adapter import PolicyClientAdapter
from .predicates import evaluate_goal
from .stage_tracker import StageTracker
from .state_store import (
    configure_libero,
    prepare_initial_states,
    prepare_robot_home_states,
    robot_home_state_path,
)
from .video import DualViewRecorder


def _git_revision(path: Path) -> dict[str, str]:
    def run(*args: str) -> str:
        command = ["git", "-c", f"safe.directory={path}", "-C", str(path), *args]
        try:
            return subprocess.check_output(
                command, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "unknown"

    return {"branch": run("branch", "--show-current"), "commit": run("rev-parse", "HEAD")}


def _environment(paths: PathConfig) -> dict[str, Any]:
    packages = (
        "torch",
        "transformers",
        "flash-attn",
        "numpy",
        "gymnasium",
        "robosuite",
        "mujoco",
        "av",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "packages": versions,
        "starvla": _git_revision(paths.gr00t_root),
        # Retained for compatibility with the reference report generator.
        "gr00t": _git_revision(paths.gr00t_root),
        "libero": _git_revision(paths.libero_root),
        "model_root": str(paths.model_root),
    }


def _new_run_dir(paths: PathConfig, requested: str | None) -> tuple[str, Path]:
    if requested:
        run_dir = Path(requested).resolve()
        run_id = run_dir.name
    else:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = paths.output_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ("logs", "states", "videos"):
        (run_dir / name).mkdir(exist_ok=True)
    latest = paths.output_root / "latest"
    if latest.is_symlink() or latest.exists() and latest.is_file():
        latest.unlink()
    if not latest.exists():
        latest.symlink_to(run_dir, target_is_directory=True)
    return run_id, run_dir


def _existing_keys(path: Path) -> set[tuple[str, str, int, int]]:
    keys = set()
    if not path.is_file():
        return keys
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        episode = json.loads(line)
        if episode.get("error") is None:
            keys.add(
                (
                    episode["pair_id"],
                    episode["condition"],
                    int(episode["init_state_id"]),
                    int(episode["seed"]),
                )
            )
    return keys


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    validate_episode_result(value)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _append_plain_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _video_paths(
    run_dir: Path, pair: PairConfig, condition: str, init_state_id: int
) -> tuple[Path, Path]:
    prefix = f"{pair.pair_id}__{condition}__state{init_state_id:03d}"
    directory = run_dir / "videos" / condition_video_group(condition)
    return directory / f"{prefix}__pending__agent.mp4", directory / f"{prefix}__pending__wrist.mp4"


def _c1_final_state_path(run_dir: Path, pair: PairConfig, init_state_id: int) -> Path:
    return (
        run_dir
        / "states"
        / "c1_final"
        / f"{pair.pair_id}__state{init_state_id:03d}__c1_final.npy"
    )


def _eef_xyz(observation: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [observation["state.x"][0], observation["state.y"][0], observation["state.z"][0]],
        dtype=np.float64,
    )


def _finalize_video(path: Path, success: bool) -> Path:
    if not path.exists():
        return path
    destination = Path(str(path).replace("__pending__", f"__success{int(success)}__"))
    path.rename(destination)
    return destination


def _failure_stage(condition: str, task_a_success: bool, task_b_success: bool) -> str | None:
    if condition in {"single_a", "a_reprompt_from_a_state"}:
        return None if task_a_success else "A"
    if condition == "single_b":
        return None if task_b_success else "B"
    if not task_a_success:
        return "A"
    if not task_b_success:
        return "B"
    return None


def run_episode(
    *,
    run_id: str,
    run_dir: Path,
    pair: PairConfig,
    condition: str,
    init_state_id: int,
    init_state: np.ndarray,
    seed: int,
    bddl_file: Path,
    config: EvalConfig,
    policy: PolicyClientAdapter,
    save_video: bool,
    initial_state_source: Path,
) -> dict[str, Any]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    initial_instruction = {
        "single_a": pair.task_a_instruction,
        "single_b": pair.task_b_instruction,
        "composite_full": pair.composite_instruction,
        "oracle_switch": pair.task_a_instruction,
        "single_b_from_a_state": pair.task_b_instruction,
        "a_reprompt_from_a_state": pair.task_a_instruction,
        "b_after_a_explicit": pair.task_b_after_a_instruction,
        "b_after_a_generic_done": pair.task_b_after_generic_done_instruction,
        "b_after_a_object_cue": pair.task_b_after_object_cue_instruction,
        "b_after_a_explicit_robot_home": pair.task_b_after_a_instruction,
        "b_after_last_task_robot_home": pair.task_b_after_last_task_instruction,
        "b_after_object_cue_robot_home": pair.task_b_after_object_cue_instruction,
        "object_cue_only_robot_home": pair.task_b_object_cue_only_instruction,
        "cream_cheese_bowl_cue_robot_home": pair.task_b_cream_cheese_bowl_cue_instruction,
        "wine_bottle_rack_cue_robot_home": pair.task_b_wine_bottle_rack_cue_instruction,
        "wine_bottle_rack_negation_then_stove_robot_home": pair.task_b_wine_bottle_rack_negation_stove_instruction,
        "single_b_from_a_robot_home": pair.task_b_instruction,
    }[condition]
    if not isinstance(initial_instruction, str):
        raise ValueError(f"{condition} is not configured for pair {pair.pair_id}")
    env = CompositeEnv(bddl_file, initial_instruction)
    queue: deque[dict[str, np.ndarray]] = deque()
    tracker = StageTracker(config.hold_steps)
    instruction = initial_instruction
    instruction_history = [{"step": 0, "instruction": instruction, "reason": "episode_start"}]
    task_a_success = False
    task_b_success = False
    task_a_finish_step = None
    task_b_finish_step = None
    order_violation = False
    total_steps = 0
    single_hold = 0
    c1_final_hold = 0
    task_a_true_steps = 0
    task_a_first_false_step = None
    eef_path_length = 0.0
    eef_max_displacement = 0.0
    video_agent, video_wrist = _video_paths(run_dir, pair, condition, init_state_id)
    recorder = (
        DualViewRecorder(
            video_agent,
            video_wrist,
            fps=config.video_fps,
            stride=config.video_stride,
        )
        if save_video
        else None
    )

    try:
        policy.reset(seed)
        observation = env.reset_with_state(init_state, seed=seed)
        task_a_initially_true = evaluate_goal(env.raw_env, pair.task_a_goal)
        task_b_initially_true = evaluate_goal(env.raw_env, pair.task_b_goal)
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
            if not task_a_initially_true:
                raise ValueError(f"{condition} requires Task A true in the initial state")
            if task_b_initially_true:
                raise ValueError(f"{condition} requires Task B false in the initial state")
        initial_eef_xyz = _eef_xyz(observation)
        previous_eef_xyz = initial_eef_xyz
        if recorder:
            recorder.write(observation)
        max_steps = (
            config.single_task_horizon
            if condition
            in {
                "single_a",
                "single_b",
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
            }
            else 2 * config.single_task_horizon
        )

        while total_steps < max_steps:
            if not queue:
                queue, _ = policy.request(observation, instruction)
            observation, _, _, _, _ = env.step(queue.popleft())
            total_steps += 1
            current_eef_xyz = _eef_xyz(observation)
            eef_path_length += float(np.linalg.norm(current_eef_xyz - previous_eef_xyz))
            eef_max_displacement = max(
                eef_max_displacement,
                float(np.linalg.norm(current_eef_xyz - initial_eef_xyz)),
            )
            previous_eef_xyz = current_eef_xyz
            if recorder:
                recorder.write(observation)

            task_a_true = evaluate_goal(env.raw_env, pair.task_a_goal)
            task_b_true = evaluate_goal(env.raw_env, pair.task_b_goal)
            if task_a_true:
                task_a_true_steps += 1
            elif task_a_first_false_step is None:
                task_a_first_false_step = total_steps

            if condition == "single_a":
                single_hold = single_hold + 1 if task_a_true else 0
                c1_final_hold = c1_final_hold + 1 if task_a_true else 0
                if not task_a_success and single_hold >= config.hold_steps:
                    task_a_success = True
                    task_a_finish_step = total_steps
                if task_a_success and c1_final_hold >= config.c1_final_hold_steps:
                    state_path = _c1_final_state_path(run_dir, pair, init_state_id)
                    state_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(state_path, env.simulator_state())
                    break
                continue
            if condition == "single_b":
                single_hold = single_hold + 1 if task_b_true else 0
                if single_hold >= config.hold_steps:
                    task_b_success = True
                    task_b_finish_step = total_steps
                    break
                continue
            if condition == "a_reprompt_from_a_state":
                continue
            if condition in {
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
                task_a_success = True
                task_a_finish_step = 0
                single_hold = single_hold + 1 if task_b_true else 0
                if single_hold >= config.hold_steps:
                    task_b_success = True
                    task_b_finish_step = total_steps
                    break
                continue

            event = tracker.update(
                task_a_true=task_a_true,
                task_b_true=task_b_true,
                step=total_steps,
            )
            task_a_success = tracker.task_a_success
            task_b_success = tracker.task_b_success
            task_a_finish_step = tracker.task_a_finish_step
            task_b_finish_step = tracker.task_b_finish_step
            order_violation = tracker.order_violation

            if event.task_a_completed_now:
                if condition == "oracle_switch":
                    queue.clear()
                    instruction = pair.task_b_instruction
                    env.set_instruction(instruction)
                    instruction_history.append(
                        {"step": total_steps, "instruction": instruction, "reason": "oracle_a_success"}
                    )
            if tracker.composite_success:
                break

        task_a_true_at_end = evaluate_goal(env.raw_env, pair.task_a_goal)
        if condition == "a_reprompt_from_a_state":
            task_a_success = bool(task_a_initially_true and task_a_first_false_step is None)
            task_a_finish_step = 0 if task_a_success else None
            composite_success = False
        elif condition in {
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
            composite_success = bool(
                task_b_success
                and (task_a_true_at_end or not pair.require_task_a_true_at_end)
            )
        elif condition == "single_a":
            composite_success = False
        elif condition == "single_b":
            composite_success = False
        else:
            composite_success = bool(
                tracker.composite_success
                and (task_a_true_at_end or not pair.require_task_a_true_at_end)
            )
    finally:
        if recorder:
            recorder.close()
        env.close()

    success_for_filename = (
        task_a_success
        if condition in {"single_a", "a_reprompt_from_a_state"}
        else task_b_success
        if condition == "single_b"
        else composite_success
    )
    if save_video:
        video_agent = _finalize_video(video_agent, success_for_filename)
        video_wrist = _finalize_video(video_wrist, success_for_filename)
    failure_stage = _failure_stage(condition, task_a_success, task_b_success)
    if (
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
        and task_a_success
        and task_b_success
        and not composite_success
    ):
        # Both stages were reached in order, but the required A predicate was lost by the end.
        failure_stage = "A"
    result = {
        "run_id": run_id,
        "pair_id": pair.pair_id,
        "condition": condition,
        "init_state_id": init_state_id,
        "seed": seed,
        "task_a_success": bool(task_a_success),
        "task_b_success": bool(task_b_success),
        "composite_success": bool(composite_success),
        "task_a_finish_step": task_a_finish_step,
        "task_b_finish_step": task_b_finish_step,
        "total_steps": total_steps,
        "failure_stage": failure_stage,
        "order_violation": bool(order_violation),
        "task_a_true_at_end": bool(task_a_true_at_end),
        "instruction_history": instruction_history,
        "video_agentview": str(video_agent) if save_video else None,
        "video_wrist": str(video_wrist) if save_video else None,
        "initial_state_source": str(initial_state_source),
        "task_a_initially_true": bool(task_a_initially_true),
        "task_b_initially_true": bool(task_b_initially_true),
        "task_a_first_false_step": task_a_first_false_step,
        "task_a_true_fraction": task_a_true_steps / total_steps if total_steps else float(task_a_initially_true),
        "eef_path_length": eef_path_length,
        "eef_max_displacement": eef_max_displacement,
        "error": None,
    }
    validate_episode_result(result)
    return result


def _error_result(
    *, run_id: str, pair: PairConfig, condition: str, init_state_id: int, seed: int
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "pair_id": pair.pair_id,
        "condition": condition,
        "init_state_id": init_state_id,
        "seed": seed,
        "task_a_success": False,
        "task_b_success": False,
        "composite_success": False,
        "task_a_finish_step": None,
        "task_b_finish_step": None,
        "total_steps": 0,
        "failure_stage": "A" if condition != "single_b" else "B",
        "order_violation": False,
        "task_a_true_at_end": False,
        "instruction_history": [],
        "video_agentview": None,
        "video_wrist": None,
        "error": traceback.format_exc(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--eval-config", required=True)
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--server-host")
    parser.add_argument("--server-port", type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    paths = PathConfig.load(args.paths)
    paths.validate()
    config = EvalConfig.load(args.eval_config)
    _, pairs = load_pairs(args.pairs)
    pair = pairs[args.pair_id]
    if args.episodes <= 0 or args.episodes > config.initial_state_count:
        raise ValueError(f"episodes must be in [1, {config.initial_state_count}]")
    configure_libero(paths)
    bddl_file = paths.exp_root / "bddl/libero_goal_composite" / f"{pair.pair_id}.bddl"
    if not bddl_file.is_file():
        raise FileNotFoundError(f"Generate BDDL first: {bddl_file}")
    state_paths = prepare_initial_states(
        paths=paths,
        eval_config=config,
        pair=pair,
        bddl_file=bddl_file,
    )
    host = args.server_host or config.server_host
    port = args.server_port or config.server_port
    policy = PolicyClientAdapter(host, port, config.n_action_steps)
    if not policy.ping():
        raise ConnectionError(f"Policy server is not reachable at {host}:{port}")

    run_id, run_dir = _new_run_dir(paths, args.run_dir)
    c1_final_conditions = {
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
    }
    requested_c1_final = [
        index for index, condition in enumerate(args.conditions) if condition in c1_final_conditions
    ]
    single_a_precedes = (
        "single_a" in args.conditions
        and requested_c1_final
        and args.conditions.index("single_a") < min(requested_c1_final)
    )
    if requested_c1_final and not single_a_precedes:
        missing = [
            _c1_final_state_path(run_dir, pair, state_id)
            for state_id in range(args.episodes)
            if not _c1_final_state_path(run_dir, pair, state_id).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"C5-C8 and C6 prompt ablations require C1-final states; "
                f"missing {len(missing)} files, first: {missing[0]}"
            )
    existing_conditions: list[str] = []
    resolved_path = run_dir / "resolved_config.yaml"
    if resolved_path.is_file():
        previous = yaml.safe_load(resolved_path.read_text(encoding="utf-8")) or {}
        existing_conditions = [
            condition
            for condition in previous.get("conditions", [])
            if condition != "b_from_a_state"
        ]
    merged_conditions = list(dict.fromkeys([*existing_conditions, *args.conditions]))
    resolved = {
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "eval": asdict(config),
        "pair": asdict(pair),
        "conditions": merged_conditions,
        "episodes": args.episodes,
        "server_host": host,
        "server_port": port,
        "save_video": args.save_video,
    }
    resolved_path.write_text(
        yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "environment.json").write_text(
        json.dumps(_environment(paths), indent=2) + "\n", encoding="utf-8"
    )
    _append_plain_jsonl(
        run_dir / "logs" / "invocations.jsonl",
        {
            "timestamp": datetime.now().isoformat(),
            "run_id": run_id,
            "pair_id": pair.pair_id,
            "conditions": args.conditions,
            "episodes": args.episodes,
            "server_host": host,
            "server_port": port,
            "save_video": args.save_video,
        },
    )
    episode_path = run_dir / "episodes.jsonl"
    completed = _existing_keys(episode_path)

    robot_home_conditions = {
        "b_after_a_explicit_robot_home",
        "b_after_last_task_robot_home",
        "b_after_object_cue_robot_home",
        "object_cue_only_robot_home",
        "cream_cheese_bowl_cue_robot_home",
        "wine_bottle_rack_cue_robot_home",
        "wine_bottle_rack_negation_then_stove_robot_home",
        "single_b_from_a_robot_home",
    }
    robot_home_paths: list[Path] | None = None

    for condition in args.conditions:
        if condition in robot_home_conditions and robot_home_paths is None:
            robot_home_paths = prepare_robot_home_states(
                run_dir=run_dir,
                pair=pair,
                bddl_file=bddl_file,
                original_state_paths=state_paths[: args.episodes],
                c1_final_state_paths=[
                    _c1_final_state_path(run_dir, pair, state_id)
                    for state_id in range(args.episodes)
                ],
                seed=config.seed,
            )
        for init_state_id in range(args.episodes):
            seed = config.seed + init_state_id
            key = (pair.pair_id, condition, init_state_id, seed)
            if key in completed:
                print("SKIP", key, flush=True)
                continue
            try:
                result = run_episode(
                    run_id=run_id,
                    run_dir=run_dir,
                    pair=pair,
                    condition=condition,
                    init_state_id=init_state_id,
                    init_state=np.load(
                        robot_home_state_path(run_dir, pair, init_state_id)
                        if condition in robot_home_conditions
                        else _c1_final_state_path(run_dir, pair, init_state_id)
                        if condition in c1_final_conditions
                        else state_paths[init_state_id]
                    ),
                    seed=seed,
                    bddl_file=bddl_file,
                    config=config,
                    policy=policy,
                    save_video=args.save_video,
                    initial_state_source=(
                        robot_home_state_path(run_dir, pair, init_state_id)
                        if condition in robot_home_conditions
                        else _c1_final_state_path(run_dir, pair, init_state_id)
                        if condition in c1_final_conditions
                        else state_paths[init_state_id]
                    ),
                )
            except Exception:
                result = _error_result(
                    run_id=run_id,
                    pair=pair,
                    condition=condition,
                    init_state_id=init_state_id,
                    seed=seed,
                )
            _append_jsonl(episode_path, result)
            print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
