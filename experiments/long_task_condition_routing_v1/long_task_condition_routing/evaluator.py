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
import sys
import traceback
from typing import Any

import numpy as np
import yaml

from experiments.libero_composition.libero_composition.composite_env import CompositeEnv
from experiments.libero_composition.libero_composition.video import DualViewRecorder

from .config import CONDITIONS, Condition, EvalConfig, PathConfig
from .policy_client import RoutingPolicyClient


TASK8_GOAL = [["on", "akita_black_bowl_1", "plate_1"]]
TASK7_GOAL = [["turnon", "flat_stove_1"]]


def _git_revision(path: Path) -> dict[str, str]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", "-c", f"safe.directory={path}", "-C", str(path), *args],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "unknown"

    return {"branch": run("branch", "--show-current"), "commit": run("rev-parse", "HEAD")}


def _environment(paths: PathConfig) -> dict[str, Any]:
    packages = ("torch", "transformers", "numpy", "robosuite", "mujoco", "av")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "packages": versions,
        "starvla": _git_revision(paths.starvla_root),
        "libero": _git_revision(paths.libero_root),
        "checkpoint": str(paths.checkpoint_path),
    }


def configure_runtime(paths: PathConfig) -> None:
    os.environ["LIBERO_CONFIG_PATH"] = str(paths.libero_config_path)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if str(paths.libero_root) not in sys.path:
        sys.path.insert(0, str(paths.libero_root))


def _new_run_dir(paths: PathConfig, requested: str | None) -> tuple[str, Path]:
    run_dir = Path(requested).resolve() if requested else paths.output_root / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    for child in ("logs", "videos"):
        (run_dir / child).mkdir(exist_ok=True)
    return run_dir.name, run_dir


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _completed(path: Path) -> set[tuple[str, int, int]]:
    if not path.is_file():
        return set()
    result = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if item.get("error") is None:
                result.add((item["condition"], int(item["init_state_id"]), int(item["seed"])))
    return result


def _video_paths(run_dir: Path, condition: str, state_id: int) -> tuple[Path, Path]:
    directory = run_dir / "videos" / condition
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"{condition}__state{state_id:03d}__pending"
    return directory / f"{prefix}__agent.mp4", directory / f"{prefix}__wrist.mp4"


def _finalize_video(path: Path, success: bool) -> Path:
    if not path.exists():
        return path
    destination = Path(str(path).replace("__pending", f"__success{int(success)}"))
    path.rename(destination)
    return destination


def _goal(env, goal: list[list[str]]) -> bool:
    # The validated predicate adapter accepts any item exposing as_libero_state;
    # direct raw lists use LIBERO's problem API here to keep this experiment small.
    return all(bool(env.raw_env.env._eval_predicate(item)) for item in goal)


def run_episode(
    *,
    run_id: str,
    run_dir: Path,
    condition: Condition,
    init_state_id: int,
    init_state: np.ndarray,
    init_state_source: Path,
    seed: int,
    paths: PathConfig,
    config: EvalConfig,
    policy: RoutingPolicyClient,
    save_video: bool,
) -> dict[str, Any]:
    phase = "task8" if condition.task == "composite" else condition.task
    instruction = condition.prompt(phase)
    env = CompositeEnv(paths.bddl_file, instruction)
    queue: deque[dict[str, np.ndarray]] = deque()
    task8_hold = 0
    task7_hold = 0
    task8_success = False
    task7_success = False
    task8_finish_step = None
    task7_finish_step = None
    switch_step = None
    early_task7 = False
    task8_true_at_end = False
    total_steps = 0
    history = [{"step": 0, "phase": phase, "instruction": instruction, "reason": "episode_start"}]
    agent_video, wrist_video = _video_paths(run_dir, condition.name, init_state_id)
    recorder = DualViewRecorder(agent_video, wrist_video, fps=config.video_fps, stride=config.video_stride) if save_video else None

    try:
        policy.reset(seed)
        observation = env.reset_with_state(init_state, seed=seed)
        task8_initial = _goal(env, TASK8_GOAL)
        task7_initial = _goal(env, TASK7_GOAL)
        if task8_initial or task7_initial:
            raise ValueError(f"Initial goals must be false, got task8={task8_initial}, task7={task7_initial}")
        if recorder:
            recorder.write(observation)
        horizon = config.composite_horizon if condition.task == "composite" else config.single_task_horizon

        while total_steps < horizon:
            if not queue:
                queue, _ = policy.request(observation, instruction, condition.routing_mode)
            observation, _, _, _, _ = env.step(queue.popleft())
            total_steps += 1
            if recorder:
                recorder.write(observation)
            task8_true = _goal(env, TASK8_GOAL)
            task7_true = _goal(env, TASK7_GOAL)

            if condition.task == "task8":
                task8_hold = task8_hold + 1 if task8_true else 0
                if task8_hold >= config.hold_steps:
                    task8_success = True
                    task8_finish_step = total_steps
                    break
                continue
            if condition.task == "task7":
                task7_hold = task7_hold + 1 if task7_true else 0
                if task7_hold >= config.hold_steps:
                    task7_success = True
                    task7_finish_step = total_steps
                    break
                continue

            if phase == "task8":
                if task7_true:
                    early_task7 = True
                task8_hold = task8_hold + 1 if task8_true else 0
                if task8_hold >= config.hold_steps:
                    task8_success = True
                    task8_finish_step = total_steps
                    switch_step = total_steps
                    phase = "task7"
                    instruction = condition.prompt(phase)
                    queue.clear()
                    env.set_instruction(instruction)
                    history.append(
                        {"step": total_steps, "phase": phase, "instruction": instruction, "reason": "oracle_task8_hold"}
                    )
                continue

            task7_hold = task7_hold + 1 if task7_true else 0
            if task7_hold >= config.hold_steps:
                task7_success = True
                task7_finish_step = total_steps
                break

        task8_true_at_end = _goal(env, TASK8_GOAL)
        composite_success = bool(task8_success and task7_success and task8_true_at_end)
    finally:
        if recorder:
            recorder.close()
        env.close()

    primary_success = task8_success if condition.task == "task8" else task7_success if condition.task == "task7" else composite_success
    if save_video:
        agent_video = _finalize_video(agent_video, primary_success)
        wrist_video = _finalize_video(wrist_video, primary_success)
    if primary_success:
        failure_reason = None
    elif condition.task == "task8":
        failure_reason = "task8_timeout"
    elif condition.task == "task7":
        failure_reason = "task7_timeout"
    elif not task8_success:
        failure_reason = "task8_not_completed"
    elif not task7_success:
        failure_reason = "task7_not_completed_after_switch"
    else:
        failure_reason = "task8_state_destroyed_during_task7"
    return {
        "run_id": run_id,
        "condition": condition.name,
        "group": condition.group,
        "task": condition.task,
        "prompt_format": condition.prompt_format,
        "routing_mode": condition.routing_mode,
        "init_state_id": init_state_id,
        "seed": seed,
        "task8_success": bool(task8_success),
        "task7_success": bool(task7_success),
        "prefix_success": bool(task8_success) if condition.task == "composite" else None,
        "composite_success": bool(composite_success) if condition.task == "composite" else None,
        "task8_finish_step": task8_finish_step,
        "switch_step": switch_step,
        "task7_finish_step": task7_finish_step,
        "task7_steps_after_switch": (task7_finish_step - switch_step) if task7_finish_step is not None and switch_step is not None else None,
        "total_steps": total_steps,
        "task8_true_at_end": bool(task8_true_at_end),
        "early_task7_predicate": bool(early_task7),
        "failure_reason": failure_reason,
        "wrong_object_operation": None,
        "requires_video_review": bool(not primary_success),
        "instruction_history": history,
        "initial_state_source": str(init_state_source),
        "video_agentview": str(agent_video) if save_video else None,
        "video_wrist": str(wrist_video) if save_video else None,
        "error": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", required=True)
    parser.add_argument("--eval-config", required=True)
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--server-host")
    parser.add_argument("--server-port", type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    paths = PathConfig.load(args.paths)
    paths.validate()
    config = EvalConfig.load(args.eval_config)
    if args.episodes <= 0 or args.episodes > config.initial_state_count:
        raise ValueError(f"episodes must be in [1,{config.initial_state_count}]")
    configure_runtime(paths)
    state_paths = [paths.init_states_root / f"init_state_{index:03d}.npy" for index in range(args.episodes)]
    missing = [path for path in state_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} validated states; first: {missing[0]}")
    host = args.server_host or config.server_host
    port = args.server_port or config.server_port
    policy = RoutingPolicyClient(host, port, config.n_action_steps)
    run_id, run_dir = _new_run_dir(paths, args.run_dir)
    resolved = {
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "eval": asdict(config),
        "conditions": [asdict(CONDITIONS[name]) for name in args.conditions],
        "episodes": args.episodes,
        "server_host": host,
        "server_port": port,
        "save_video": args.save_video,
    }
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    (run_dir / "environment.json").write_text(json.dumps(_environment(paths), indent=2) + "\n", encoding="utf-8")
    _append_jsonl(run_dir / "logs" / "invocations.jsonl", {"timestamp": datetime.now().isoformat(), **{key: resolved[key] for key in ("conditions", "episodes", "server_host", "server_port", "save_video")}})
    episode_path = run_dir / "episodes.jsonl"
    completed = _completed(episode_path)

    for condition_name in args.conditions:
        condition = CONDITIONS[condition_name]
        for state_id, state_path in enumerate(state_paths):
            seed = config.seed + state_id
            key = (condition_name, state_id, seed)
            if key in completed:
                print("SKIP", key, flush=True)
                continue
            try:
                result = run_episode(
                    run_id=run_id,
                    run_dir=run_dir,
                    condition=condition,
                    init_state_id=state_id,
                    init_state=np.load(state_path),
                    init_state_source=state_path,
                    seed=seed,
                    paths=paths,
                    config=config,
                    policy=policy,
                    save_video=args.save_video,
                )
            except Exception:
                result = {
                    "run_id": run_id,
                    "condition": condition_name,
                    "group": condition.group,
                    "task": condition.task,
                    "routing_mode": condition.routing_mode,
                    "init_state_id": state_id,
                    "seed": seed,
                    "error": traceback.format_exc(),
                }
            _append_jsonl(episode_path, result)
            print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
