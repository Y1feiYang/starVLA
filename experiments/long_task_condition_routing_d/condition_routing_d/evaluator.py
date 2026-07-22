from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import traceback

import numpy as np
import yaml

from experiments.libero_composition.libero_composition.composite_env import CompositeEnv
from experiments.libero_composition.libero_composition.video import DualViewRecorder
from experiments.long_task_condition_routing_v1.long_task_condition_routing.evaluator import (
    TASK7_GOAL,
    TASK8_GOAL,
    _append_jsonl,
    _completed,
    _environment,
    _finalize_video,
    _goal,
    _new_run_dir,
    _video_paths,
    configure_runtime,
)

from .config import CONDITIONS, AblationCondition, EvalConfig, PathConfig
from .policy_client import PairedRoutingPolicyClient


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def run_episode(
    *,
    run_id: str,
    run_dir: Path,
    condition: AblationCondition,
    init_state_id: int,
    init_state: np.ndarray,
    init_state_source: Path,
    seed: int,
    paths: PathConfig,
    config: EvalConfig,
    policy: PairedRoutingPolicyClient,
    save_video: bool,
) -> dict:
    env = CompositeEnv(paths.bddl_file, condition.prompt)
    queue: deque[dict[str, np.ndarray]] = deque()
    request_metrics: list[dict] = []
    hold = 0
    success = False
    finish_step = None
    total_steps = 0
    agent_video, wrist_video = _video_paths(
        run_dir, condition.name, init_state_id
    )
    recorder = (
        DualViewRecorder(
            agent_video,
            wrist_video,
            fps=config.video_fps,
            stride=config.video_stride,
        )
        if save_video
        else None
    )
    request_path = run_dir / "requests.jsonl"
    goal = TASK8_GOAL if condition.task == "task8" else TASK7_GOAL

    try:
        policy.reset(seed)
        observation = env.reset_with_state(init_state, seed=seed)
        initial_task8 = _goal(env, TASK8_GOAL)
        initial_task7 = _goal(env, TASK7_GOAL)
        if initial_task8 or initial_task7:
            raise ValueError(
                f"Initial goals must be false, got task8={initial_task8}, "
                f"task7={initial_task7}"
            )
        if recorder:
            recorder.write(observation)

        while total_steps < config.single_task_horizon:
            if not queue:
                queue, metrics = policy.request(
                    observation,
                    condition.prompt,
                    condition.teacher_prompt,
                    condition.routing_mode,
                    condition.include_current_end_marker,
                )
                metrics = {
                    "run_id": run_id,
                    "condition": condition.name,
                    "variant": condition.variant,
                    "task": condition.task,
                    "init_state_id": init_state_id,
                    "episode_seed": seed,
                    "simulator_step": total_steps,
                    **metrics,
                }
                request_metrics.append(metrics)
                _append_jsonl(request_path, metrics)
            observation, _, _, _, _ = env.step(queue.popleft())
            total_steps += 1
            if recorder:
                recorder.write(observation)
            goal_true = _goal(env, goal)
            hold = hold + 1 if goal_true else 0
            if hold >= config.hold_steps:
                success = True
                finish_step = total_steps
                break
    finally:
        if recorder:
            recorder.close()
        env.close()

    if save_video:
        agent_video = _finalize_video(agent_video, success)
        wrist_video = _finalize_video(wrist_video, success)
    metric_names = (
        "action_chunk_mse",
        "action_chunk_cosine_similarity",
        "first_action_mean_absolute_difference",
        "sequence_length",
        "valid_tokens",
        "visible_tokens",
        "vision_tokens",
        "current_body_tokens",
        "current_end_tokens",
    )
    aggregates = {
        f"mean_{name}": _mean([float(item[name]) for item in request_metrics])
        for name in metric_names
    }
    return {
        "run_id": run_id,
        "condition": condition.name,
        "variant": condition.variant,
        "task": condition.task,
        "routing_mode": condition.routing_mode,
        "include_current_end_marker": condition.include_current_end_marker,
        "prompt": condition.prompt,
        "teacher_prompt": condition.teacher_prompt,
        "init_state_id": init_state_id,
        "seed": seed,
        "success": success,
        "finish_step": finish_step,
        "total_steps": total_steps,
        "failure_reason": None if success else f"{condition.task}_timeout",
        "request_count": len(request_metrics),
        "initial_first_action_mean_absolute_difference": (
            request_metrics[0]["first_action_mean_absolute_difference"]
            if request_metrics
            else None
        ),
        **aggregates,
        "initial_state_source": str(init_state_source),
        "video_agentview": str(agent_video) if save_video else None,
        "video_wrist": str(wrist_video) if save_video else None,
        "error": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", required=True)
    parser.add_argument("--eval-config", required=True)
    parser.add_argument(
        "--conditions", nargs="+", choices=tuple(CONDITIONS), required=True
    )
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--server-host")
    parser.add_argument("--server-port", type=int)
    parser.add_argument("--run-dir")
    parser.add_argument(
        "--save-video", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    paths = PathConfig.load(args.paths)
    paths.validate()
    config = EvalConfig.load(args.eval_config)
    if args.episodes <= 0 or args.episodes > config.initial_state_count:
        raise ValueError(
            f"episodes must be in [1,{config.initial_state_count}]"
        )
    configure_runtime(paths)
    state_paths = [
        paths.init_states_root / f"init_state_{index:03d}.npy"
        for index in range(args.episodes)
    ]
    missing = [path for path in state_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} validated states; first: {missing[0]}"
        )
    host = args.server_host or config.server_host
    port = args.server_port or config.server_port
    policy = PairedRoutingPolicyClient(host, port, config.n_action_steps)
    run_id, run_dir = _new_run_dir(paths, args.run_dir)
    resolved = {
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "eval": asdict(config),
        "conditions": [asdict(CONDITIONS[name]) for name in args.conditions],
        "episodes": args.episodes,
        "server_host": host,
        "server_port": port,
        "save_video": args.save_video,
        "teacher_protocol": "same observation and seed; short prompt; full routing",
    }
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "environment.json").write_text(
        json.dumps(_environment(paths), indent=2) + "\n", encoding="utf-8"
    )
    _append_jsonl(
        run_dir / "logs" / "invocations.jsonl",
        {
            "timestamp": datetime.now().isoformat(),
            "conditions": resolved["conditions"],
            "episodes": args.episodes,
            "server_host": host,
            "server_port": port,
            "save_video": args.save_video,
        },
    )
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
                    "variant": condition.variant,
                    "task": condition.task,
                    "routing_mode": condition.routing_mode,
                    "include_current_end_marker": condition.include_current_end_marker,
                    "init_state_id": state_id,
                    "seed": seed,
                    "error": traceback.format_exc(),
                }
            _append_jsonl(episode_path, result)
            print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
