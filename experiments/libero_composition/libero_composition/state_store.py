from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

from .composite_env import CompositeEnv
from .config import EvalConfig, PairConfig, PathConfig
from .predicates import evaluate_goal


def configure_libero(paths: PathConfig) -> None:
    os.environ["LIBERO_CONFIG_PATH"] = str(paths.libero_config_path)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    libero_python_root = str(paths.libero_root)
    if libero_python_root not in sys.path:
        sys.path.insert(0, libero_python_root)


def _official_states(pair: PairConfig) -> tuple[np.ndarray, Path]:
    from libero.libero import benchmark
    from libero.libero.utils import get_libero_path

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task = suite.get_task(pair.task_a_id)
    path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    # These are trusted local files from the pinned shared LIBERO checkout. PyTorch 2.6+
    # otherwise defaults to weights_only=True, which rejects the legacy numpy pickle.
    states = torch.load(path, weights_only=False)
    return np.asarray(states), path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def robot_home_state_path(run_dir: Path, pair: PairConfig, init_state_id: int) -> Path:
    return (
        run_dir
        / "states"
        / "a_complete_robot_home"
        / f"{pair.pair_id}__state{init_state_id:03d}__a_complete_robot_home.npy"
    )


def prepare_robot_home_states(
    *,
    run_dir: Path,
    pair: PairConfig,
    bddl_file: Path,
    original_state_paths: list[Path],
    c1_final_state_paths: list[Path],
    seed: int,
) -> list[Path]:
    """Keep C1-final objects while restoring robot and gripper to the matched initial pose."""
    if len(original_state_paths) != len(c1_final_state_paths):
        raise ValueError("Robot-home sources must have the same number of states")
    output_paths = [
        robot_home_state_path(run_dir, pair, index)
        for index in range(len(original_state_paths))
    ]
    metadata_path = run_dir / "states" / "a_complete_robot_home" / "provenance.json"
    if metadata_path.is_file() and all(path.is_file() for path in output_paths):
        return output_paths

    missing = [path for path in c1_final_state_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Robot-home states require C1-final states; missing {len(missing)}, first: {missing[0]}"
        )

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    env = CompositeEnv(bddl_file, pair.task_b_instruction)
    records: list[dict[str, Any]] = []
    try:
        if not original_state_paths:
            raise ValueError("Robot-home state preparation requires at least one state")
        env.reset_with_state(np.load(original_state_paths[0]), seed=seed)
        robot = env.raw_env.robots[0]
        qpos_indexes = np.asarray(
            [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes],
            dtype=int,
        )
        qvel_indexes = np.asarray(
            [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes],
            dtype=int,
        )
        for index, (original_path, completed_path, output_path) in enumerate(
            zip(original_state_paths, c1_final_state_paths, output_paths, strict=True)
        ):
            episode_seed = seed + index
            env.reset_with_state(np.load(original_path), seed=episode_seed)
            initial_qpos = env.raw_env.sim.data.qpos[qpos_indexes].copy()
            initial_qvel = env.raw_env.sim.data.qvel[qvel_indexes].copy()

            env.reset_with_state(np.load(completed_path), seed=episode_seed)
            if not evaluate_goal(env.raw_env, pair.task_a_goal):
                raise ValueError(f"C1-final state {index} does not satisfy Task A")
            if evaluate_goal(env.raw_env, pair.task_b_goal):
                raise ValueError(f"C1-final state {index} already satisfies Task B")
            env.raw_env.sim.data.qpos[qpos_indexes] = initial_qpos
            env.raw_env.sim.data.qvel[qvel_indexes] = initial_qvel
            env.raw_env.sim.forward()
            np.save(output_path, env.simulator_state())

            env.reset_with_state(np.load(output_path), seed=episode_seed)
            task_a_true = evaluate_goal(env.raw_env, pair.task_a_goal)
            task_b_true = evaluate_goal(env.raw_env, pair.task_b_goal)
            qpos_error = float(
                np.max(np.abs(env.raw_env.sim.data.qpos[qpos_indexes] - initial_qpos))
            )
            qvel_error = float(
                np.max(np.abs(env.raw_env.sim.data.qvel[qvel_indexes] - initial_qvel))
            )
            if not task_a_true or task_b_true or qpos_error > 1e-12 or qvel_error > 1e-12:
                raise ValueError(
                    f"Invalid robot-home state {index}: A={task_a_true}, B={task_b_true}, "
                    f"qpos_error={qpos_error}, qvel_error={qvel_error}"
                )
            records.append(
                {
                    "init_state_id": index,
                    "seed": episode_seed,
                    "original_state": str(original_path),
                    "original_state_sha256": _sha256(original_path),
                    "c1_final_state": str(completed_path),
                    "c1_final_state_sha256": _sha256(completed_path),
                    "output_state": str(output_path),
                    "output_state_sha256": _sha256(output_path),
                    "task_a_initially_true": task_a_true,
                    "task_b_initially_true": task_b_true,
                    "robot_qpos_max_abs_error": qpos_error,
                    "robot_qvel_max_abs_error": qvel_error,
                }
            )
        metadata = {
            "pair_id": pair.pair_id,
            "method": "C1-final object state with matched original robot and gripper qpos/qvel",
            "robot_joint_names": list(robot.robot_joints),
            "gripper_joint_names": list(robot.gripper_joints),
            "robot_qpos_indexes": qpos_indexes.tolist(),
            "robot_qvel_indexes": qvel_indexes.tolist(),
            "count": len(records),
            "states": records,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()
    return output_paths


def prepare_initial_states(
    *,
    paths: PathConfig,
    eval_config: EvalConfig,
    pair: PairConfig,
    bddl_file: Path,
) -> list[Path]:
    configure_libero(paths)
    state_dir = paths.output_root / "init_states" / pair.pair_id
    metadata_path = state_dir / "metadata.json"
    expected = [state_dir / f"init_state_{index:03d}.npy" for index in range(eval_config.initial_state_count)]
    if metadata_path.is_file() and all(path.is_file() for path in expected):
        return expected

    states, source_path = _official_states(pair)
    if len(states) < eval_config.initial_state_count:
        raise ValueError(
            f"Only {len(states)} official states for {pair.pair_id}; "
            f"need {eval_config.initial_state_count}"
        )
    state_dir.mkdir(parents=True, exist_ok=True)
    env = CompositeEnv(bddl_file, pair.composite_instruction)
    records: list[dict[str, Any]] = []
    try:
        for index, output_path in enumerate(expected):
            state = np.asarray(states[index])
            env.reset_with_state(state, seed=eval_config.seed + index)
            task_a_initial = evaluate_goal(env.raw_env, pair.task_a_goal)
            task_b_initial = evaluate_goal(env.raw_env, pair.task_b_goal)
            if task_a_initial or task_b_initial:
                raise ValueError(
                    f"Initial state {index} already satisfies a goal: "
                    f"A={task_a_initial}, B={task_b_initial}"
                )
            np.save(output_path, state)
            records.append(
                {
                    "init_state_id": index,
                    "seed": eval_config.seed + index,
                    "shape": list(state.shape),
                    "task_a_initial": task_a_initial,
                    "task_b_initial": task_b_initial,
                }
            )
    finally:
        env.close()

    metadata = {
        "pair_id": pair.pair_id,
        "source_task_id": pair.task_a_id,
        "source_file": str(source_path),
        "source_sha256": _sha256(source_path),
        "count": len(records),
        "states": records,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return expected
