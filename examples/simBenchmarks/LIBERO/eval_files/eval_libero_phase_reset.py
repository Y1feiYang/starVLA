import dataclasses
import json
import logging
import math
import os
import pathlib
import time
from collections import defaultdict

import imageio
import numpy as np
import tqdm
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from examples.simBenchmarks.LIBERO.eval_files.model2libero_interface import ModelClient

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

DEFAULT_FIRST_GOAL_INDEX = {
    3: 1,  # bowl in drawer -> evaluate drawer close
    4: 0,  # white mug on left plate -> evaluate yellow mug
    8: 1,  # moka_pot_2 on stove -> evaluate remaining moka_pot_1
}

DEFAULT_SUBTASK_INSTRUCTION = {
    0: "put the tomato sauce in the basket",
    1: "put the butter in the basket",
    3: "close the bottom drawer of the cabinet",
    4: "put the yellow and white mug on the right plate",
    7: "put the cream cheese box in the basket",
    8: "put the remaining moka pot on the stove",
    9: "close the microwave",
}

CONDITION_ALIASES = {
    "c1": "full_rollout",
    "full_rollout": "full_rollout",
    "full_task_rollout": "full_rollout",
    "c2": "oracle_long",
    "oracle_long": "oracle_long",
    "object_oracle_long": "object_oracle_long",
    "strict_oracle_long": "strict_oracle_long",
    "c3": "oracle_subtask",
    "oracle_subtask": "oracle_subtask",
    "object_oracle_subtask": "object_oracle_subtask",
    "strict_oracle_subtask": "strict_oracle_subtask",
    "collect_robot_state": "collect_first_goal_state",
    "collect_first_goal_state": "collect_first_goal_state",
}

ORACLE_CONDITIONS = {
    "oracle_long",
    "oracle_subtask",
    "object_oracle_long",
    "object_oracle_subtask",
    "strict_oracle_long",
    "strict_oracle_subtask",
}
SUBTASK_INSTRUCTION_CONDITIONS = {
    "oracle_subtask",
    "object_oracle_subtask",
    "strict_oracle_subtask",
}
STRICT_ROBOT_STATE_CONDITIONS = {"strict_oracle_long", "strict_oracle_subtask"}
OBJECT_ONLY_CONDITIONS = {"object_oracle_long", "object_oracle_subtask"}


def _normalize_condition_name(value: str) -> str:
    key = value.strip().lower().replace("-", "_")
    if key not in CONDITION_ALIASES:
        raise ValueError(
            f"Unknown condition: {value}. Supported names: "
            f"{', '.join(sorted(CONDITION_ALIASES))}"
        )
    return CONDITION_ALIASES[key]


def _binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = 1.0 - 2.0 * (v > 0.5)
    return np.asarray([bin_val], dtype=np.float32)


def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _format_goal_predicate(state) -> str:
    return "(" + " ".join(str(x) for x in state) + ")"


def _get_goal_predicate_results(env) -> list[dict]:
    libero_env = getattr(env, "env", env)
    goal_state = getattr(libero_env, "parsed_problem", {}).get("goal_state", [])
    results = []
    for goal_idx, state in enumerate(goal_state):
        results.append(
            {
                "goal_idx": goal_idx,
                "predicate": _format_goal_predicate(state),
                "success": bool(libero_env._eval_predicate(state)),
            }
        )
    return results


def _jsonl_append(path: pathlib.Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _format_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f}%"


def _write_phase_reset_summary_table(results_jsonl_path: pathlib.Path) -> pathlib.Path:
    records = []
    with results_jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    groups = defaultdict(list)
    for record in records:
        if record.get("condition") == "collect_first_goal_state":
            continue
        groups[(int(record["task_id"]), record["condition"])].append(record)

    condition_order = {
        "full_rollout": 0,
        "object_oracle_long": 1,
        "object_oracle_subtask": 2,
        "oracle_long": 3,
        "oracle_subtask": 4,
        "strict_oracle_long": 5,
        "strict_oracle_subtask": 6,
    }

    rows = []
    for (task_id, condition), items in sorted(
        groups.items(),
        key=lambda item: (item[0][0], condition_order.get(item[0][1], 99), item[0][1]),
    ):
        valid = [item for item in items if not item.get("oracle_failed", False)]
        oracle_failed = len(items) - len(valid)
        successes = sum(int(bool(item.get("episode_success", False))) for item in valid)
        subtask_sum = sum(float(item.get("subtask_success_rate", 0.0)) for item in valid)
        episode_sr = successes / len(valid) if valid else None
        subtask_sr = subtask_sum / len(valid) if valid else None
        rows.append(
            {
                "task_id": task_id,
                "condition": condition,
                "trials": len(items),
                "valid": len(valid),
                "oracle_failed": oracle_failed,
                "successes": successes,
                "episode_sr": episode_sr,
                "subtask_sr": subtask_sr,
            }
        )

    table_path = results_jsonl_path.parent / "phase_reset_summary_table.md"
    lines = [
        "# Phase-Reset Summary Table",
        "",
        f"Source: `{results_jsonl_path.name}`",
        "",
        "`Valid` excludes `oracle_failed` trials. Episode SR and Subtask SR are computed over valid trials only.",
        "",
        "| Task | Condition | Trials | Valid | Oracle Failed | Episode Success | Episode SR | Subtask SR |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['task_id']} | {row['condition']} | {row['trials']} | {row['valid']} | "
            f"{row['oracle_failed']} | {row['successes']}/{row['valid']} | "
            f"{_format_rate(row['episode_sr'])} | {_format_rate(row['subtask_sr'])} |"
        )
    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table_path


def _parse_int_list(value: str) -> list[int]:
    if not value.strip():
        return []
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _parse_str_list(value: str) -> list[str]:
    if not value.strip():
        return []
    return [_normalize_condition_name(x) for x in value.split(",") if x.strip()]


def _parse_task_int_map(value: str) -> dict[int, int]:
    result = {}
    if not value.strip():
        return result
    for item in value.split(","):
        if not item.strip():
            continue
        task_id, goal_idx = item.split(":")
        result[int(task_id.strip())] = int(goal_idx.strip())
    return result


def _parse_task_str_map(value: str) -> dict[int, str]:
    result = {}
    if not value.strip():
        return result
    for item in value.split("||"):
        if not item.strip():
            continue
        task_id, instruction = item.split(":", 1)
        result[int(task_id.strip())] = instruction.strip()
    return result


def _sync_env_after_state_change(env) -> None:
    env.env.sim.forward()
    env.check_success()
    env._post_process()
    env._update_observables(force=True)


def _settle_env(env, steps: int) -> None:
    for _ in range(steps):
        env.step(LIBERO_DUMMY_ACTION)
    _sync_env_after_state_change(env)


def _robot_indices(robot, attr: str) -> list[int]:
    return [int(x) for x in (getattr(robot, attr, []) or [])]


def _capture_robot_state(env) -> dict:
    robot = env.env.robots[0]
    arm_qpos_idx = _robot_indices(robot, "_ref_joint_pos_indexes")
    arm_qvel_idx = _robot_indices(robot, "_ref_joint_vel_indexes")
    gripper_qpos_idx = _robot_indices(robot, "_ref_gripper_joint_pos_indexes")
    gripper_qvel_idx = _robot_indices(robot, "_ref_gripper_joint_vel_indexes")
    arm_ctrl_idx = _robot_indices(robot, "_ref_joint_actuator_indexes")
    gripper_ctrl_idx = _robot_indices(robot, "_ref_joint_gripper_actuator_indexes")
    return {
        "arm_qpos_idx": arm_qpos_idx,
        "arm_qpos": env.env.sim.data.qpos[arm_qpos_idx].copy().tolist(),
        "arm_qvel_idx": arm_qvel_idx,
        "arm_qvel": env.env.sim.data.qvel[arm_qvel_idx].copy().tolist(),
        "gripper_qpos_idx": gripper_qpos_idx,
        "gripper_qpos": env.env.sim.data.qpos[gripper_qpos_idx].copy().tolist(),
        "gripper_qvel_idx": gripper_qvel_idx,
        "gripper_qvel": env.env.sim.data.qvel[gripper_qvel_idx].copy().tolist(),
        "arm_ctrl_idx": arm_ctrl_idx,
        "arm_ctrl": env.env.sim.data.ctrl[arm_ctrl_idx].copy().tolist(),
        "gripper_ctrl_idx": gripper_ctrl_idx,
        "gripper_ctrl": env.env.sim.data.ctrl[gripper_ctrl_idx].copy().tolist(),
    }


def _capture_obs_images(obs) -> dict[str, np.ndarray]:
    return {
        "agentview": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
        "wrist": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
    }


def _save_robot_state_images(
    *,
    image_dir: pathlib.Path,
    task_id: int,
    first_goal_idx: int,
    episode_idx: int,
    step: int,
    images: dict[str, np.ndarray],
) -> dict[str, str]:
    image_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"task{task_id}_goal{first_goal_idx}_episode{episode_idx}_step{step}"
    paths = {}
    for view_name, image in images.items():
        filename = f"{prefix}_{view_name}.png"
        imageio.imwrite(image_dir / filename, np.asarray(image))
        paths[view_name] = str(pathlib.Path(image_dir.name) / filename)
    return paths


def _apply_robot_state(env, robot_state: dict) -> None:
    for key, data_name in [
        ("arm_qpos", "qpos"),
        ("arm_qvel", "qvel"),
        ("gripper_qpos", "qpos"),
        ("gripper_qvel", "qvel"),
        ("arm_ctrl", "ctrl"),
        ("gripper_ctrl", "ctrl"),
    ]:
        idx = robot_state.get(f"{key}_idx", [])
        values = robot_state.get(key, [])
        if not idx:
            continue
        getattr(env.env.sim.data, data_name)[idx] = np.asarray(values)
    _sync_env_after_state_change(env)


def _load_robot_state_bank(path: pathlib.Path) -> dict[tuple[int, int], list[dict]]:
    bank = defaultdict(list)
    if not path.exists():
        return bank
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if not record.get("success", True):
                continue
            bank[(int(record["task_id"]), int(record["first_goal_idx"]))].append(record)
    return bank


def _select_robot_state_from_bank(
    bank: dict[tuple[int, int], list[dict]],
    task_id: int,
    first_goal_idx: int,
    episode_idx: int,
) -> dict | None:
    candidates = bank.get((task_id, first_goal_idx), [])
    if not candidates:
        return None
    return candidates[episode_idx % len(candidates)]


def _robot_state_info_for_json(robot_state_info: dict | None) -> dict | None:
    if robot_state_info is None:
        return None
    result = {k: v for k, v in robot_state_info.items() if k not in {"images", "robot_state"}}
    if "robot_state" in robot_state_info:
        result["robot_state"] = robot_state_info["robot_state"]
    if isinstance(robot_state_info.get("images"), dict):
        image_info = {}
        for key, value in robot_state_info["images"].items():
            if isinstance(value, np.ndarray):
                image_info[key] = f"array{tuple(value.shape)}"
            else:
                image_info[key] = value
        result["images"] = image_info
    return result


def _set_object_at_target(env, state, settle_steps: int) -> dict:
    libero_env = env.env
    object_name = state[1]
    target_name = state[2]
    object_state = libero_env.object_states_dict[object_name]
    target_state = libero_env.object_states_dict[target_name]
    obj = libero_env.get_object(object_name)
    if obj is None or not obj.joints:
        return {"applied": False, "settled": False, "offset": None}

    base_state = env.get_sim_state()
    target_pos = target_state.get_geom_state()["pos"].copy()
    object_quat = object_state.get_geom_state()["quat"].copy()
    joint = obj.joints[-1]
    offsets = [
        (0.0, 0.0, 0.02),
        (0.0, 0.0, 0.03),
        (0.0, 0.0, 0.04),
        (0.0, 0.0, 0.05),
        (0.0, 0.0, 0.06),
        (0.0, 0.0, 0.08),
        (0.0, 0.0, 0.10),
        (0.0, 0.0, 0.12),
        (0.01, 0.0, 0.04),
        (-0.01, 0.0, 0.04),
        (0.0, 0.01, 0.04),
        (0.0, -0.01, 0.04),
        (0.01, 0.01, 0.04),
        (-0.01, -0.01, 0.04),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.01),
    ]
    for offset in offsets:
        env.set_init_state(base_state)
        qpos = np.concatenate([target_pos + np.asarray(offset), object_quat])
        libero_env.sim.data.set_joint_qpos(joint, qpos)
        _sync_env_after_state_change(env)
        success_before_settle = bool(libero_env._eval_predicate(state))
        _settle_env(env, settle_steps)
        success_after_settle = bool(libero_env._eval_predicate(state))
        if success_after_settle:
            return {
                "applied": True,
                "settled": True,
                "offset": list(offset),
                "success_before_settle": success_before_settle,
            }
    env.set_init_state(base_state)
    return {"applied": False, "settled": False, "offset": None}


def _set_unary_predicate(env, state, settle_steps: int) -> dict:
    object_state = env.env.object_states_dict[state[1]]
    base_state = env.get_sim_state()
    # Values cover the close/open/turnon ranges used by LIBERO articulated objects.
    for qpos in [-0.001, 0.0, 0.001, 0.6, 1.0, 2.2, -1.5]:
        try:
            env.set_init_state(base_state)
            object_state.set_joint(qpos)
            _sync_env_after_state_change(env)
            success_before_settle = bool(env.env._eval_predicate(state))
            _settle_env(env, settle_steps)
            if env.env._eval_predicate(state):
                return {
                    "applied": True,
                    "settled": True,
                    "qpos": qpos,
                    "success_before_settle": success_before_settle,
                }
        except Exception:
            continue
    env.set_init_state(base_state)
    return {"applied": False, "settled": False, "qpos": None}


def _apply_oracle_goal_predicate(env, goal_idx: int, settle_steps: int) -> dict:
    goal_state = env.env.parsed_problem["goal_state"]
    state = goal_state[goal_idx]
    success_before = bool(env.env._eval_predicate(state))
    if len(state) == 2:
        apply_info = _set_unary_predicate(env, state, settle_steps)
    elif len(state) == 3 and state[0] in {"in", "on"}:
        apply_info = _set_object_at_target(env, state, settle_steps)
    else:
        apply_info = {"applied": False, "settled": False}
    success_after = bool(env.env._eval_predicate(state))
    return {
        "goal_idx": goal_idx,
        "predicate": _format_goal_predicate(state),
        "success_before": success_before,
        **apply_info,
        "success_after": success_after,
    }


def _predict_delta_action(client_model, obs, task_description: str, step: int) -> np.ndarray:
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            _quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    )
    observation = {
        "observation.primary": np.expand_dims(img, axis=0),
        "observation.wrist_image": np.expand_dims(wrist_img, axis=0),
        "observation.state": np.expand_dims(state, axis=0),
        "instruction": [str(task_description)],
    }
    example_dict = {
        "image": [observation["observation.primary"][0], observation["observation.wrist_image"][0]],
        "lang": observation["instruction"][0],
    }

    response = client_model.step(example=example_dict, step=step)
    raw_action = response["raw_action"]
    world_vector_delta = np.asarray(raw_action.get("world_vector"), dtype=np.float32).reshape(-1)
    rotation_delta = np.asarray(raw_action.get("rotation_delta"), dtype=np.float32).reshape(-1)
    open_gripper = np.asarray(raw_action.get("open_gripper"), dtype=np.float32).reshape(-1)
    gripper = _binarize_gripper_open(open_gripper)

    if not (world_vector_delta.size == 3 and rotation_delta.size == 3 and open_gripper.size == 1):
        raise ValueError(
            f"Invalid action sizes: world_vector={world_vector_delta.shape}, "
            f"rotation_delta={rotation_delta.shape}, gripper={gripper.shape}"
        )
    return np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0)


def _get_libero_env(task, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def _get_max_steps(task_suite_name: str) -> int:
    if task_suite_name == "libero_spatial":
        return 220
    if task_suite_name == "libero_object":
        return 280
    if task_suite_name == "libero_goal":
        return 300
    if task_suite_name == "libero_10":
        return 520
    if task_suite_name == "libero_90":
        return 400
    raise ValueError(f"Unknown task suite: {task_suite_name}")


def _rollout_episode(
    *,
    env,
    client_model,
    task_description: str,
    initial_obs,
    max_steps: int,
    num_steps_wait: int,
) -> tuple[bool, list[np.ndarray], list[np.ndarray]]:
    client_model.reset(task_description=task_description)
    obs = initial_obs
    t = 0
    step = 0
    replay_images = []
    full_actions = []
    done = False

    while t < max_steps + num_steps_wait:
        if t < num_steps_wait:
            obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
            t += 1
            continue

        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        replay_images.append(img)

        delta_action = _predict_delta_action(client_model, obs, task_description, step)
        full_actions.append(delta_action)

        obs, reward, done, info = env.step(delta_action.tolist())
        if done:
            break
        t += 1
        step += 1

    return bool(done), replay_images, full_actions


def _rollout_until_predicate(
    *,
    env,
    client_model,
    task_description: str,
    initial_obs,
    predicate_state,
    max_steps: int,
    num_steps_wait: int,
) -> dict:
    client_model.reset(task_description=task_description)
    obs = initial_obs
    t = 0
    step = 0

    while t < max_steps + num_steps_wait:
        if t < num_steps_wait:
            obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
            t += 1
            continue

        if env.env._eval_predicate(predicate_state):
            return {
                "success": True,
                "steps": step,
                "robot_state": _capture_robot_state(env),
                "images": _capture_obs_images(obs),
            }

        delta_action = _predict_delta_action(client_model, obs, task_description, step)
        obs, _, done, _ = env.step(delta_action.tolist())
        step += 1
        t += 1
        if env.env._eval_predicate(predicate_state):
            return {
                "success": True,
                "steps": step,
                "robot_state": _capture_robot_state(env),
                "images": _capture_obs_images(obs),
            }
        if done:
            break

    return {"success": False, "steps": step, "robot_state": None, "images": None}


def _make_robot_state_bank_record(
    *,
    args: "Args",
    task_id: int,
    episode_idx: int,
    first_goal_idx: int,
    predicate,
    original_instruction: str,
    rollout_info: dict,
    image_paths: dict[str, str] | None,
) -> dict:
    return {
        "task_suite": args.task_suite_name,
        "task_id": task_id,
        "episode_idx": episode_idx,
        "first_goal_idx": first_goal_idx,
        "predicate": _format_goal_predicate(predicate),
        "instruction": original_instruction,
        "source": "model_rollout",
        "success": bool(rollout_info["success"]),
        "steps": int(rollout_info["steps"]),
        "robot_state": rollout_info["robot_state"],
        "images": image_paths or {},
    }


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 10093
    pretrained_path: str = ""
    task_suite_name: str = "libero_10"
    task_ids: str = "4,8,3"
    conditions: str = "full_rollout,strict_oracle_long,strict_oracle_subtask"
    num_steps_wait: int = 10
    oracle_settle_steps: int = 20
    num_trials_per_condition: int = 5
    eval_root_dir: str = "results/Evals"
    eval_run_name: str = ""
    video_out_path: str = ""
    seed: int = 7
    unnorm_key: str | None = None
    first_goal_indices: str = ""
    subtask_instructions: str = ""
    use_first_goal_robot_state: bool = True
    robot_state_bank_path: str = ""


def _safe_path_segment(value: str) -> str:
    return value.replace("/", "__").replace(" ", "_").replace(".", "_")


def _checkpoint_eval_name(pretrained_path: str) -> tuple[str, str]:
    if not pretrained_path:
        return "unknown_run", "unknown_checkpoint"

    ckpt_path = pathlib.Path(pretrained_path)
    ckpt_name = ckpt_path.stem
    if ckpt_path.parent.name == "checkpoints":
        run_name = ckpt_path.parent.parent.name
        parent_group = ckpt_path.parent.parent.parent.name
        if parent_group and parent_group not in {"Checkpoints", "results", "."}:
            run_name = f"{parent_group}/{run_name}"
    else:
        run_name = ckpt_path.parent.name or "unknown_run"
    return _safe_path_segment(run_name), _safe_path_segment(ckpt_name)


def _default_video_out_path(
    pretrained_path: str,
    task_suite_name: str,
    eval_root_dir: str,
    eval_run_name: str,
) -> pathlib.Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_name, ckpt_name = _checkpoint_eval_name(pretrained_path)
    if eval_run_name:
        run_name = _safe_path_segment(eval_run_name)
    return pathlib.Path(eval_root_dir) / task_suite_name / run_name / ckpt_name / "phase_reset" / timestamp


def _default_robot_state_bank_path(output_dir: pathlib.Path) -> pathlib.Path:
    if output_dir.name:
        return output_dir.parent / "robot_state_bank.jsonl"
    return output_dir / "robot_state_bank.jsonl"


def eval_libero_phase_reset(args: Args) -> None:
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4, ensure_ascii=False)}")
    np.random.seed(args.seed)

    if args.task_suite_name != "libero_10":
        raise ValueError(
            "eval_libero_phase_reset.py currently supports only task_suite_name='libero_10'. "
            f"Got {args.task_suite_name!r}. If you intended E005, unset TASK_SUITE_NAME/libero_spatial "
            "from the shell or use PHASE_RESET_TASK_SUITE_NAME=libero_10."
        )

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    max_steps = _get_max_steps(args.task_suite_name)
    task_ids = _parse_int_list(args.task_ids)
    conditions = _parse_str_list(args.conditions)
    first_goal_indices = {**DEFAULT_FIRST_GOAL_INDEX, **_parse_task_int_map(args.first_goal_indices)}
    subtask_instructions = {**DEFAULT_SUBTASK_INSTRUCTION, **_parse_task_str_map(args.subtask_instructions)}

    output_dir = pathlib.Path(args.video_out_path) if args.video_out_path else _default_video_out_path(
        args.pretrained_path, args.task_suite_name, args.eval_root_dir, args.eval_run_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl_path = output_dir / "phase_reset_results.jsonl"
    results_jsonl_path.write_text("", encoding="utf-8")
    robot_state_bank_path = pathlib.Path(args.robot_state_bank_path) if args.robot_state_bank_path else _default_robot_state_bank_path(output_dir)
    robot_state_bank_path.parent.mkdir(parents=True, exist_ok=True)
    robot_state_image_dir = robot_state_bank_path.parent / "robot_state_bank_images"

    client_model = ModelClient(host=args.host, port=args.port, unnorm_key=args.unnorm_key)
    aggregate = defaultdict(lambda: {"episodes": 0, "successes": 0, "subtask_sum": 0.0})
    first_goal_robot_state_cache = {}
    robot_state_bank = _load_robot_state_bank(robot_state_bank_path)
    logging.info(f"Robot state bank path: {robot_state_bank_path}")
    if robot_state_bank:
        logging.info(f"Loaded robot state bank entries for keys: {sorted(robot_state_bank.keys())}")

    for task_id in tqdm.tqdm(task_ids, desc="tasks"):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, original_instruction = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
        goal_state = env.env.parsed_problem["goal_state"]
        first_goal_idx = first_goal_indices.get(task_id, 0)
        if first_goal_idx < 0 or first_goal_idx >= len(goal_state):
            raise ValueError(f"Invalid first_goal_idx={first_goal_idx} for task_id={task_id}, goals={goal_state}")
        has_subtask_instruction = task_id in subtask_instructions
        subtask_instruction = subtask_instructions.get(task_id, "")
        if any(condition in SUBTASK_INSTRUCTION_CONDITIONS for condition in conditions) and not has_subtask_instruction:
            raise ValueError(
                f"No subtask instruction for task_id={task_id}. "
                f"Provide --args.subtask-instructions '{task_id}:your instruction'."
            )

        for condition in conditions:
            for episode_idx in tqdm.tqdm(range(args.num_trials_per_condition), desc=f"task{task_id}-{condition}"):
                env.reset()
                obs = env.set_init_state(initial_states[episode_idx])
                oracle_info = None
                robot_state_info = None
                instruction = original_instruction

                if condition == "collect_first_goal_state":
                    rollout_info = _rollout_until_predicate(
                        env=env,
                        client_model=client_model,
                        task_description=original_instruction,
                        initial_obs=obs,
                        predicate_state=goal_state[first_goal_idx],
                        max_steps=max_steps,
                        num_steps_wait=args.num_steps_wait,
                    )
                    image_paths = None
                    if rollout_info["success"] and rollout_info["images"] is not None:
                        image_paths = _save_robot_state_images(
                            image_dir=robot_state_image_dir,
                            task_id=task_id,
                            first_goal_idx=first_goal_idx,
                            episode_idx=episode_idx,
                            step=rollout_info["steps"],
                            images=rollout_info["images"],
                        )
                    record = _make_robot_state_bank_record(
                        args=args,
                        task_id=task_id,
                        episode_idx=episode_idx,
                        first_goal_idx=first_goal_idx,
                        predicate=goal_state[first_goal_idx],
                        original_instruction=original_instruction,
                        rollout_info=rollout_info,
                        image_paths=image_paths,
                    )
                    _jsonl_append(robot_state_bank_path, record)
                    if record["success"]:
                        robot_state_bank[(task_id, first_goal_idx)].append(record)
                    result = {
                        **{k: v for k, v in record.items() if k != "robot_state"},
                        "condition": condition,
                        "legacy_condition": "collect_robot_state",
                        "robot_state_saved": bool(record["success"]),
                        "robot_state_bank_path": str(robot_state_bank_path),
                    }
                    _jsonl_append(results_jsonl_path, result)
                    logging.info(
                        f"task={task_id} condition={condition} episode={episode_idx} "
                        f"success={record['success']} steps={record['steps']} "
                        f"bank={robot_state_bank_path}"
                    )
                    continue

                if condition in ORACLE_CONDITIONS:
                    if condition in STRICT_ROBOT_STATE_CONDITIONS:
                        use_robot_state = True
                    elif condition in OBJECT_ONLY_CONDITIONS:
                        use_robot_state = False
                    else:
                        use_robot_state = bool(args.use_first_goal_robot_state)

                    if use_robot_state:
                        bank_record = _select_robot_state_from_bank(
                            robot_state_bank,
                            task_id=task_id,
                            first_goal_idx=first_goal_idx,
                            episode_idx=episode_idx,
                        )
                        if bank_record is not None:
                            robot_state_info = {
                                "success": True,
                                "source": "robot_state_bank",
                                "bank_path": str(robot_state_bank_path),
                                "bank_episode_idx": bank_record["episode_idx"],
                                "bank_steps": bank_record["steps"],
                                "images": bank_record.get("images", {}),
                                "robot_state": bank_record["robot_state"],
                            }
                        else:
                            cache_key = (task_id, episode_idx, first_goal_idx)
                            robot_state_info = first_goal_robot_state_cache.get(cache_key)
                            if robot_state_info is None:
                                robot_state_info = _rollout_until_predicate(
                                    env=env,
                                    client_model=client_model,
                                    task_description=original_instruction,
                                    initial_obs=obs,
                                    predicate_state=goal_state[first_goal_idx],
                                    max_steps=max_steps,
                                    num_steps_wait=args.num_steps_wait,
                                )
                                robot_state_info["source"] = "online_model_rollout"
                                first_goal_robot_state_cache[cache_key] = robot_state_info
                        if not robot_state_info["success"]:
                            logging.warning(
                                "First-goal robot state not found: "
                                f"task={task_id} episode={episode_idx} goal_idx={first_goal_idx}"
                            )
                            subtask_results = _get_goal_predicate_results(env)
                            result = {
                                "task_suite": args.task_suite_name,
                                "task_id": task_id,
                                "condition": condition,
                                "legacy_condition": None,
                                "episode_idx": episode_idx,
                                "original_instruction": original_instruction,
                                "instruction": instruction,
                                "first_goal_idx": first_goal_idx,
                                "oracle_info": None,
                                "robot_state_info": _robot_state_info_for_json(robot_state_info),
                                "oracle_failed": True,
                                "episode_success": False,
                                "subtask_success_rate": 0.0,
                                "subtasks": subtask_results,
                                "video": None,
                            }
                            _jsonl_append(results_jsonl_path, result)
                            continue

                    oracle_info = _apply_oracle_goal_predicate(env, first_goal_idx, args.oracle_settle_steps)
                    if use_robot_state:
                        _apply_robot_state(env, robot_state_info["robot_state"])
                        oracle_info["success_after_robot_state"] = bool(env.env._eval_predicate(goal_state[first_goal_idx]))
                    else:
                        oracle_info["success_after_robot_state"] = oracle_info["success_after"]
                    obs = env.env._get_observations()
                    if not oracle_info["success_after_robot_state"]:
                        logging.warning(f"Oracle predicate not satisfied: {oracle_info}")
                        subtask_results = _get_goal_predicate_results(env)
                        result = {
                            "task_suite": args.task_suite_name,
                            "task_id": task_id,
                            "condition": condition,
                            "legacy_condition": None,
                            "episode_idx": episode_idx,
                            "original_instruction": original_instruction,
                            "instruction": instruction,
                            "first_goal_idx": first_goal_idx,
                            "oracle_info": oracle_info,
                            "robot_state_info": _robot_state_info_for_json(robot_state_info),
                            "oracle_failed": True,
                            "episode_success": False,
                            "subtask_success_rate": 0.0,
                            "subtasks": subtask_results,
                            "video": None,
                        }
                        _jsonl_append(results_jsonl_path, result)
                        continue
                    if condition in SUBTASK_INSTRUCTION_CONDITIONS:
                        instruction = subtask_instruction
                elif condition != "full_rollout":
                    raise ValueError(f"Unknown condition: {condition}")

                done, replay_images, full_actions = _rollout_episode(
                    env=env,
                    client_model=client_model,
                    task_description=instruction,
                    initial_obs=obs,
                    max_steps=max_steps,
                    num_steps_wait=0 if condition in ORACLE_CONDITIONS else args.num_steps_wait,
                )
                subtask_results = _get_goal_predicate_results(env)
                subtask_success_rate = (
                    sum(result["success"] for result in subtask_results) / len(subtask_results)
                    if subtask_results
                    else float(done)
                )

                safe_task = original_instruction.replace(" ", "_")
                suffix = "success" if done else "failure"
                video_name = f"{condition}_task{task_id}_{safe_task}_episode{episode_idx}_{suffix}.mp4"
                if replay_images:
                    imageio.mimwrite(output_dir / video_name, [np.asarray(x) for x in replay_images], fps=10)

                result = {
                    "task_suite": args.task_suite_name,
                    "task_id": task_id,
                    "condition": condition,
                    "legacy_condition": None,
                    "episode_idx": episode_idx,
                    "original_instruction": original_instruction,
                    "instruction": instruction,
                    "first_goal_idx": first_goal_idx,
                    "oracle_info": oracle_info,
                    "robot_state_info": _robot_state_info_for_json(robot_state_info),
                    "episode_success": done,
                    "subtask_success_rate": subtask_success_rate,
                    "subtasks": subtask_results,
                    "video": video_name if replay_images else None,
                }
                _jsonl_append(results_jsonl_path, result)

                key = (task_id, condition)
                aggregate[key]["episodes"] += 1
                aggregate[key]["successes"] += int(done)
                aggregate[key]["subtask_sum"] += float(subtask_success_rate)

                logging.info(
                    f"task={task_id} condition={condition} episode={episode_idx} "
                    f"success={done} subtask_sr={subtask_success_rate:.3f} instruction={instruction}"
                )

        env.close()

    for (task_id, condition), stats in sorted(aggregate.items()):
        logging.info(
            f"Summary task={task_id} condition={condition}: "
            f"episode_sr={stats['successes'] / stats['episodes']:.3f} "
            f"subtask_sr={stats['subtask_sum'] / stats['episodes']:.3f} "
            f"({stats['successes']}/{stats['episodes']})"
        )
    summary_table_path = _write_phase_reset_summary_table(results_jsonl_path)
    logging.info(f"Phase-reset details saved to: {results_jsonl_path}")
    logging.info(f"Phase-reset summary table saved to: {summary_table_path}")
    logging.info(f"Robot state bank saved/loaded at: {robot_state_bank_path}")


def start_debugpy_once():
    import debugpy

    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 10092))
    print("Waiting for VSCode attach on 0.0.0.0:10092 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s | %(message)s",
        datefmt="%m/%d [%H:%M:%S]",
        force=True,
    )
    if os.getenv("DEBUG", False):
        start_debugpy_once()
    tyro.cli(eval_libero_phase_reset)
