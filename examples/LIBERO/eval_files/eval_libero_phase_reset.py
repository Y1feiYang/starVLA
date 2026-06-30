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
from examples.LIBERO.eval_files.model2libero_interface import ModelClient

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

DEFAULT_FIRST_GOAL_INDEX = {
    3: 1,  # bowl in drawer -> evaluate drawer close
    4: 0,  # white mug on left plate -> evaluate yellow mug
    8: 0,  # first moka pot on stove -> evaluate remaining moka pot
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


def _parse_int_list(value: str) -> list[int]:
    if not value.strip():
        return []
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _parse_str_list(value: str) -> list[str]:
    if not value.strip():
        return []
    return [x.strip().lower() for x in value.split(",") if x.strip()]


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
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        replay_images.append(img)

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
        delta_action = np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0)
        full_actions.append(delta_action)

        obs, reward, done, info = env.step(delta_action.tolist())
        if done:
            break
        t += 1
        step += 1

    return bool(done), replay_images, full_actions


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 10093
    pretrained_path: str = ""
    task_suite_name: str = "libero_10"
    task_ids: str = "4,8,3"
    conditions: str = "c1,c2,c3"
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

    client_model = ModelClient(host=args.host, port=args.port, unnorm_key=args.unnorm_key)
    aggregate = defaultdict(lambda: {"episodes": 0, "successes": 0, "subtask_sum": 0.0})

    for task_id in tqdm.tqdm(task_ids, desc="tasks"):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, original_instruction = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
        goal_state = env.env.parsed_problem["goal_state"]
        first_goal_idx = first_goal_indices.get(task_id, 0)
        if first_goal_idx < 0 or first_goal_idx >= len(goal_state):
            raise ValueError(f"Invalid first_goal_idx={first_goal_idx} for task_id={task_id}, goals={goal_state}")
        subtask_instruction = subtask_instructions.get(task_id)
        if "c3" in conditions and not subtask_instruction:
            raise ValueError(
                f"No subtask instruction for task_id={task_id}. "
                f"Provide --args.subtask-instructions '{task_id}:your instruction'."
            )

        for condition in conditions:
            for episode_idx in tqdm.tqdm(range(args.num_trials_per_condition), desc=f"task{task_id}-{condition}"):
                env.reset()
                obs = env.set_init_state(initial_states[episode_idx])
                oracle_info = None
                instruction = original_instruction

                if condition in {"c2", "c3"}:
                    oracle_info = _apply_oracle_goal_predicate(env, first_goal_idx, args.oracle_settle_steps)
                    obs = env.env._get_observations()
                    if not oracle_info["success_after"]:
                        logging.warning(f"Oracle predicate not satisfied: {oracle_info}")
                        subtask_results = _get_goal_predicate_results(env)
                        result = {
                            "task_suite": args.task_suite_name,
                            "task_id": task_id,
                            "condition": condition,
                            "episode_idx": episode_idx,
                            "original_instruction": original_instruction,
                            "instruction": instruction,
                            "first_goal_idx": first_goal_idx,
                            "oracle_info": oracle_info,
                            "oracle_failed": True,
                            "episode_success": False,
                            "subtask_success_rate": 0.0,
                            "subtasks": subtask_results,
                            "video": None,
                        }
                        with results_jsonl_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(result, ensure_ascii=False) + "\n")
                        continue
                    if condition == "c3":
                        instruction = subtask_instruction
                elif condition != "c1":
                    raise ValueError(f"Unknown condition: {condition}")

                done, replay_images, full_actions = _rollout_episode(
                    env=env,
                    client_model=client_model,
                    task_description=instruction,
                    initial_obs=obs,
                    max_steps=max_steps,
                    num_steps_wait=0 if condition in {"c2", "c3"} else args.num_steps_wait,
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
                    "episode_idx": episode_idx,
                    "original_instruction": original_instruction,
                    "instruction": instruction,
                    "first_goal_idx": first_goal_idx,
                    "oracle_info": oracle_info,
                    "episode_success": done,
                    "subtask_success_rate": subtask_success_rate,
                    "subtasks": subtask_results,
                    "video": video_name if replay_images else None,
                }
                with results_jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")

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
    logging.info(f"Phase-reset details saved to: {results_jsonl_path}")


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
