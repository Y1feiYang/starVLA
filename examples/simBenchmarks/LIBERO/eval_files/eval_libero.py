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
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


def _binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = 1.0 - 2.0 * (v > 0.5)
    return np.asarray([bin_val], dtype=np.float32)


def _format_goal_predicate(state) -> str:
    return "(" + " ".join(str(x) for x in state) + ")"


def _get_goal_predicate_results(env) -> list[dict]:
    """Evaluate each BDDL goal predicate with LIBERO's own predicate evaluator."""
    libero_env = getattr(env, "env", env)
    goal_state = getattr(libero_env, "parsed_problem", {}).get("goal_state", [])
    results = []
    for goal_idx, state in enumerate(goal_state):
        success = bool(libero_env._eval_predicate(state))
        results.append(
            {
                "goal_idx": goal_idx,
                "predicate": _format_goal_predicate(state),
                "success": success,
            }
        )
    return results


def _format_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f}%"


def _write_eval_summary_table(subtask_jsonl_path: pathlib.Path) -> pathlib.Path:
    records = []
    with subtask_jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    groups = defaultdict(list)
    for record in records:
        groups[(int(record["task_id"]), record.get("task_description", ""))].append(record)

    rows = []
    total_successes = 0
    total_episodes = 0
    total_subtask_sum = 0.0
    for (task_id, task_description), items in sorted(groups.items()):
        successes = sum(int(bool(item.get("episode_success", False))) for item in items)
        subtask_sum = sum(float(item.get("subtask_success_rate", 0.0)) for item in items)
        total_successes += successes
        total_episodes += len(items)
        total_subtask_sum += subtask_sum
        rows.append(
            {
                "task_id": task_id,
                "task": task_description,
                "episodes": len(items),
                "successes": successes,
                "episode_sr": successes / len(items) if items else None,
                "subtask_sr": subtask_sum / len(items) if items else None,
            }
        )

    table_path = subtask_jsonl_path.parent / "eval_summary_table.md"
    lines = [
        "# LIBERO Eval Summary Table",
        "",
        f"Source: `{subtask_jsonl_path.name}`",
        "",
        "| Task | Episodes | Episode Success | Episode SR | Subtask SR | Task Description |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['task_id']} | {row['episodes']} | {row['successes']}/{row['episodes']} | "
            f"{_format_rate(row['episode_sr'])} | {_format_rate(row['subtask_sr'])} | {row['task']} |"
        )
    if total_episodes:
        lines.extend(
            [
                "",
                "## Overall",
                "",
                "| Episodes | Episode Success | Episode SR | Subtask SR |",
                "|---:|---:|---:|---:|",
                f"| {total_episodes} | {total_successes}/{total_episodes} | "
                f"{_format_rate(total_successes / total_episodes)} | "
                f"{_format_rate(total_subtask_sum / total_episodes)} |",
            ]
        )
    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table_path


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 10093

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_goal"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task
    max_tasks: int = -1  # If > 0, limit the number of tasks evaluated (smoke / quick check). -1 = run all.

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "experiments/libero/logs"  # Path to save videos

    seed: int = 7  # Random Seed (for reproducibility)

    pretrained_path: str = ""

    # Dataset key for un-normalization. None = auto (only if model trained on a single dataset).
    unnorm_key: str | None = None

    post_process_action: bool = True

    job_name: str = "test"


def eval_libero(args: Args) -> None:
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4)}")

    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    # args.video_out_path = f"{date_base}+{args.job_name}"

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client_model = ModelClient(
        host=args.host,
        port=args.port,
        unnorm_key=args.unnorm_key,
    )

    # Optional smoke-test cap (still useful for quick verification with -1 = full run).
    n_eval_tasks = num_tasks_in_suite if args.max_tasks <= 0 else min(args.max_tasks, num_tasks_in_suite)
    logging.info(f"Evaluating {n_eval_tasks} of {num_tasks_in_suite} tasks (max_tasks={args.max_tasks})")

    # Start evaluation
    total_episodes, total_successes = 0, 0
    subtask_jsonl_path = pathlib.Path(args.video_out_path) / "subtask_success_by_trial.jsonl"
    subtask_jsonl_path.write_text("", encoding="utf-8")
    total_subtask_stats = defaultdict(lambda: {"successes": 0, "episodes": 0})
    for task_id in tqdm.tqdm(range(n_eval_tasks)):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Start episodes
        task_episodes, task_successes = 0, 0
        task_subtask_stats = defaultdict(lambda: {"successes": 0, "episodes": 0})
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
            logging.info(f"\nTask: {task_description}")

            # Reset environment
            client_model.reset(task_description=task_description)  # Reset the client connection
            env.reset()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            replay_images = []
            full_actions = []

            logging.info(f"Starting episode {task_episodes + 1}...")
            step = 0

            # full_actions = np.load("./debug/action.npy")

            while t < max_steps + args.num_steps_wait:
                # try:
                # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                # and we need to wait for them to fall
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                # IMPORTANT: rotate 180 degrees to match train preprocessing
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

                # Save preprocessed image for replay video
                replay_images.append(img)

                state = np.concatenate(
                    (
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    )
                )

                observation = {  #
                    "observation.primary": np.expand_dims(img, axis=0),  # (H, W, C), dtype=unit8, range(0-255)
                    "observation.wrist_image": np.expand_dims(wrist_img, axis=0),  # (H, W, C)
                    "observation.state": np.expand_dims(state, axis=0),
                    "instruction": [str(task_description)],
                }

                # align key with model API --> two images provided here --> check training
                example_dict = {
                    "image": [observation["observation.primary"][0], observation["observation.wrist_image"][0]],
                    "lang": observation["instruction"][0],
                }

                start_time = time.time()

                response = client_model.step(example=example_dict, step=step)

                end_time = time.time()
                # print(f"time: {end_time - start_time}")

                # #
                raw_action = response["raw_action"]

                world_vector_delta = np.asarray(raw_action.get("world_vector"), dtype=np.float32).reshape(-1)
                rotation_delta = np.asarray(raw_action.get("rotation_delta"), dtype=np.float32).reshape(-1)
                open_gripper = np.asarray(raw_action.get("open_gripper"), dtype=np.float32).reshape(-1)
                gripper = _binarize_gripper_open(open_gripper)

                if not (world_vector_delta.size == 3 and rotation_delta.size == 3 and open_gripper.size == 1):
                    logging.warning(
                        f"Unexpected action sizes: "
                        f"wv={world_vector_delta.shape}, rot={rotation_delta.shape}, grip={gripper.shape}. "
                        f"Falling back to LIBERO_DUMMY_ACTION."
                    )
                    raise ValueError(
                        f"Invalid action sizes: world_vector={world_vector_delta.shape}, "
                        f"rotation_delta={rotation_delta.shape}, gripper={gripper.shape}"
                    )
                else:
                    delta_action = np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0)

                full_actions.append(delta_action)

                # __import__("ipdb").set_trace()
                # see ../robosuite/controllers/controller_factory.py
                obs, reward, done, info = env.step(delta_action.tolist())
                if done:
                    task_successes += 1
                    total_successes += 1
                    break
                t += 1
                step += 1

            task_episodes += 1
            total_episodes += 1
            subtask_results = _get_goal_predicate_results(env)
            subtask_success_rate = (
                sum(result["success"] for result in subtask_results) / len(subtask_results)
                if subtask_results
                else float(done)
            )
            for result in subtask_results:
                key = f"task_{task_id}/{result['predicate']}"
                task_subtask_stats[result["predicate"]]["successes"] += int(result["success"])
                task_subtask_stats[result["predicate"]]["episodes"] += 1
                total_subtask_stats[key]["successes"] += int(result["success"])
                total_subtask_stats[key]["episodes"] += 1

            with subtask_jsonl_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "task_suite": args.task_suite_name,
                            "task_id": task_id,
                            "task_description": task_description,
                            "episode_idx": episode_idx,
                            "episode_success": bool(done),
                            "subtask_success_rate": subtask_success_rate,
                            "subtasks": subtask_results,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            imageio.mimwrite(
                pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_episode{episode_idx}_{suffix}.mp4",
                [np.asarray(x) for x in replay_images],
                fps=10,
            )

            full_actions = np.stack(full_actions)
            # np.save(pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_episode{episode_idx}_{suffix}.npy", full_actions)

            # print(pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_episode{episode_idx}_{suffix}.mp4")
            # Log current results
            logging.info(f"Success: {done}")
            logging.info(f"Subtask success rate: {subtask_success_rate:.3f}")
            for result in subtask_results:
                logging.info(f"  {result['predicate']}: {result['success']}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        for predicate, stats in sorted(task_subtask_stats.items()):
            logging.info(
                f"Current task subtask success rate [{predicate}]: "
                f"{stats['successes'] / stats['episodes']:.3f} "
                f"({stats['successes']}/{stats['episodes']})"
            )
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")
    for key, stats in sorted(total_subtask_stats.items()):
        logging.info(
            f"Total subtask success rate [{key}]: "
            f"{stats['successes'] / stats['episodes']:.3f} ({stats['successes']}/{stats['episodes']})"
        )
    summary_table_path = _write_eval_summary_table(subtask_jsonl_path)
    logging.info(f"Subtask trial details saved to: {subtask_jsonl_path}")
    logging.info(f"Eval summary table saved to: {summary_table_path}")


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def start_debugpy_once():
    import debugpy

    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 10092))
    print("🔍 Waiting for VSCode attach on 0.0.0.0:10092 ...")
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
    tyro.cli(eval_libero)
