from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    rate = successes / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _latest_attempts(path: Path) -> list[dict[str, Any]]:
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        key = (record["condition"], int(record["init_state_id"]), int(record["seed"]))
        latest[key] = record
    return list(latest.values())


def summarize(run_dir: Path) -> dict[str, Any]:
    records = _latest_attempts(run_dir / "episodes.jsonl")
    grouped = defaultdict(list)
    for record in records:
        grouped[record["condition"]].append(record)
    conditions = {}
    for name, items in sorted(grouped.items()):
        valid = [item for item in items if item.get("error") is None]
        task = valid[0]["task"] if valid else items[0].get("task")
        metric = "task8_success" if task == "task8" else "task7_success" if task == "task7" else "composite_success"
        successes = sum(bool(item.get(metric)) for item in valid)
        low, high = _wilson(successes, len(valid))
        summary = {
            "group": items[0].get("group"),
            "task": task,
            "routing_mode": items[0].get("routing_mode"),
            "valid": len(valid),
            "errors": len(items) - len(valid),
            "successes": successes,
            "success_rate": successes / len(valid) if valid else None,
            "wilson95_low": low if valid else None,
            "wilson95_high": high if valid else None,
            "mean_total_steps": sum(item["total_steps"] for item in valid) / len(valid) if valid else None,
        }
        if task == "composite":
            prefix = sum(bool(item["prefix_success"]) for item in valid)
            task7 = sum(bool(item["task7_success"]) for item in valid)
            switched = [item for item in valid if item["prefix_success"]]
            task7_after = [item["task7_steps_after_switch"] for item in switched if item["task7_steps_after_switch"] is not None]
            task8_steps = [item["task8_finish_step"] for item in valid if item["task8_finish_step"] is not None]
            summary.update(
                {
                    "prefix_successes": prefix,
                    "prefix_success_rate": prefix / len(valid) if valid else None,
                    "task7_successes": task7,
                    "task7_given_task8": task7 / prefix if prefix else None,
                    "mean_task8_finish_step": sum(task8_steps) / len(task8_steps) if task8_steps else None,
                    "mean_task7_steps_after_switch": sum(task7_after) / len(task7_after) if task7_after else None,
                    "early_task7_predicate_count": sum(bool(item["early_task7_predicate"]) for item in valid),
                    "task8_destroyed_count": sum(bool(item["task7_success"] and not item["task8_true_at_end"]) for item in valid),
                    "failure_reasons": {
                        reason: sum(item.get("failure_reason") == reason for item in valid)
                        for reason in sorted({item.get("failure_reason") for item in valid if item.get("failure_reason")})
                    },
                }
            )
        conditions[name] = summary
    result = {
        "run_id": run_dir.name,
        "episode_attempts": sum(1 for line in (run_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()),
        "unique_episodes": len(records),
        "conditions": conditions,
    }
    if "B_composite" in conditions and "C_composite" in conditions:
        result["C_minus_B_composite_gap"] = conditions["C_composite"]["success_rate"] - conditions["B_composite"]["success_rate"]
        result["C_minus_B_prefix_gap"] = conditions["C_composite"]["prefix_success_rate"] - conditions["B_composite"]["prefix_success_rate"]
    return result


def write_outputs(run_dir: Path, summary: dict[str, Any]) -> None:
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fieldnames = sorted({key for item in summary["conditions"].values() for key in item if key != "failure_reasons"})
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition", *fieldnames])
        writer.writeheader()
        for condition, item in summary["conditions"].items():
            writer.writerow({"condition": condition, **{key: item.get(key) for key in fieldnames}})
    lines = [
        "# StarVLA 长程任务 Condition 隔离实验报告",
        "",
        f"Run: `{summary['run_id']}`；唯一 episodes: {summary['unique_episodes']}。",
        "",
        "## 条件结果",
        "",
        "| Condition | Task | Routing | Valid | Success | SR | Prefix SR | P(Task7|Task8) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, item in summary["conditions"].items():
        def value(key: str) -> str:
            raw = item.get(key)
            return "—" if raw is None else f"{raw:.3f}"
        lines.append(
            f"| {name} | {item['task']} | {item['routing_mode']} | {item['valid']} | "
            f"{item['successes']} | {value('success_rate')} | {value('prefix_success_rate')} | "
            f"{value('task7_given_task8')} |"
        )
    lines.extend(
        [
            "",
            "## 主比较",
            "",
            f"- C−B 完整组合成功率差：`{summary.get('C_minus_B_composite_gap', 'n/a')}`。",
            f"- C−B Task 8 prefix 成功率差：`{summary.get('C_minus_B_prefix_gap', 'n/a')}`。",
            "- `wrong_object_operation` 第一版没有可靠的自动状态判据；失败 episode 标记为 `requires_video_review=true`，不得把空值解释为没有错误对象操作。",
            "- D 组微调按用户决定不在本轮范围内。",
        ]
    )
    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    summary = summarize(run_dir)
    write_outputs(run_dir, summary)
    print(run_dir / "REPORT.md")


if __name__ == "__main__":
    main()
