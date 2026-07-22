from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


METRICS = (
    "total_steps",
    "mean_action_chunk_mse",
    "mean_action_chunk_cosine_similarity",
    "mean_first_action_mean_absolute_difference",
    "initial_first_action_mean_absolute_difference",
    "mean_visible_tokens",
    "mean_vision_tokens",
    "mean_current_body_tokens",
    "mean_current_end_tokens",
)


def _mean(rows: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return mean(values) if values else None


def summarize(run_dir: Path) -> tuple[list[dict], dict]:
    episodes = [
        json.loads(line)
        for line in (run_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    errors = [row for row in episodes if row.get("error")]
    if errors:
        raise RuntimeError(f"Cannot summarize: {len(errors)} episode errors")
    grouped: dict[str, list[dict]] = {}
    for row in episodes:
        grouped.setdefault(row["condition"], []).append(row)
    rows = []
    for condition, items in sorted(grouped.items()):
        rows.append(
            {
                "condition": condition,
                "variant": items[0]["variant"],
                "task": items[0]["task"],
                "routing_mode": items[0]["routing_mode"],
                "include_current_end_marker": items[0][
                    "include_current_end_marker"
                ],
                "episodes": len(items),
                "successes": sum(bool(item["success"]) for item in items),
                "success_rate": mean(bool(item["success"]) for item in items),
                **{f"mean_{key}": _mean(items, key) for key in METRICS},
            }
        )

    by_variant: dict[str, list[dict]] = {}
    for row in episodes:
        by_variant.setdefault(row["variant"], []).append(row)
    variants = []
    for variant, items in sorted(by_variant.items()):
        variants.append(
            {
                "variant": variant,
                "episodes": len(items),
                "successes": sum(bool(item["success"]) for item in items),
                "success_rate": mean(bool(item["success"]) for item in items),
                "mean_action_chunk_mse": _mean(items, "mean_action_chunk_mse"),
            }
        )
    best_successes = max(item["successes"] for item in variants)
    tied = [item for item in variants if item["successes"] == best_successes]
    selected = next(
        (item for item in tied if item["variant"] == "C4"),
        min(tied, key=lambda item: item["mean_action_chunk_mse"]),
    )
    selection = {
        "selected_variant": selected["variant"],
        "rule": "maximize 40-episode success count; prefer C4 on ties; otherwise lower teacher action MSE",
        "variants": variants,
    }
    return rows, selection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    rows, selection = summarize(run_dir)
    (run_dir / "summary.json").write_text(
        json.dumps({"conditions": rows, "selection": selection}, indent=2) + "\n",
        encoding="utf-8",
    )
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Step 2 无训练路由消融结果",
        "",
        "| Condition | Success | Mean steps | Teacher MSE | Cosine | First-action MAE | Visible / Vision / Current / End tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['condition']} | {row['successes']}/{row['episodes']} "
            f"| {row['mean_total_steps']:.2f} | {row['mean_mean_action_chunk_mse']:.6f} "
            f"| {row['mean_mean_action_chunk_cosine_similarity']:.6f} "
            f"| {row['mean_mean_first_action_mean_absolute_difference']:.6f} "
            f"| {row['mean_mean_visible_tokens']:.1f} / {row['mean_mean_vision_tokens']:.1f} / "
            f"{row['mean_mean_current_body_tokens']:.1f} / {row['mean_mean_current_end_tokens']:.1f} |"
        )
    lines.extend(
        [
            "",
            f"选择：**{selection['selected_variant']}**。",
            "",
            f"规则：{selection['rule']}。",
        ]
    )
    (run_dir / "RESULTS_STEP2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
