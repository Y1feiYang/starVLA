from __future__ import annotations

import argparse
import json
from pathlib import Path


def _records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    inputs = [Path(value).resolve() for value in args.inputs]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)

    episodes = [row for source in inputs for row in _records(source / "episodes.jsonl")]
    keys = [
        (row["condition"], int(row["init_state_id"]), int(row["seed"]))
        for row in episodes
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("Input runs contain duplicate episode keys")
    requests = [row for source in inputs for row in _records(source / "requests.jsonl")]
    for filename, rows in (("episodes.jsonl", episodes), ("requests.jsonl", requests)):
        with (output / filename).open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
    (output / "source_runs.json").write_text(
        json.dumps(
            {
                "sources": [str(path) for path in inputs],
                "episode_count": len(episodes),
                "request_count": len(requests),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Merged {len(episodes)} episodes and {len(requests)} requests into {output}")


if __name__ == "__main__":
    main()
