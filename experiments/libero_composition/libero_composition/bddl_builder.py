from __future__ import annotations

from pathlib import Path

from .config import PairConfig, PredicateConfig


PRESERVED_SECTIONS = ("regions", "fixtures", "objects", "init")


def extract_section(text: str, name: str) -> tuple[int, int, str]:
    marker = f"(:{name}"
    start = text.find(marker)
    if start < 0:
        raise ValueError(f"BDDL section not found: {name}")
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return start, index + 1, text[start : index + 1]
    raise ValueError(f"Unbalanced BDDL section: {name}")


def replace_section(text: str, name: str, replacement: str) -> str:
    start, end, _ = extract_section(text, name)
    return text[:start] + replacement + text[end:]


def _predicate_text(spec: PredicateConfig) -> str:
    return f"({spec.predicate} {' '.join(spec.args)})"


def build_composite_bddl(template_text: str, pair: PairConfig) -> str:
    before = {name: extract_section(template_text, name)[2] for name in PRESERVED_SECTIONS}
    output = replace_section(template_text, "language", f"(:language {pair.composite_instruction})")
    objects = "\n    ".join(pair.obj_of_interest)
    output = replace_section(output, "obj_of_interest", f"(:obj_of_interest\n    {objects}\n  )")
    goals = "\n      ".join(
        _predicate_text(spec) for spec in (*pair.task_a_goal, *pair.task_b_goal)
    )
    output = replace_section(output, "goal", f"(:goal\n    (And\n      {goals}\n    )\n  )")
    after = {name: extract_section(output, name)[2] for name in PRESERVED_SECTIONS}
    if before != after:
        raise AssertionError("Builder changed a base-scene section")
    return output


def generate_pair_bddl(template_path: Path, output_path: Path, pair: PairConfig) -> Path:
    template = template_path.read_text(encoding="utf-8")
    generated = build_composite_bddl(template, pair)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(generated, encoding="utf-8")
    return output_path
