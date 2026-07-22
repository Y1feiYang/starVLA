from pathlib import Path

from experiments.libero_composition.libero_composition.bddl_builder import (
    PRESERVED_SECTIONS,
    build_composite_bddl,
    extract_section,
)
from experiments.libero_composition.libero_composition.config import load_pairs


ROOT = Path(__file__).parents[1]
TEMPLATE = """(define (problem LIBERO_Tabletop_Manipulation)
  (:domain robosuite)
  (:language Put the bowl on the plate.)
  (:regions
    (plate_region (:target plate_1) (:ranges ((0 0 0 0))) (:yaw_rotation ((0 0)))))
  (:fixtures
    plate_1 - plate
    flat_stove_1 - flat_stove)
  (:objects
    akita_black_bowl_1 - akita_black_bowl)
  (:obj_of_interest
    akita_black_bowl_1
    plate_1)
  (:init
    (On akita_black_bowl_1 table))
  (:goal
    (And (On akita_black_bowl_1 plate_1)))
)
"""


def test_p1_builder_preserves_base_scene() -> None:
    _, pairs = load_pairs(ROOT / "configs/pairs_goal.yaml")
    pair = pairs["goal_bowl_plate_then_stove"]
    generated = build_composite_bddl(TEMPLATE, pair)
    for name in PRESERVED_SECTIONS:
        assert extract_section(generated, name)[2] == extract_section(TEMPLATE, name)[2]
    assert pair.composite_instruction in extract_section(generated, "language")[2]
    goal = extract_section(generated, "goal")[2]
    assert "(On akita_black_bowl_1 plate_1)" in goal
    assert "(Turnon flat_stove_1)" in goal
