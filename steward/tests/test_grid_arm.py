"""A generated body's planar arm answers reachability from the table its generator solved on the robot's model."""
from __future__ import annotations

import math

import numpy as np
import pytest

from steward.ego.grid_arm import GridArm, axis_values, decode_envelope, encode_envelope

LIFT, REACH = [0.0, 1.3, 0.05], [0.05, 0.7, 0.05]
YAWS, ROLLS = [-math.pi / 2, 0.0, math.pi / 2], [-math.pi / 2, 0.0, math.pi / 2, math.pi]


def grid_profile(hole=None, tool_offset=0.26, lateral=0.0, opening=0.08, speed=None, rolls=ROLLS) -> dict:
    """A synthetic generated profile: every cell reachable except where ``hole(reach, lift)`` is true."""
    lifts, reaches = axis_values(LIFT), axis_values(REACH)
    bitmap = np.ones((len(YAWS), len(rolls), 1, len(reaches), len(lifts)), dtype=bool)
    if hole is not None:
        for r, reach in enumerate(reaches):
            for k, lift in enumerate(lifts):
                bitmap[:, :, :, r, k] = not hole(reach, lift)
    gripper = {"openingM": opening, **({"speedMps": speed} if speed else {})}
    return {"id": "synthetic-grid", "display": "synthetic", "generated": {"sources": [{"path": "x", "sha256": "0"}]},
            "base": {"footprint": [0.73, 0.5], "centre": [-0.185, 0.0], "pivot": [-0.21, 0.0], "height": 0.38,
                     "groundClearance": 0.0},
            "arms": [{"id": "arm", "model": "grid", "tool_offset": tool_offset, "lateral": lateral,
                      "envelope": {"grid": {"lift": LIFT, "reach": REACH, "yaw": YAWS, "roll": rolls, "pitch": [0.0]},
                                   "reachable": encode_envelope(bitmap)}}],
            "gripper": gripper}


def floor_hole(reach, lift):
    """A Panda-like floor: low heights only at middle reaches."""
    return lift < (0.30 if 0.25 <= reach <= 0.55 else 0.80)


def test_bitmap_round_trips():
    profile = grid_profile(floor_hole)
    axes, bitmap = decode_envelope(profile["arms"][0]["envelope"])
    assert bitmap.shape == (3, 4, 1, len(axes["reach"]), len(axes["lift"]))
    assert encode_envelope(bitmap) == profile["arms"][0]["envelope"]["reachable"]


def test_geometry_is_the_table_bounding_box():
    g = GridArm(grid_profile(floor_hole)).geometry
    assert (g.lift_min, g.lift_max) == pytest.approx((0.30, 1.30))
    assert (g.reach_min, g.reach_max) == pytest.approx((0.05, 0.70))
    assert (g.tool_offset, g.lateral, g.jaw_opening, g.wrist_pitch_max) == (0.26, 0.0, 0.08, 0.0)
    assert g.wrist_yaw_max == pytest.approx(math.pi / 2) and g.wrist_roll_max == pytest.approx(math.pi / 2)


def test_reachable_needs_every_surrounding_cell():
    arm = GridArm(grid_profile(floor_hole))
    assert arm.reachable(0.30, 0.40) and arm.reachable(0.33, 0.40)
    assert not arm.reachable(0.31, 0.20), "outside the middle reaches the floor is at 0.80"
    assert not arm.reachable(0.40, 0.24), "between 0.20 (hole) and 0.25: one surrounding cell is in the hole"
    assert arm.reachable(0.80, 0.24)
    assert not arm.reachable(1.31, 0.40) and not arm.reachable(0.5, 0.71) and not arm.reachable(0.5, 0.04)
    assert arm.reachable(0.5, 0.4, wrist_roll=math.pi / 4) and not arm.reachable(0.5, 0.4, wrist_roll=2.0)
    assert not arm.reachable(0.5, 0.4, wrist_yaw=2.0) and not arm.reachable(0.5, 0.4, wrist_pitch=0.2)


def test_min_lift_and_pitch_follow_the_table():
    arm = GridArm(grid_profile(floor_hole))
    assert arm.min_lift_for(0.40) == pytest.approx(0.30)
    assert arm.min_lift_for(0.15) == pytest.approx(0.80)
    assert arm.min_lift_for(0.15, lo=0.83) == pytest.approx(0.83)
    assert arm.min_lift_for(0.20, lo=0.55) == pytest.approx(0.80)
    assert arm.min_lift_for(0.15, hi=0.6) is None
    assert arm.pitch_for(0.5, 0.4) == 0.0 and arm.pitch_for(0.1, 0.4) is None


def test_a_declared_envelope_narrows_the_table():
    from steward.ego.bodies import with_arm_geometry

    arm = with_arm_geometry(GridArm(grid_profile(floor_hole)), {"lift": [0.5, 1.0]})
    assert not arm.reachable(0.4, 0.4) and arm.reachable(0.5, 0.4) and not arm.reachable(1.1, 0.4)


def test_a_wrist_angle_within_the_generator_tolerance_is_the_tabulated_one():
    def turned_hole(arm_profile):
        # The arm reaches 0.20 with the wrist straight but not turned a quarter.
        axes, bitmap = decode_envelope(arm_profile["arms"][0]["envelope"])
        r = int(np.argmin(np.abs(np.array(axes["reach"]) - 0.20)))
        bitmap[0, :, :, r, :] = False
        bitmap[2, :, :, r, :] = False
        arm_profile["arms"][0]["envelope"]["reachable"] = encode_envelope(bitmap)
        return arm_profile

    profile = turned_hole(grid_profile())
    profile["generated"]["ik"] = {"rot_tol_rad": math.radians(2.0)}
    arm = GridArm(profile)
    assert arm.reachable(0.9, 0.20, wrist_yaw=0.01, wrist_roll=-0.01)
    assert not arm.reachable(0.9, 0.20, wrist_yaw=0.2), "past the tolerance both tabulated turns must hold"
    strict = turned_hole(grid_profile())
    assert not GridArm(strict).reachable(0.9, 0.20, wrist_yaw=0.01), "a profile without a tolerance stays strict"
