"""Screw yaw is free, but position and upright orientation are still measured."""
import copy
import math

from steward.authoring.service import SCREW_BOARD_JUDGE, screw_board_goal
from steward.math3d import quat_from_axis_angle, quat_from_yaw, quat_mul, quat_rotate
from steward.world.goals import evaluate

BOARD_YAW = 0.4
BOARD_P = [-0.035, -0.674, 0.761]
OFFSETS = [[0.07, 0.05], [0.07, -0.05], [-0.07, 0.05], [-0.07, -0.05]]


def _poses(yaw_deg=(0, 0, 0, 0), shift=(0, 0, 0, 0), tilt_deg=(0, 0, 0, 0)):
    qb = quat_from_yaw(BOARD_YAW)
    poses = {"w:board": {"p": list(BOARD_P), "q": qb}}
    for i, (dx, dy) in enumerate(OFFSETS):
        off = quat_rotate(qb, [dx + shift[i], dy, 0.0])
        q = quat_mul(qb, quat_from_yaw(math.radians(yaw_deg[i])))
        if tilt_deg[i]:
            q = quat_mul(q, quat_from_axis_angle([1.0, 0.0, 0.0], math.radians(tilt_deg[i])))
        poses[f"w:screw-{i}"] = {"p": [BOARD_P[0] + off[0], BOARD_P[1] + off[1], 0.805], "q": q}
    return poses


def _eval(goal, poses):
    return evaluate(goal, lambda eid: poses[eid])


def test_goal_marks_screws_yaw_free_and_carries_version():
    goal = screw_board_goal()
    assert goal["judgeVersion"] == SCREW_BOARD_JUDGE and "yawFree" in goal["judgeRules"]
    assert all(c["yawFree"] for c in goal["constraints"])
    assert goal["tolerance"] == {"positionM": 0.025, "yawDeg": 45.0}
    assert goal["upright"] is True


def test_yaw_off_99_deg_with_correct_position_passes():
    r = _eval(screw_board_goal(), _poses(yaw_deg=(99.43, 12.0, 173.24, -120.0)))
    assert r["complete"] and r["satisfied"] == 4
    assert r["judgeVersion"] == SCREW_BOARD_JUDGE
    assert abs(r["errors"][0]["yawErrDeg"] - 99.43) < 0.05  # still reported, not judged
    assert all(e["yawFree"] for e in r["errors"])


def test_position_off_13_8_cm_still_fails():
    r = _eval(screw_board_goal(), _poses(yaw_deg=(99.0, 0, 0, 0), shift=(0.138, 0, 0, 0)))
    e0 = r["errors"][0]
    assert not e0["satisfied"] and abs(e0["positionErrM"] - 0.138) < 1e-3
    assert r["satisfied"] == 3 and not r["complete"]


def test_position_just_over_tolerance_fails_just_under_passes():
    assert not _eval(screw_board_goal(), _poses(shift=(0.026, 0, 0, 0)))["errors"][0]["satisfied"]
    assert _eval(screw_board_goal(), _poses(shift=(0.024, 0, 0, 0)))["errors"][0]["satisfied"]


def test_lying_screw_at_correct_position_still_fails_upright_gate():
    r = _eval(screw_board_goal(), _poses(tilt_deg=(30.0, 0, 0, 0)))
    assert not r["errors"][0]["satisfied"] and r["satisfied"] == 3


def test_constraints_without_yaw_free_are_judged_as_before():
    goal = copy.deepcopy(screw_board_goal())
    goal.pop("judgeVersion")
    goal.pop("judgeRules")
    for c in goal["constraints"]:
        c.pop("yawFree")
        c.pop("matchGroup")
        c.pop("name")
    r = _eval(goal, _poses(yaw_deg=(99.43, 0, 0, 0)))
    assert not r["errors"][0]["satisfied"] and r["satisfied"] == 3
    assert "judgeVersion" not in r and all("yawFree" not in e for e in r["errors"])
    assert set(r["errors"][0]) == {"a", "b", "satisfied", "positionErrM", "yawErrDeg"}
