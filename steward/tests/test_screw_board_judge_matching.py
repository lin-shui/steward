"""Interchangeable upright screws occupy holes one-to-one, including when their original assignments are
permuted."""
import copy
import math
import random

from steward.authoring.service import SCREW_BOARD_JUDGE, SCREW_BOARD_RULES, screw_board_goal
from steward.math3d import quat_from_axis_angle, quat_from_yaw, quat_mul, quat_rotate
from steward.world.goals import evaluate

BOARD_YAW = 0.4
BOARD_P = [-0.035, -0.674, 0.761]
OFFSETS = [[0.07, 0.05], [0.07, -0.05], [-0.07, 0.05], [-0.07, -0.05]]

# Three upright screws occupy other holes; the fourth rests on the table.
THREE_OCCUPIED_HOLES = {
    "w:board": {"p": [-0.0222, -0.6714, 0.7499], "q": [0.99929, 3e-05, 1e-05, -0.03772]},
    "w:screw-0": {"p": [0.0495, -0.7182, 0.7718], "q": [-0.58226, -0.00051, -0.00048, -0.813]},
    "w:screw-1": {"p": [0.05, -0.6337, 0.7718], "q": [0.99897, 0.00057, -0.0, 0.04536]},
    "w:screw-2": {"p": [-0.1057, -0.7278, 0.7717], "q": [0.99233, 0.00447, -0.00231, -0.12354]},
    "w:screw-3": {"p": [-0.3705, -0.817, 0.7499], "q": [-0.98155, -0.00025, 0.00017, 0.19121]},
}


def _poses(at=(0, 1, 2, 3), yaw_deg=(0, 0, 0, 0), shift=(0, 0, 0, 0), tilt_deg=(0, 0, 0, 0)):
    """Screw i stands at hole ``at[i]`` (None: on the table 30 cm off), ``shift`` along the board's x."""
    qb = quat_from_yaw(BOARD_YAW)
    poses = {"w:board": {"p": list(BOARD_P), "q": qb}}
    for i in range(4):
        dx, dy = OFFSETS[at[i]] if at[i] is not None else [0.37, 0.05 * i]
        off = quat_rotate(qb, [dx + shift[i], dy, 0.0])
        q = quat_mul(qb, quat_from_yaw(math.radians(yaw_deg[i])))
        if tilt_deg[i]:
            q = quat_mul(q, quat_from_axis_angle([1.0, 0.0, 0.0], math.radians(tilt_deg[i])))
        poses[f"w:screw-{i}"] = {"p": [BOARD_P[0] + off[0], BOARD_P[1] + off[1], 0.805], "q": q}
    return poses


def _eval(goal, poses):
    return evaluate(goal, lambda eid: poses[eid])


def _fixed_goal():
    """Goal with each screw assigned to its own numbered hole."""
    goal = copy.deepcopy(screw_board_goal())
    goal.pop("judgeRules")
    for c in goal["constraints"]:
        c.pop("matchGroup")
        c.pop("name")
    return goal


def test_goal_carries_the_match_free_rule_and_keeps_yaw_free():
    goal = screw_board_goal()
    assert goal["judgeVersion"] == SCREW_BOARD_JUDGE == "screw-matchfree-2026-12-07"
    assert goal["judgeRules"] == list(SCREW_BOARD_RULES) == ["yawFree", "matchFree"]
    assert [c["name"] for c in goal["constraints"]] == ["hole_0", "hole_1", "hole_2", "hole_3"]
    assert all(c["yawFree"] and c["matchGroup"] == "screws" and c["a"] == "w:board" for c in goal["constraints"])
    assert [c["offset"] for c in goal["constraints"]] == OFFSETS
    assert goal["tolerance"] == {"positionM": 0.025, "yawDeg": 45.0} and goal["upright"] is True


def test_three_occupied_holes_count_despite_permuted_screws():
    r = _eval(screw_board_goal(), THREE_OCCUPIED_HOLES)
    assert r["satisfied"] == 3 and r["total"] == 4 and not r["complete"]
    assert r["matching"] == {"hole_0": "w:screw-1", "hole_1": "w:screw-0", "hole_2": None, "hole_3": "w:screw-2"}
    assert r["judgeVersion"] == SCREW_BOARD_JUDGE and r["judgeRules"] == ["yawFree", "matchFree"]
    rows = {e["place"]: e for e in r["errors"]}
    assert all(rows[h]["satisfied"] and rows[h]["positionErrM"] <= 0.025 for h in ("hole_0", "hole_1", "hole_3"))
    assert rows["hole_0"]["b"] == rows["hole_0"]["matched"] == "w:screw-1" and rows["hole_0"]["own"] == "w:screw-0"
    # the empty hole reports its own screw's distance, as before
    assert rows["hole_2"]["matched"] is None and rows["hole_2"]["b"] == "w:screw-2" and not rows["hole_2"]["satisfied"]
    assert abs(rows["hole_2"]["positionErrM"] - 0.1129) < 2e-3
    old = _eval(_fixed_goal(), THREE_OCCUPIED_HOLES)
    assert old["satisfied"] == 0 and "matching" not in old
    assert [round(e["positionErrM"], 2) for e in old["errors"]] == [0.09, 0.09, 0.11, 0.29]


def test_normal_pairing_is_judged_exactly_as_before():
    for kw in ({}, {"yaw_deg": (99.43, 12.0, 173.24, -120.0)}, {"shift": (0.02, -0.01, 0.0, 0.024)}):
        new, old = _eval(screw_board_goal(), _poses(**kw)), _eval(_fixed_goal(), _poses(**kw))
        assert new["complete"] and old["complete"] and new["satisfied"] == old["satisfied"] == 4
        assert new["matching"] == {f"hole_{i}": f"w:screw-{i}" for i in range(4)}
        for n, o in zip(new["errors"], old["errors"]):
            assert {k: n[k] for k in o} == o  # same rows; the new one only adds the matching keys
        assert new["largestGroup"] == old["largestGroup"] == new["entities"] == 5


def test_any_one_to_one_arrangement_of_upright_screws_passes():
    for at in ((1, 0, 3, 2), (3, 2, 1, 0), (1, 2, 3, 0)):
        r = _eval(screw_board_goal(), _poses(at=at, yaw_deg=(99.0, 0, -170.0, 30.0)))
        assert r["complete"] and r["satisfied"] == 4
        assert r["matching"] == {f"hole_{at[i]}": f"w:screw-{i}" for i in range(4)}


def test_position_tolerance_and_upright_gate_hold_at_any_hole():
    # screw-0 stands 2.6 cm off hole_1: not seated there; 2.4 cm: seated
    assert _eval(screw_board_goal(), _poses(at=(1, 0, 2, 3), shift=(0.026, 0, 0, 0)))["satisfied"] == 3
    assert _eval(screw_board_goal(), _poses(at=(1, 0, 2, 3), shift=(0.024, 0, 0, 0)))["satisfied"] == 4
    # a screw lying (30 deg) in another hole does not count
    r = _eval(screw_board_goal(), _poses(at=(1, 0, 2, 3), tilt_deg=(30.0, 0, 0, 0)))
    assert r["satisfied"] == 3 and r["matching"]["hole_1"] is None and not r["complete"]
    # The screw is 13.8 cm from its own hole and outside the tolerance of every other hole.
    r = _eval(screw_board_goal(), _poses(shift=(0.138, 0, 0, 0)))
    assert r["satisfied"] == 3 and abs(r["errors"][0]["positionErrM"] - 0.138) < 1e-3 and r["errors"][0]["b"] == "w:screw-0"


def test_one_screw_per_hole_and_one_hole_per_screw():
    # two screws crowd hole_0, hole_1 stays empty: one of them counts, not both
    poses = _poses(at=(0, 0, 2, 3), shift=(0.01, -0.012, 0, 0))
    r = _eval(screw_board_goal(), poses)
    assert r["satisfied"] == 3 and r["matching"]["hole_1"] is None and r["matching"]["hole_0"] == "w:screw-0"
    assert not r["complete"]
    # a screw off the board fills nothing
    r = _eval(screw_board_goal(), _poses(at=(1, 0, None, 2)))
    assert r["satisfied"] == 3 and sorted(v for v in r["matching"].values() if v) == \
        ["w:screw-0", "w:screw-1", "w:screw-3"]


def test_matching_is_maximum_not_greedy():
    # wide tolerance: e-0 fits both places, e-1 only the first; a greedy first-fit would seat one, the maximum is two
    goal = {"kind": "relative-poses", "tolerance": {"positionM": 0.06, "yawDeg": 45.0}, "judgeVersion": "t",
            "entities": ["a", "e-0", "e-1"],
            "constraints": [{"a": "a", "b": "e-0", "offset": [0.0, 0.0], "matchGroup": "g", "yawFree": True},
                            {"a": "a", "b": "e-1", "offset": [0.1, 0.0], "matchGroup": "g", "yawFree": True}]}
    q = quat_from_yaw(0.0)
    poses = {"a": {"p": [0, 0, 0], "q": q}, "e-0": {"p": [0.05, 0, 0], "q": q}, "e-1": {"p": [-0.02, 0, 0], "q": q}}
    r = _eval(goal, poses)
    assert r["satisfied"] == 2 and r["complete"] and r["matching"] == {"0": "e-1", "1": "e-0"}


def test_never_stricter_than_the_fixed_pairing():
    rng = random.Random(1207)
    for _ in range(300):
        at = [rng.choice([0, 1, 2, 3, None]) for _ in range(4)]
        kw = {"at": at, "shift": [rng.uniform(-0.04, 0.04) for _ in range(4)],
              "tilt_deg": [rng.choice([0.0, 0.0, 0.0, 30.0]) for _ in range(4)],
              "yaw_deg": [rng.uniform(-180, 180) for _ in range(4)]}
        new, old = _eval(screw_board_goal(), _poses(**kw)), _eval(_fixed_goal(), _poses(**kw))
        assert new["satisfied"] >= old["satisfied"] and (new["complete"] or not old["complete"])
        seated = [v for v in new["matching"].values() if v]
        assert len(seated) == len(set(seated)) == new["satisfied"] <= 4
