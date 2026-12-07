"""A fixed-root body (a table-mounted arm) works from where it stands: arm skills turn the arm's plane toward the
target and reach along it, a navigate goal elsewhere is refused, and the arm parks at the robot's home posture."""
from __future__ import annotations

import math

import pytest

from steward.ego.bodies import _generated_config, robot_model
from steward.ego.esim import Esim, EsimConfig
from steward.ego.grid_arm import GridArm
from steward.ego.runtime import RuntimeConfig

from test_body_footprint import _counter_with_cup
from test_grid_arm import grid_profile


def _fixed(hole=None):
    profile = grid_profile(hole, tool_offset=0.0)
    profile["base"]["fixedRoot"] = True
    profile["arms"][0]["home_tcp"] = {"reach": 0.45, "lift": 1.17}
    return profile


def _esim(profile):
    return Esim(robot_model("steward-bot"), config=EsimConfig(fixed_root=True), arm=GridArm(profile))


def test_a_far_target_is_refused_from_where_the_robot_stands():
    es = _counter_with_cup()  # robot at (1.6, 0) facing -x; the cup at (-0.15, 0): far out of any reach
    far = _esim(_fixed()).predict(es, "pick", {"target": "e:3"})
    assert not far["feasible"]
    assert "does not move its base" in " ".join(far.get("issues", [])) + str(far.get("reason", ""))


def _near_cup(dx, dy):
    from test_esim_drawer_place import _track
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    est.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.joints = {"lift": 1.17, "reach": 0.45, "wrist_yaw": 0.0, "wrist_roll": 0.0}
    _track(est, "e:2", "table", [0.6, 0.0, 0.45], [0.8, 1.2, 0.9])
    _track(est, "e:3", "cup", [dx, dy, 0.95], [0.08, 0.08, 0.10])
    return est.to_scene()


def test_the_dock_is_the_standing_point_and_the_heading_points_at_the_target():
    es = _near_cup(0.40, 0.30)
    out = _esim(_fixed()).predict(es, "pick", {"target": "e:3"})
    assert out["feasible"], out.get("issues")
    plan = out["plan"]
    assert plan["dock"][:2] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert plan["predock"][:2] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert plan["path"] == [[0.0, 0.0]]
    assert plan["yaw"] == pytest.approx(math.atan2(0.30, 0.40), abs=1e-6)
    assert plan["reach"] == pytest.approx(0.5, abs=0.02)
    assert "retreat" not in plan


def test_a_target_beyond_reach_is_refused_not_driven_to():
    es = _near_cup(0.40, 0.30)
    out = _esim(_fixed(lambda reach, lift: reach > 0.45)).predict(es, "pick", {"target": "e:3"})
    assert not out["feasible"]


def test_navigate_elsewhere_is_refused_and_a_turn_in_place_is_not():
    es = _near_cup(0.40, 0.30)
    esim = _esim(_fixed())
    away = esim.predict(es, "navigate", {"x": 0.5, "y": 0.0})
    assert not away["feasible"]
    turn = esim.predict(es, "navigate", {"x": 0.0, "y": 0.0, "yaw": 1.0})
    assert turn["feasible"], turn.get("issues")
    assert turn["plan"]["path"] == [[0.0, 0.0]]


def test_a_mobile_body_keeps_docking_at_the_support_side():
    es = _near_cup(0.40, 0.30)
    mobile = Esim(robot_model("steward-bot"), arm=GridArm(grid_profile())).predict(es, "pick", {"target": "e:3"})
    if mobile["feasible"]:
        assert mobile["plan"]["dock"][:2] != pytest.approx([0.0, 0.0], abs=1e-3)


def test_the_fixed_root_config_parks_at_the_home_grasp_point():
    profile = _fixed()
    cfg = _generated_config(profile, RuntimeConfig())
    assert cfg.esim.fixed_root
    assert cfg.motion.retract_reach == pytest.approx(0.45, abs=0.02)
    assert cfg.motion.stow_lift >= 1.17 - 1e-9
    mobile = _generated_config(grid_profile(), RuntimeConfig())
    assert not mobile.esim.fixed_root
    assert mobile.esim == RuntimeConfig().esim


def _near_drawer(x, y, yaw):
    from test_esim_drawer_place import _track
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    est.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.joints = {"lift": 1.17, "reach": 0.45, "wrist_yaw": 0.0, "wrist_roll": 0.0}
    _track(est, "e:21", "drawer", [x, y, 0.95], [0.30, 0.40, 0.15], yaw=yaw)
    return est.to_scene()


def test_a_home_grasp_point_off_the_table_parks_at_the_highest_lift_below_it():
    # The table holds nothing above 1.00 m: the home grasp point (1.17 m) is not on it, so the arm stows lower.
    profile = _fixed(lambda reach, lift: lift > 1.01)
    cfg = _generated_config(profile, RuntimeConfig())
    assert cfg.motion.stow_lift == pytest.approx(1.00, abs=1e-6)
    assert GridArm(profile).reachable(cfg.motion.stow_lift, cfg.motion.retract_reach)


def test_a_drawer_along_the_arm_is_pulled_by_the_arm_from_where_the_robot_stands():
    out = _esim(_fixed()).predict(_near_drawer(0.80, 0.0, math.pi), "open", {"target": "e:21"})
    assert out["feasible"], out.get("issues")
    plan = out["plan"]
    for key in ("dock", "predock", "end", "viewing"):
        assert plan[key][:2] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert plan["path"] == [[0.0, 0.0]] and plan["pathLength"] == 0.0
    assert plan["yaw"] == pytest.approx(0.0, abs=1e-6)
    handle_reach = math.hypot(*plan["handle"][:2])
    assert plan["pullReach"] == pytest.approx(handle_reach - plan["distance"], abs=1e-6)
    assert plan["handleProbesSide"] == []


def test_a_drawer_across_the_arm_is_refused():
    out = _esim(_fixed()).predict(_near_drawer(0.45, 0.45, math.pi), "open", {"target": "e:21"})
    assert not out["feasible"]
    assert "arm's line" in " ".join(out.get("issues", []))


def test_a_fixed_root_does_not_plan_a_floor_place():
    with pytest.raises(Exception, match="base is fixed"):
        _esim(_fixed())._predict_floor_place(_near_cup(0.40, 0.30), None, {})


def test_the_skills_refuse_a_base_move_and_align_by_turning():
    from types import SimpleNamespace
    from steward.ego.skills import MotionConfig, SkillExecutor, SkillFailed

    cfg = MotionConfig(fixed_root=True)
    me = SimpleNamespace(config=cfg)
    assert SkillExecutor._fixed_root_goal(me, 0.0, 0.0, 0.01, 0.0) == (0.0, 0.0)
    with pytest.raises(SkillFailed, match="base is fixed"):
        SkillExecutor._fixed_root_goal(me, 0.0, 0.0, 0.08, 0.0)
    turns = []
    me = SimpleNamespace(config=cfg, _turn_to=turns.append,
                         _state=lambda: {"odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "armLateral": 0.0})
    SkillExecutor._align_by_turning(me, [0.4, 0.3])
    assert turns == [pytest.approx(math.atan2(0.3, 0.4))]
    turns.clear()
    SkillExecutor._align_by_turning(me, [0.5, 0.0])
    assert turns == []


def test_a_fixed_base_is_told_to_the_model_and_navigate_is_not_offered():
    from steward.ego.identity import EgoIdentity
    from steward.world.chat import robot_brief

    fixed = EgoIdentity.create("w:arm", "libero-mounted-panda", skills=("pick", "place"), prediction=True,
                               fixed_base=True)
    assert fixed.to_dict()["fixedBase"] is True
    assert "底座固定在原地" in robot_brief(fixed)
    mobile = EgoIdentity.create("w:bot", "steward-bot", skills=("navigate", "pick"))
    assert "fixedBase" not in mobile.to_dict()
    assert "底座固定在原地" not in robot_brief(mobile)


def test_a_fixed_root_does_not_look_around():
    from types import SimpleNamespace
    from steward.assembly_profile import enabled
    from steward.ego.skills import FIXED_ROOT_LOOK, MotionConfig, SkillExecutor
    from steward.world.chat import robot_brief
    from steward.ego.identity import EgoIdentity

    turns = []
    me = SimpleNamespace(config=MotionConfig(fixed_root=True), _turn_to=turns.append,
                         _state=lambda: {"odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}})
    job = SimpleNamespace(log=[])
    (SkillExecutor._look_sweep if enabled() else SkillExecutor._look_around)(me, job)
    assert turns == [] and job.log == [FIXED_ROOT_LOOK]
    fixed = EgoIdentity.create("w:arm", "libero-mounted-panda", skills=("pick",), fixed_base=True)
    assert "没有环视" in robot_brief(fixed)
