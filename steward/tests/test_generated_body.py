"""A generated profile becomes a registered body: its entity carries the robot's base box, arm mount, arm limits and
jaw opening, and the Ego Runtime plans it with its tabulated arm."""
from __future__ import annotations

import json
import os

import pytest

from steward.assets.generated import generated_body, generated_profiles, load_profile
from steward.ego.esim import Esim
from steward.ego.grid_arm import GridArm

from test_body_footprint import _counter_with_cup
from test_grid_arm import floor_hole, grid_profile


def _joint(entity, jid):
    return next(j for j in entity["body"]["joints"] if j["id"] == jid)


def test_generated_body_takes_the_profile_geometry():
    entity = generated_body(grid_profile(floor_hole, tool_offset=0.30, lateral=0.05, opening=0.08))
    assert entity["asset"]["id"] == "synthetic-grid" and entity["category"]["value"] == "synthetic-grid"
    base = next(l for l in entity["body"]["links"] if l["id"] == "base")
    box = base["geometry"]["collision"][0]
    assert box["size"] == pytest.approx([0.73, 0.5, 0.38])
    assert box["pose"]["p"] == pytest.approx([0.025, 0.0, 0.19])
    lift = _joint(entity, "lift")
    assert lift["limits"]["value"]["lo"] == pytest.approx(0.30) and lift["limits"]["value"]["hi"] == pytest.approx(1.30)
    reach = _joint(entity, "reach")
    assert (reach["limits"]["value"]["lo"], reach["limits"]["value"]["hi"]) == pytest.approx((0.05, 0.70))
    esim = Esim(entity, arm=GridArm(grid_profile(floor_hole, tool_offset=0.30, lateral=0.05)))
    assert esim.front == pytest.approx(0.025 + 0.365) and esim.tool_offset == pytest.approx(0.30)


def test_generated_body_slide_arm_matches_the_profile():
    from steward.ego.arm import slide_arm

    entity = generated_body(grid_profile(floor_hole, tool_offset=0.30, lateral=0.05, opening=0.08))
    g = slide_arm(entity, (0.05, 0.7), (0.3, 1.3), 3.1, 3.1).geometry
    assert g.tool_offset == pytest.approx(0.30) and g.jaw_opening == pytest.approx(0.08)
    lift = _joint(entity, "lift")
    assert lift["origin"]["value"]["p"][1] == pytest.approx(0.05)


def test_profiles_are_loaded_and_checked(tmp_path):
    good = grid_profile(floor_hole)
    (tmp_path / "synthetic-grid.yaml").write_text(json.dumps(good))
    assert set(generated_profiles(tmp_path)) == {"synthetic-grid"}
    (tmp_path / "other-name.yaml").write_text(json.dumps(good))
    with pytest.raises(ValueError, match="named after"):
        generated_profiles(tmp_path)
    bad = {**good, "generated": {"sources": []}}
    (tmp_path / "x.yaml").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="no source files"):
        load_profile(tmp_path / "x.yaml")


def test_a_registered_generated_body_prepares_with_its_grid_arm(monkeypatch):
    import steward.ego.bodies as bodies
    import steward.embodiments as emb

    profile = grid_profile(floor_hole, speed=0.22)
    monkeypatch.setitem(emb.EMBODIMENTS, "synthetic-grid", {"label": "s", "description": "s", "profile": "x",
                                                            "ego": "ego", "runs_mission": False, "skills": True,
                                                            "generated": True})
    monkeypatch.setattr(emb, "generated_profile", lambda b: profile if b == "synthetic-grid" else None)
    monkeypatch.setattr(bodies, "generated_profile", lambda b: profile if b == "synthetic-grid" else None)
    setup = bodies.prepare_body("synthetic-grid")
    assert isinstance(setup.arm, GridArm)
    assert setup.arm.reachable(setup.config.motion.stow_lift, setup.config.motion.retract_reach)
    assert setup.config.motion.reach_max <= setup.arm.geometry.reach_max
    assert emb.robot_entity("synthetic-grid")["asset"]["id"] == "synthetic-grid"


def test_builtin_bodies_are_unchanged_by_registration():
    import steward.embodiments as emb

    for body in ("steward-bot", "agilex-usd", "cobot-magic"):
        assert not emb.EMBODIMENTS[body].get("generated") and emb.generated_profile(body) is None


def test_committed_profiles_record_no_host_path():
    for profile in generated_profiles().values():
        text = json.dumps(profile)
        for source in profile["generated"]["sources"]:
            assert not source["path"].startswith("/"), source["path"]
        # A package root is never recorded as a host path; RoboTwin names the CLI flag its source paths are relative to.
        root = profile["generated"]["package"].get("root")
        assert root is None or not os.path.isabs(root), root
        assert "/home/" not in text and "/data/" not in text


def _registered(monkeypatch, profile):
    import steward.ego.bodies as bodies
    import steward.embodiments as emb

    monkeypatch.setitem(emb.EMBODIMENTS, "synthetic-grid", {"label": "s", "description": "s", "profile": "x",
                                                            "ego": "ego", "runs_mission": False, "skills": True,
                                                            "generated": True})
    monkeypatch.setattr(emb, "generated_profile", lambda b: profile if b == "synthetic-grid" else None)
    monkeypatch.setattr(bodies, "generated_profile", lambda b: profile if b == "synthetic-grid" else None)
    return bodies.prepare_body("synthetic-grid")


def test_body_settings_come_from_the_table_and_the_standing_parts(monkeypatch):
    from steward.ego.esim import EsimConfig
    from steward.ego.planner import floor_obstacles
    from steward.ego.skills import MotionConfig

    profile = grid_profile(floor_hole, speed=0.22)
    profile["base"]["standing"] = [{"geom": "base", "min": [-0.55, -0.25, 0.0], "max": [0.15, 0.25, 0.70]},
                                   {"geom": "mount", "min": [0.0, -0.1, 0.77], "max": [0.1, 0.1, 1.02]}]
    profile["arms"][0]["travel"] = {"lift": 0.9, "reach": 0.3, "min": [0.0, -0.1, 0.9], "max": [0.1, 0.1, 1.1]}
    setup = _registered(monkeypatch, profile)
    motion, esim = setup.config.motion, setup.config.esim
    # Reach: the table's, not the kitchen slide's stop.
    assert motion.reach_max == pytest.approx(setup.arm.geometry.reach_max)
    # Travel pose: the generator's cell.
    assert (motion.stow_lift, motion.retract_reach) == (0.9, 0.3)
    # Floor obstacles: everything below the arm's travel top (1.10) and the clearance blocks the base.
    assert esim.floor_obstacle_height == pytest.approx(1.10 + EsimConfig().standing_clearance)
    es = _counter_with_cup()
    tall = {b.id for b in floor_obstacles(es, set(), floor_obstacle_height=esim.floor_obstacle_height)}
    assert "e:3" in tall and "e:3" not in {b.id for b in floor_obstacles(es, set())}
    # Task tunings are not body facts: the drawer-handle settings stay the defaults.
    assert motion.handle_lift_floor == MotionConfig().handle_lift_floor
    assert motion.tool_down_reach_mid == MotionConfig().tool_down_reach_mid


def test_a_profile_without_standing_parts_keeps_the_defaults(monkeypatch):
    from steward.ego.esim import EsimConfig

    setup = _registered(monkeypatch, grid_profile(floor_hole, speed=0.22))
    assert setup.config.esim.floor_obstacle_height == EsimConfig().floor_obstacle_height
    assert setup.arm.reachable(setup.config.motion.stow_lift, setup.config.motion.retract_reach)


def test_reach_limits_come_from_the_table(monkeypatch):
    setup = _registered(monkeypatch, grid_profile(floor_hole, speed=0.22))
    motion, g = setup.config.motion, setup.arm.geometry
    # The shortest and longest reach are the arm's own, not the kitchen slide's stops.
    assert motion.reach_min == pytest.approx(g.reach_min)
    assert motion.reach_max == pytest.approx(g.reach_max)


def test_model_links_follow_the_reported_encoders_and_carry_the_camera():
    """A profile with ``links`` (a URDF-like chain: a pan joint, a tilt joint whose axis and anchor sit in the child
    frame, a fixed camera link) hangs the model's bodies on the real joint names; the camera keeps the model's image
    size and follows the encoders."""
    import math

    import numpy as np

    from steward.ego.estimator import EgoEstimator

    profile = grid_profile(floor_hole)
    s = math.sqrt(0.5)
    profile["arms"][0]["home"] = {"pan": 0.0, "tilt": 0.3}
    profile["links"] = [
        {"body": "root", "parent": None, "origin": {"p": [0.21, 0.0, 0.08], "q": [1, 0, 0, 0]}, "joints": [],
         "boxes": [{"geom": "root.obj", "p": [0.0, 0.0, 0.5], "q": [1, 0, 0, 0], "size": [0.4, 0.3, 1.0]}]},
        {"body": "head", "parent": "root", "origin": {"p": [0.0, 0.0, 1.2], "q": [1, 0, 0, 0]},
         "joints": [{"name": "pan", "type": "revolute", "axis": [0, 0, 1], "anchor": [0, 0, 0], "limits": [-3, 3]}],
         "boxes": [{"geom": "head.obj", "p": [0.1, 0.0, 0.0], "q": [1, 0, 0, 0], "size": [0.2, 0.1, 0.1]}]},
        {"body": "tilt", "parent": "head", "origin": {"p": [0.1, 0.0, 0.1], "q": [s, s, 0, 0]},
         "joints": [{"name": "tilt", "type": "revolute", "axis": [0, 0, -1], "anchor": [0, 0, 0], "limits": [-1, 1]}],
         "boxes": []},
        {"body": "camera", "parent": "tilt", "origin": {"p": [0.05, 0.0, 0.0], "q": [s, -s, 0, 0]}, "joints": [],
         "boxes": []},
    ]
    profile["cameras"] = [{"id": "head_camera", "model": "overhead_camera", "body": "camera",
                           "mount": {"p": [0.0, 0.0, 0.0], "q": [1, 0, 0, 0]}, "fovy": 62.0, "width": 640, "height": 512}]
    entity = generated_body(profile)
    links = {l["id"]: l for l in entity["body"]["links"]}
    assert {"model/root", "model/head", "model/tilt", "model/camera"} <= set(links)
    assert _joint(entity, "pan")["child"] == "model/head" and _joint(entity, "tilt")["q"]["value"] == [0.3]
    # every joint carries a velocity: the runtime parses the body (scene schema Joint) with it
    assert all("qd" in j for j in entity["body"]["joints"])
    assert links["head"]["geometry"]["visual"] == [] and links["head"]["sensors"] == []
    (cam,) = links["model/camera"]["sensors"]
    assert (cam["intrinsics"]["width"], cam["intrinsics"]["height"], cam["intrinsics"]["fovy"]) == (640, 512, 62.0)

    est = EgoEstimator(robot_model=entity)
    est.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    for pan, tilt in ((0.0, 0.0), (0.5, 0.4)):
        est.joints = {"pan": pan, "tilt": tilt}
        pose = est.camera_pose(camera="head_camera")
        # head turns about z by pan; the tilt frame (x forward, z left after the origin's quarter turn) pitches the
        # camera down by tilt about the head's y axis; the camera link turns back to x forward, z up
        c, sn = math.cos(pan), math.sin(pan)
        tilt_at = np.array([0.21, 0.0, 1.28 + 0.1]) + np.array([0.1 * c, 0.1 * sn, 0.0])
        forward = np.array([c * math.cos(tilt), sn * math.cos(tilt), -math.sin(tilt)])
        assert pose["p"] == pytest.approx(tilt_at + 0.05 * forward, abs=1e-6)
        from steward.ego.estimator import matrix_from_quat

        assert matrix_from_quat(pose["q"])[:, 0] == pytest.approx(forward, abs=1e-6)
        centres = [tuple(np.round(b[0], 6)) for b in est.body_boxes()]
        head_box = (round(0.21 + 0.1 * c, 6), round(0.1 * sn, 6), round(1.28, 6))
        assert head_box in centres


def test_a_fixed_roots_bodies_and_camera_do_not_turn_with_the_turret_heading():
    """On a fixed root (``base.fixedRoot``) the planar base heading is only the arm's plane: the model's own bodies
    and the camera they carry hang from the root's own frame (``yawLocked``), so they stay still while the heading
    turns; the planar stand-ins (the gripper Steward plans with) still follow it, outside the self-mask. A moving root
    keeps them turning."""
    import numpy as np

    from steward.ego.estimator import EgoEstimator

    def profile_with(fixed):
        profile = grid_profile(floor_hole)
        profile["base"]["fixedRoot"] = fixed
        profile["links"] = [
            {"body": "root", "parent": None, "origin": {"p": [0.21, 0.0, 0.08], "q": [1, 0, 0, 0]}, "joints": [],
             "boxes": [{"geom": "root.obj", "p": [0.3, 0.0, 0.5], "q": [1, 0, 0, 0], "size": [0.4, 0.3, 1.0]}]},
            {"body": "camera", "parent": "root", "origin": {"p": [0.1, 0.0, 1.2], "q": [1, 0, 0, 0]}, "joints": [],
             "boxes": []},
        ]
        profile["cameras"] = [{"id": "head_camera", "model": "cam", "body": "camera",
                               "mount": {"p": [0.0, 0.0, 0.0], "q": [1, 0, 0, 0]}, "fovy": 50.0}]
        return profile

    for fixed in (True, False):
        entity = generated_body(profile_with(fixed))
        assert _joint(entity, "model/root/mount").get("yawLocked", False) is fixed
        est = EgoEstimator(robot_model=entity)
        est.joints = {}
        seen = {}
        for yaw in (0.0, 0.7):
            est.odometry = {"x": 0.0, "y": 0.0, "yaw": yaw}
            seen[yaw] = (est.camera_pose(camera="head_camera"), np.array([c for c, _h, _r in est.body_boxes()]),
                         np.asarray(est.gripper_position(None), float))
        cam0, cam1 = seen[0.0][0], seen[0.7][0]
        root_box = np.array([0.51, 0.0, 0.58])
        has_root = [np.min(np.linalg.norm(seen[y][1] - root_box, axis=1)) < 1e-9 for y in (0.0, 0.7)]
        if fixed:
            assert cam1["p"] == pytest.approx(cam0["p"], abs=1e-9) and cam1["q"] == pytest.approx(cam0["q"], abs=1e-9)
            assert has_root == [True, True]
            moved = np.linalg.norm(seen[0.7][1] - seen[0.0][1], axis=1) > 1e-9
            assert not moved.any()
            assert np.linalg.norm(seen[0.7][2] - seen[0.0][2]) > 1e-6
        else:
            assert cam1["p"] != pytest.approx(cam0["p"], abs=1e-6)
            assert has_root == [True, False]


def test_a_generated_body_takes_its_near_camera_range_from_its_camera_and_arm(monkeypatch):
    import numpy as np

    from steward.ego.runtime import EgoRuntime, RuntimeConfig

    setup = _registered(monkeypatch, grid_profile(floor_hole, speed=0.22))
    # The kitchen robot keeps its range; a generated body leaves it to the runtime.
    assert RuntimeConfig().near_range_m == 1.5 and setup.config.near_range_m is None

    class _Estimator:
        def camera_pose(self, odometry=None, camera=None):
            return {"p": [0.1, 0.0, 1.2], "q": [1.0, 0.0, 0.0, 0.0]}

    rt = EgoRuntime.__new__(EgoRuntime)
    rt.arm, rt.estimator = setup.arm, _Estimator()
    g = setup.arm.geometry
    want = float(np.linalg.norm(np.array([g.tool_offset + g.reach_max, g.lateral, g.lift_min]) - [0.1, 0.0, 1.2]))
    assert rt._body_near_range() == pytest.approx(want)
