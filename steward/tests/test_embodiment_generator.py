"""The body generator reads a robot's own model: base box about the yaw joint, arm mount, gripper opening and the
planar-arm workspace solved on its kinematics, with the digests of what it read; the same model gives the same
profile."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from steward.ego.grid_arm import GridArm, decode_envelope

TOOL = Path(__file__).resolve().parents[1] / "tools" / "embodiment_from_model.py"

# A mobile base (box 0.6 x 0.4, yaw joint 0.1 m behind its origin), a torso slide, a 6-joint arm whose grasp site
# reaches 0.15-0.45 m beyond its mount (slide), and two prismatic fingers of 0.03 m each.
XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 0">
      <joint name="yaw" type="hinge" axis="0 0 1" pos="-0.1 0 0"/>
      <geom name="base_box" type="box" size="0.3 0.2 0.15" pos="-0.05 0 0.2"/>
      <body name="column" pos="0.1 0 0.35">
        <joint name="torso" type="slide" axis="0 0 1" range="0 0.4"/>
        <geom name="column_col" type="cylinder" size="0.03 0.05"/>
        <camera name="cam" pos="-0.2 0 0.5" xyaxes="0 -1 0 0 0 1"/>
        <body name="mount" pos="0 0 0">
          <joint name="j1" type="hinge" axis="0 0 1" range="-1.5 1.5"/>
          <geom type="box" size="0.02 0.02 0.02" contype="0" conaffinity="0"/>
          <body name="slider">
            <joint name="j2" type="slide" axis="1 0 0" range="0.15 0.45"/>
            <joint name="j3" type="slide" axis="0 0 1" range="-0.3 0.0"/>
            <geom type="box" size="0.02 0.02 0.02" contype="0" conaffinity="0"/>
            <body name="w1">
              <joint name="j4" type="hinge" axis="0 0 1" range="-3.2 3.2"/><geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
              <body name="w2">
                <joint name="j5" type="hinge" axis="1 0 0" range="-3.2 3.2"/><geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
                <body name="w3">
                  <joint name="j6" type="hinge" axis="0 1 0" range="-0.5 0.5"/><geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
                  <site name="tcp" pos="0 0 0"/>
                  <body name="f1"><joint name="fj1" type="slide" axis="0 1 0" range="0 0.03"/>
                    <geom type="box" size="0.005 0.005 0.005" contype="0" conaffinity="0"/></body>
                  <body name="f2"><joint name="fj2" type="slide" axis="0 1 0" range="-0.03 0"/>
                    <geom type="box" size="0.005 0.005 0.005" contype="0" conaffinity="0"/></body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("embodiment_from_model", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


def _spec(gen, tmp_path):
    src = tmp_path / "robot.xml"
    src.write_text(XML)
    return gen.RobotSpec(id="synthetic-robot", display="synthetic", xml=XML, base_body="base", yaw_joint="yaw",
                         torso_joint="torso", arm_joints=["j1", "j2", "j3", "j4", "j5", "j6"], mount_body="mount",
                         tcp_site="tcp", finger_joints=["fj1", "fj2"], home={"torso": 0.1, "j2": 0.3},
                         tool_down=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                         sources=[{"role": "urdf", "path": gen.package_relative(src, tmp_path),
                                   "sha256": gen.sha256(src)}],
                         package={"name": "synthetic", "version": "0"})


def test_base_mount_and_gripper_come_from_the_model(gen, tmp_path):
    spec = _spec(gen, tmp_path)
    m = gen.compile_model(spec.xml)
    d = gen.home_data(m, spec)
    base = gen.base_geometry(m, d, spec)
    assert base["pivot"] == pytest.approx([-0.1, 0.0])
    assert base["footprint"] == pytest.approx([0.6, 0.4]) and base["centre"] == pytest.approx([-0.05, 0.0])
    assert base["height"] == pytest.approx(0.3) and base["groundClearance"] == pytest.approx(0.05)
    mount = gen.arm_mount(m, d, spec, base["pivot"])
    assert mount["tool_offset"] == pytest.approx(0.2) and mount["lateral"] == pytest.approx(0.0)
    assert gen.gripper_opening(m, spec) == pytest.approx(0.06)


def test_the_envelope_is_the_arm_kinematics_and_is_reproducible(gen, tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "YAWS", (0.0,))
    monkeypatch.setattr(gen, "ROLLS", (0.0,))
    spec = _spec(gen, tmp_path)
    a = gen.build_profile(spec, workers=2, step=0.05)
    b = gen.build_profile(spec, workers=2, step=0.05)
    assert gen.dump(a) == gen.dump(b), "same model, same profile"
    assert a["generated"]["sources"][0]["sha256"] == gen.sha256(tmp_path / "robot.xml")
    arm = GridArm(a)
    # Grasp site: mount at x 0.2 ahead of the pivot, slide 0.15-0.45 -> reach 0.15-0.45 (tool_offset 0.2);
    # height: mount at 0.35 + torso 0..0.4 + j3 -0.3..0 -> 0.05..0.75.
    assert arm.reachable(0.4, 0.3) and arm.reachable(0.1, 0.2) and arm.reachable(0.7, 0.4)
    assert not arm.reachable(0.4, 0.5) and not arm.reachable(0.4, 0.1) and not arm.reachable(0.85, 0.3)
    g = arm.geometry
    assert g.reach_min == pytest.approx(0.15, abs=0.051) and g.reach_max == pytest.approx(0.45, abs=0.051)
    assert g.lift_max == pytest.approx(0.75, abs=0.051)


def test_a_profile_from_other_sources_is_not_overwritten(gen, tmp_path):
    profile = {"id": "p", "generated": {"sources": [{"path": "a", "sha256": "1"}]}}
    gen.write_profile(profile, tmp_path, regenerate=False)
    gen.write_profile(profile, tmp_path, regenerate=False)
    changed = {"id": "p", "generated": {"sources": [{"path": "a", "sha256": "2"}]}}
    with pytest.raises(SystemExit):
        gen.write_profile(changed, tmp_path, regenerate=False)
    gen.write_profile(changed, tmp_path, regenerate=True)
    assert json.loads((tmp_path / "p.yaml").read_text())["generated"]["sources"][0]["sha256"] == "2"


def test_sources_are_recorded_relative_to_the_package(gen, tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "YAWS", (0.0,))
    monkeypatch.setattr(gen, "ROLLS", (0.0,))
    (tmp_path / "models" / "robots").mkdir(parents=True)
    src = tmp_path / "models" / "robots" / "arm.xml"
    src.write_text("<mujoco/>")
    assert gen.package_relative(src, tmp_path) == "models/robots/arm.xml"
    with pytest.raises(ValueError):
        gen.package_relative(src, tmp_path / "models" / "other")
    profile = gen.build_profile(_spec(gen, tmp_path), workers=1, step=0.1)
    text = gen.dump(profile)
    assert str(tmp_path) not in text and "root" not in profile["generated"]["package"]


def test_standing_parts_and_travel_pose_come_from_the_model(gen, tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "YAWS", (0.0,))
    monkeypatch.setattr(gen, "ROLLS", (0.0,))
    profile = gen.build_profile(_spec(gen, tmp_path), workers=2, step=0.05)
    standing = {p["geom"]: p for p in profile["base"]["standing"]}
    assert set(standing) == {"base_box", "column_col"}
    # The column (z 0.30-0.40 at torso 0) rides the torso up to 0.4: its box spans both ends.
    assert standing["column_col"]["min"][2] == pytest.approx(0.30) and standing["column_col"]["max"][2] == pytest.approx(0.80)
    assert standing["base_box"]["max"][2] == pytest.approx(0.35)
    travel = profile["arms"][0]["travel"]
    # The grasp site stays inside the footprint (front face x 0.25 = pivot -0.1 + tool_offset 0.2 + reach 0.15).
    assert travel["reach"] == pytest.approx(0.15) and travel["max"][0] <= 0.25 + 1e-6
    arm = GridArm(profile)
    assert travel["lift"] == pytest.approx(arm.min_lift_for(travel["reach"]))


def test_links_and_cameras_follow_the_model_posture(gen, tmp_path, monkeypatch):
    import mujoco

    from steward.assets.generated import generated_body
    from steward.ego.estimator import EgoEstimator

    monkeypatch.setattr(gen, "YAWS", (0.0,))
    monkeypatch.setattr(gen, "ROLLS", (0.0,))
    spec = _spec(gen, tmp_path)
    spec.cameras = [{"id": "head_camera", "model": "cam"}]
    profile = gen.build_profile(spec, workers=2, step=0.05)
    links = {link["body"]: link for link in profile["links"]}
    assert links["base"]["origin"]["p"] == pytest.approx([0.1, 0.0, 0.0]) and links["base"]["joints"] == []
    assert [j["name"] for j in links["slider"]["joints"]] == ["j2", "j3"]
    (cam,) = profile["cameras"]
    assert cam["body"] == "column" and cam["fovy"] == pytest.approx(45.0)
    assert cam["mount"]["p"] == pytest.approx([-0.2, 0.0, 0.5]) and cam["mount"]["q"] == pytest.approx([1, 0, 0, 0], abs=1e-6)

    from steward.scene.schema import Entity
    Entity.from_dict(generated_body(profile))  # the runtime parses the body: every joint needs q and qd
    est = EgoEstimator(robot_model=generated_body(profile))
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    q = {"torso": 0.3, "j1": 0.5, "j2": 0.4, "j3": -0.2, "j4": 1.0, "fj1": 0.02}
    for name, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = v
    mujoco.mj_forward(m, d)
    est.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    est.joints = {"lift": 0.6, "reach": 0.2, "wrist_yaw": 0.0, "wrist_roll": 0.0, **q}
    centres = np.array([c for c, _h, _r in est.body_boxes()])
    pivot = np.array([-0.1, 0.0, 0.0])  # the yaw joint's anchor: Steward's base frame origin
    for g in range(m.ngeom):
        want = d.geom_xpos[g] - pivot
        assert np.min(np.linalg.norm(centres - want, axis=1)) < 1e-4, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    pose = est.camera_pose(camera="head_camera")
    assert pose["p"] == pytest.approx(d.cam_xpos[m.camera("cam").id] - pivot, abs=1e-5)
def test_a_forward_pitch_tips_the_tool_toward_the_front(gen, tmp_path):
    """``wrist_pitch`` > 0 tilts a tool-down grasp site so its approach axis leans to +x (Steward's sign, as the arm
    ports and the Google robot table use): ``asin(m[2, 0]) = pitch`` for ``m = R @ tool_down.T``."""
    import dataclasses
    import math

    td = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    spec = dataclasses.replace(_spec(gen, tmp_path), tool_down=td)
    for pitch in (0.0, 0.3, 0.9):
        R = gen.cell_rotation(spec, 0.0, 0.0, pitch)
        m = R @ np.array(td).T
        assert math.asin(m[2, 0]) == pytest.approx(pitch, abs=1e-12)
        approach = R @ np.array([0.0, 0.0, 1.0])
        assert approach == pytest.approx([math.sin(pitch), 0.0, -math.cos(pitch)], abs=1e-12)
