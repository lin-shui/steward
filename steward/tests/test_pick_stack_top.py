"""Opt-in, STEWARD_PICK_STACK_TOP_FIX=1: a plain pick of a body something rests
on is refused with the parts on it named (the sim's gripper takes only the top of a stack)."""

from __future__ import annotations

import math

import numpy as np

from steward.assets.generators import steward_bot
from steward.ego.arm import Arm
from steward.ego.esim import Esim
from steward.ego.estimator import EgoEstimator, Track


def _track(eid, category, pos, size, yaw=0.0):
    return Track(id=eid, category_counts={category: 5.0}, pos=np.array(pos, dtype=float),
                 var=np.full(3, 1e-4), yaw=yaw, yaw_var=1e-3, size=np.array(size, dtype=float),
                 observations=10, first_seen=0.0, last_seen=0.0, existence=1.0)


def _scene(with_wheel):
    """The upright car on the table, a wheel put down on its roof."""
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    est.odometry = {"x": 0.0, "y": 1.0, "yaw": -math.pi / 2, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.joints = {"lift": 0.85, "reach": 0.1, "wrist_yaw": 0.0, "wrist_roll": 0.0}
    est.tracks["e:table"] = _track("e:table", "table", [0.0, 0.0, 0.375], [0.8, 0.8, 0.75])
    est.tracks["e:2"] = _track("e:2", "car_body", [0.0, 0.25, 0.784], [0.16, 0.10, 0.068], yaw=math.pi / 2)
    if with_wheel:
        est.tracks["e:23"] = _track("e:23", "car_wheel", [0.01, 0.26, 0.826], [0.05, 0.05, 0.016])
    esim = Esim(steward_bot().to_dict())
    esim.arm = Arm(esim.arm.geometry)
    return esim, est.to_scene()


def test_with_the_flag_a_part_on_the_car_is_named(monkeypatch):
    monkeypatch.setenv("STEWARD_PICK_STACK_TOP_FIX", "1")
    esim, scene = _scene(True)
    r = esim.predict(scene, "pick", {"target": "e:2"})
    assert not r["feasible"]
    assert any("PICK_STACK_TOP_FIX" in i and "e:23" in i for i in r["issues"]), r["issues"]


def test_with_the_flag_a_clear_car_is_still_pickable_as_before(monkeypatch):
    monkeypatch.delenv("STEWARD_PICK_STACK_TOP_FIX", raising=False)
    esim, scene = _scene(False)
    before = esim.predict(scene, "pick", {"target": "e:2"})
    monkeypatch.setenv("STEWARD_PICK_STACK_TOP_FIX", "1")
    esim, scene = _scene(False)
    after = esim.predict(scene, "pick", {"target": "e:2"})
    assert after["feasible"] == before["feasible"]
    assert not any("PICK_STACK_TOP_FIX" in i for i in after["issues"])


def test_without_the_flag_the_stacked_car_is_not_refused_for_it(monkeypatch):
    monkeypatch.delenv("STEWARD_PICK_STACK_TOP_FIX", raising=False)
    esim, scene = _scene(True)
    r = esim.predict(scene, "pick", {"target": "e:2"})
    assert not any("PICK_STACK_TOP_FIX" in i for i in r["issues"])


def test_with_the_flag_a_screw_on_the_part_does_not_block_its_pick(monkeypatch):
    """Re-made views of a screw seated in the wheel hub were called "resting on" the wheel."""
    monkeypatch.setenv("STEWARD_PICK_STACK_TOP_FIX", "1")
    esim, _ = _scene(False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    est.odometry = {"x": 0.0, "y": 1.0, "yaw": -math.pi / 2, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.joints = {"lift": 0.85, "reach": 0.1, "wrist_yaw": 0.0, "wrist_roll": 0.0}
    est.tracks["e:table"] = _track("e:table", "table", [0.0, 0.0, 0.375], [0.8, 0.8, 0.75])
    est.tracks["e:2"] = _track("e:2", "car_body", [0.0, 0.25, 0.784], [0.16, 0.10, 0.068], yaw=math.pi / 2)
    est.tracks["e:93"] = _track("e:93", "toy_screw", [0.03, 0.27, 0.84], [0.02, 0.02, 0.05])
    r = esim.predict(est.to_scene(), "pick", {"target": "e:2"})
    assert not any("PICK_STACK_TOP_FIX" in i for i in r["issues"]), r["issues"]
