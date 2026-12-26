"""Opt-in, STEWARD_CAR_ROLL_AXIS_FIX=1: keeps a car body's place roll about its length."""

from __future__ import annotations

import math

import numpy as np
import pytest

from steward.assets.generators import steward_bot
from steward.ego.arm import Arm
from steward.ego.esim import Esim
from steward.ego.estimator import EgoEstimator, Track


def _track(eid, category, pos, size, yaw=0.0):
    return Track(id=eid, category_counts={category: 5.0}, pos=np.array(pos, dtype=float),
                 var=np.full(3, 1e-4), yaw=yaw, yaw_var=1e-3, size=np.array(size, dtype=float),
                 observations=10, first_seen=0.0, last_seen=0.0, existence=1.0)


def _scene(body_yaw, held=True, tip=-math.pi / 2):
    """Robot south of a table facing -y; the car body lies on a side (tip) with its length at body_yaw."""
    model = steward_bot().to_dict()
    est = EgoEstimator(robot_model=model)
    est.odometry = {"x": 0.0, "y": 1.0, "yaw": -math.pi / 2, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.joints = {"lift": 0.85, "reach": 0.1, "wrist_yaw": 0.0, "wrist_roll": 0.0}
    est.tracks["e:table"] = _track("e:table", "table", [0.0, 0.0, 0.375], [0.8, 0.8, 0.75])
    est.tracks["e:body"] = _track("e:body", "car_body", [0.0, 0.25, 0.80], [0.16, 0.10, 0.07], yaw=body_yaw)
    est.tracks["e:body"].tip_roll = tip
    est.tracks["e:body"].tip_roll_source = "observed"
    if held:
        est.held_id = "e:body"
        est.tracks["e:body"].held = True
    esim = Esim(model)
    esim.arm = Arm(esim.arm.geometry)
    return esim, est.to_scene()


@pytest.fixture
def flag(monkeypatch):
    monkeypatch.setenv("STEWARD_CAR_ROLL_AXIS_FIX", "1")


def test_roll_across_the_body_length_is_refused(flag):
    esim, scene = _scene(body_yaw=0.0)  # reach -y, length along x
    r = esim.predict(scene, "place", {"on": "e:table", "roll": math.pi / 2, "alignHoles": False})
    assert not r["feasible"]
    assert any("CAR_ROLL_AXIS_FIX" in i and "nose" in i for i in r["issues"])


def test_roll_along_the_body_length_reports_where_the_roof_ends(flag):
    esim, scene = _scene(body_yaw=math.pi / 2)  # length along the reach
    ups = {}
    for roll in (math.pi / 2, -math.pi / 2):
        r = esim.predict(scene, "place", {"on": "e:table", "roll": roll, "alignHoles": False})
        assert r["feasible"], r["issues"]
        note = next(i for i in r["issues"] if "CAR_ROLL_AXIS_FIX" in i)
        ups[roll] = float(note.split("+z ends ")[1].split()[0])
    assert sorted(round(u) for u in ups.values()) == [-1, 1]


def test_without_the_flag_the_cross_roll_is_still_accepted(monkeypatch):
    monkeypatch.delenv("STEWARD_CAR_ROLL_AXIS_FIX", raising=False)
    esim, scene = _scene(body_yaw=0.0)
    r = esim.predict(scene, "place", {"on": "e:table", "roll": math.pi / 2, "alignHoles": False})
    assert r["feasible"], r["issues"]


def test_keep_upright_skips_the_auto_tip(flag):
    esim, scene = _scene(body_yaw=math.pi / 2, tip=0.0)
    auto = esim.predict(scene, "place", {"on": "e:table", "alignHoles": False})
    assert abs(abs(auto["plan"].get("wristRoll", 0.0)) - math.pi / 2) <= 0.2
    kept = esim.predict(scene, "place", {"on": "e:table", "alignHoles": False, "keepUpright": True})
    assert kept["feasible"], kept["issues"]
    assert "wristRoll" not in kept["plan"]


def test_pick_prefers_a_dock_along_the_body_length(flag):
    esim, scene = _scene(body_yaw=0.0, held=False, tip=math.pi / 2)
    r = esim.predict(scene, "pick", {"target": "e:body"})
    assert r["feasible"], r["issues"]
    assert abs(math.cos(r["plan"]["yaw"])) >= math.cos(math.radians(30.0))
