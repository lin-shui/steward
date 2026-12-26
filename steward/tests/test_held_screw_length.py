"""A measured screw longer than the catalogue screw keeps its length in the gripper."""

from __future__ import annotations

import numpy as np
import pytest


def _held_screw(height: float = 0.065):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    grip = est.gripper_position()
    est.tracks["e:1"] = Track(id="e:1", category_counts={"toy_screw": 5.0}, pos=np.array(grip, float),
                              var=np.full(3, 1e-6), yaw=0.0, yaw_var=1e-4,
                              size=np.array([0.05, 0.05, height], float), observations=5, first_seen=0.0,
                              last_seen=0.0, existence=1.0)
    body = {"odometry": dict(est.odometry), "joints": dict(est.joints)}
    est.mark_held("e:1", since=est.stamp, body=body)
    es = est.to_scene({"odometry": body["odometry"], "joints": body["joints"], "stamp": est.stamp})
    ent = es.find("e:1")
    return ent.rigid.links[0].geometry["collision"][0]["size"], ent.state_vars["toolFeature"].value


def test_a_held_board_screw_keeps_its_measured_length():
    size, feature = _held_screw()
    assert feature["lengthM"] == pytest.approx(0.065)
    assert size[2] == pytest.approx(0.065 + 2 * feature["radiusM"])


def test_a_wide_view_of_a_short_screw_does_not_extend_the_shaft():
    _, feature = _held_screw(0.025)
    assert feature["lengthM"] == pytest.approx(0.022)


def test_a_head_down_screw_retains_its_direction_after_two_observations():
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track
    from steward.math3d import quat_from_axis_angle

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    screw = Track(id="e:1", category_counts={"toy_screw": 5.0}, pos=np.zeros(3),
                  var=np.full(3, 1e-6), yaw=0.0, yaw_var=1e-4, size=np.array([0.02, 0.02, 0.066]),
                  observations=5, first_seen=0.0, last_seen=0.0, existence=1.0)
    inverted = quat_from_axis_angle([1, 0, 0], np.pi)
    est._adopt_tip_roll(screw, inverted)
    assert screw.tip_roll == 0.0
    est._adopt_tip_roll(screw, inverted)
    assert screw.tip_roll == pytest.approx(np.pi)
