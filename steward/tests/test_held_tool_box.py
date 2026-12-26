"""Held tools use a collision box in their own heading frame."""

from __future__ import annotations

import math

import numpy as np
import pytest


def _held_driver(yaw: float):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track
    from steward.math3d import yaw_from_quat

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    grip = est.gripper_position()
    est.tracks["e:1"] = Track(id="e:1", category_counts={"electric_screwdriver": 5.0}, pos=np.array(grip, float),
                              var=np.full(3, 1e-6), yaw=yaw, yaw_var=1e-4,
                              size=np.array([0.16, 0.035, 0.039], float), observations=5, first_seen=0.0,
                              last_seen=0.0, existence=1.0)
    body = {"odometry": dict(est.odometry), "joints": dict(est.joints)}
    est.mark_held("e:1", since=est.stamp, body=body)
    es = est.to_scene({"odometry": body["odometry"], "joints": body["joints"], "stamp": est.stamp})
    ent = es.find("e:1")
    size = ent.rigid.links[0].geometry["collision"][0]["size"]
    return size, yaw_from_quat(ent.pose.value["q"]), "toolFeature" in ent.state_vars


def _long_world_heading(size, yaw):
    """World heading of the long side of a Box2D (yaw, sx, sy), modulo pi."""
    h = yaw if size[0] >= size[1] else yaw + math.pi / 2
    return math.atan2(math.sin(2 * h), math.cos(2 * h)) / 2


@pytest.mark.parametrize("yaw", [math.pi / 2, -math.pi / 2, math.pi / 4])
def test_held_driver_box_keeps_its_shaft_along_its_heading(yaw):
    size, heading, has_feature = _held_driver(yaw)
    assert has_feature
    assert size[0] > 0.15 and size[1] < 0.1, size
    shaft = _long_world_heading(size, heading)
    assert abs(math.sin(shaft - yaw)) < 0.05


def test_a_driver_held_along_world_x_retains_its_length_and_diameter():
    size, _, _ = _held_driver(0.0)
    assert size == pytest.approx([0.20, 0.04, 0.04])
