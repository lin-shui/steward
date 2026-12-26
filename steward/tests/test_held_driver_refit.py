"""A held driver's shaft estimate stays centred on its grasp-frame pose."""

from __future__ import annotations

import numpy as np
import pytest


def _held(shift, length=0.16, category="electric_screwdriver"):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    grip = np.asarray(est.gripper_position(), float)
    size = np.array([0.16, 0.035, 0.039]) if category == "electric_screwdriver" else np.array([0.016, 0.016, 0.06])
    t = Track(id="e:1", category_counts={category: 5.0}, pos=grip.copy(), var=np.full(3, 1e-6), yaw=0.0,
              yaw_var=1e-4, size=size, observations=5, first_seen=0.0, last_seen=0.0, existence=1.0)
    # The shaft as last measured before the grasp: `shift` off the track's pose, `length` long.
    mid = grip + np.asarray(shift, float)
    axis = np.array([1.0, 0.0, 0.0]) if category == "electric_screwdriver" else np.array([0.0, 0.0, 1.0])
    t.tool_feature = {"tip": (mid + axis * length / 2).tolist(), "head": (mid - axis * length / 2).tolist(),
                      "axis": axis.tolist(), "lengthM": length, "radiusM": 0.02, "stamp": 0.0,
                      "source": "rgbd_endpoint_width", "polarityObserved": True}
    est.tracks["e:1"] = t
    body = {"odometry": dict(est.odometry), "joints": dict(est.joints)}
    est.mark_held("e:1", since=est.stamp, body=body)
    es = est.to_scene({"odometry": body["odometry"], "joints": body["joints"], "stamp": est.stamp})
    ent = es.find("e:1")
    return (ent.rigid.links[0].geometry["collision"][0]["size"], ent.state_vars["toolFeature"].value,
            np.asarray(ent.pose.value["p"], float))


def test_far_shaft_is_recentred():
    size, feat, centre = _held([0.25, 0.5, 0.1])
    assert max(size) < 0.30 and sorted(size)[1] < 0.10, size
    mid = (np.asarray(feat["tip"]) + np.asarray(feat["head"])) / 2
    assert np.linalg.norm(mid - centre) < 1e-6
    assert feat["source"] == "grasp_relative_recentred_on_held_pose"
    assert abs(feat["lengthM"] - 0.16) < 1e-6


def test_overlong_shaft_is_clipped():
    size, feat, _ = _held([0.0, 0.0, 0.0], length=0.9)
    assert feat["lengthM"] == pytest.approx(1.3 * 0.16)
    assert max(size) < 0.30, size


@pytest.mark.parametrize("shift", [[0.0, 0.0, 0.0], [0.02, -0.02, 0.01]])
def test_a_shaft_on_the_held_pose_is_unchanged(shift):
    size, feature, centre = _held(shift)
    assert feature["tip"] == pytest.approx(centre + shift + [0.08, 0, 0])
    assert feature["source"] == "grasp_relative_plus_encoders"
    assert size == pytest.approx([0.20, 0.04, 0.04] + 2 * np.abs(shift))


def test_a_held_screw_is_left_alone():
    _, feature, centre = _held([0.2, 0.0, 0.0], length=0.06, category="toy_screw")
    assert feature["tip"] == pytest.approx(centre + [0.2, 0, 0.03])
    assert feature["head"] == pytest.approx(centre + [0.2, 0, -0.03])
