"""A link flagged ``"selfMask": false`` is drawn for planning only: it is not part of the robot's visible body."""
from __future__ import annotations

import copy

import numpy as np

from steward.assets.generators import steward_bot
from steward.ego.estimator import EgoEstimator


def _estimator(model: dict) -> EgoEstimator:
    est = EgoEstimator(robot_model=model)
    est.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    return est


def test_a_flagged_link_leaves_the_body_boxes_and_its_points_are_not_the_robot():
    model = steward_bot().to_dict()
    plain = _estimator(copy.deepcopy(model))
    gripper = next(link for link in model["body"]["links"] if link["id"] == "gripper")
    gripper["selfMask"] = False
    flagged = _estimator(model)
    gone = len(plain.body_boxes()) - len(flagged.body_boxes())
    assert gone == len(gripper["geometry"]["visual"]) > 0
    kept = {tuple(np.round(c, 6)) for c, _h, _r in flagged.body_boxes()}
    missing = [c for c, _h, _r in plain.body_boxes() if tuple(np.round(c, 6)) not in kept]
    assert len(missing) == gone
    # before the flag, a point at the centre of one of its boxes was the robot
    probe = np.array([missing[0]])
    assert plain.on_body(probe).all()


def test_an_unflagged_body_is_unchanged():
    model = steward_bot().to_dict()
    a = _estimator(copy.deepcopy(model)).body_boxes()
    b = _estimator(model).body_boxes()
    assert len(a) == len(b)
    for (ca, ha, _), (cb, hb, _) in zip(a, b):
        assert np.allclose(ca, cb) and np.allclose(ha, hb)
