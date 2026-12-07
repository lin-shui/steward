"""A generated body with the robot's real bodies keeps the kitchen robot's planar chain for planning only: its
stand-in drawings (wrist, hand, gripper at the grasp point) leave the self-mask, so an object just under the grasp
point is not taken for the robot, while the real bodies still mask the robot."""
from __future__ import annotations

import numpy as np

from steward.assets.generated import generated_body
from steward.ego.estimator import EgoEstimator

from test_grid_arm import floor_hole, grid_profile


def _with_real_links(profile: dict) -> dict:
    profile["links"] = [
        {"body": "root", "parent": None, "origin": {"p": [0.0, 0.0, 0.0], "q": [1, 0, 0, 0]}, "joints": [],
         "boxes": [{"geom": "root.obj", "p": [0.0, 0.0, 0.4], "q": [1, 0, 0, 0], "size": [0.3, 0.3, 0.8]}]},
    ]
    profile["cameras"] = [{"id": "head_camera", "model": "overhead_camera", "body": "root",
                           "mount": {"p": [0.0, 0.0, 1.0], "q": [1, 0, 0, 0]}, "fovy": 62.0}]
    return profile


def test_stand_in_links_are_flagged_and_real_links_are_not():
    entity = generated_body(_with_real_links(grid_profile(floor_hole)))
    links = {link["id"]: link for link in entity["body"]["links"]}
    assert links["model/root"].get("selfMask", True) is True
    for lid in ("wrist", "hand", "gripper"):
        if lid in links:
            assert links[lid]["selfMask"] is False
    # the gripper keeps its drawing for planning (jaw opening) and its grasp point
    assert links["gripper"]["geometry"]["visual"]


def test_points_at_the_stand_in_drawings_are_not_the_robot_but_the_real_body_is():
    import copy

    entity = generated_body(_with_real_links(grid_profile(floor_hole)))
    plain = copy.deepcopy(entity)
    for link in plain["body"]["links"]:
        link.pop("selfMask", None)
    est, old = EgoEstimator(robot_model=entity), EgoEstimator(robot_model=plain)
    for e in (est, old):
        e.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    kept = {tuple(np.round(c, 6)) for c, _h, _r in est.body_boxes()}
    stand_ins = np.array([c for c, _h, _r in old.body_boxes() if tuple(np.round(c, 6)) not in kept])
    # away from the real root box (0.3 x 0.3 x 0.8 at the origin) and its margin
    away = stand_ins[(np.abs(stand_ins[:, 0]) > 0.2) | (np.abs(stand_ins[:, 1]) > 0.2) | (stand_ins[:, 2] > 0.85)]
    assert len(away) > 0
    assert old.on_body(away).all()
    assert not est.on_body(away).any()
    assert est.on_body(np.array([[0.0, 0.0, 0.4]])).all()


def test_a_body_without_real_links_keeps_its_drawings_in_the_mask():
    entity = generated_body(grid_profile(floor_hole))
    assert not any(link.get("selfMask") is False for link in entity["body"]["links"])
