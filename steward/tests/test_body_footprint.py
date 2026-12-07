"""A robot port can declare the base it really has (footprint and the pivot it turns about); the Ego Runtime's
ESim then plans docking, turns, paths and collision checks with that base. Without a declaration nothing changes."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from steward.assets.generators import steward_bot
from steward.ego.bodies import declared_base, prepare_body, robot_model, with_base_footprint
from steward.ego.esim import Esim
from steward.ego.estimator import EgoEstimator
from steward.ego.planner import Box2D, escape_prefix

# PandaOmron in RoboCasa, in its mobilebase0_base frame: 0.73 x 0.50 m wheeled base centred 0.185 m behind the
# origin, yaw pivot 0.21 m behind it (odometry is reported at the pivot).
OMRON = {"footprint": [0.73, 0.50], "centre": [-0.185, 0.0], "pivot": [-0.21, 0.0]}


def _base_box(model: dict) -> dict:
    return next(link for link in model["body"]["links"] if link["id"] == "base")["geometry"]["collision"][0]


@pytest.mark.parametrize("body", ["steward-bot", "cobot-magic"])
def test_registered_bodies_keep_their_footprint(body):
    model = robot_model(body)
    esim = Esim(model, arm=prepare_body(body).arm)
    box = _base_box(model)
    assert (esim.foot_dx, esim.foot_dy) == (0.0, 0.0)
    assert esim.half_x == box["size"][0] / 2 and esim.half_y == box["size"][1] / 2
    assert esim.front == esim.half_x
    assert esim.radius == math.hypot(esim.half_x, esim.half_y)
    assert prepare_body(body).model == model
    assert prepare_body(body, base_footprint=declared_base({"robotId": "r", "embodiment": body})).model == model


def test_declared_base_is_validated():
    assert declared_base(None) is None
    assert declared_base({"robotId": "robot-1", "embodiment": "steward-bot"}) is None
    assert declared_base({"base": {"footprint": [0.6, 0.4]}}) == {"footprint": [0.6, 0.4], "centre": [0.0, 0.0],
                                                                  "pivot": [0.0, 0.0]}
    got = declared_base({"base": {**OMRON, "height": 0.3, "groundClearance": 0.01}})
    assert got["centre"] == [-0.185, 0.0] and got["pivot"] == [-0.21, 0.0] and got["height"] == 0.3
    for bad in ({"centre": [0, 0]}, {"footprint": [0.5]}, {"footprint": [0.5, -0.1]}, {"footprint": [0.5, float("nan")]},
                {"footprint": [0.5, 0.4], "pivot": "back"}, {"footprint": [0.5, 0.4], "height": 0}, "box"):
        with pytest.raises(ValueError):
            declared_base({"base": bad})


def test_declared_footprint_replaces_the_base_collision_box_in_the_odometry_frame():
    model = robot_model("steward-bot")
    before = copy.deepcopy(model)
    out = with_base_footprint(model, declared_base({"base": OMRON}))
    assert model == before, "the body's own model is not modified"
    box = _base_box(out)
    old = _base_box(model)
    assert box["size"] == pytest.approx([0.73, 0.50, old["size"][2]])
    assert box["pose"]["p"] == pytest.approx([0.025, 0.0, old["pose"]["p"][2]])
    assert box.get("rgba") == old.get("rgba")
    base = next(link for link in out["body"]["links"] if link["id"] == "base")
    assert base["geometry"]["visual"] == next(link for link in model["body"]["links"]
                                              if link["id"] == "base")["geometry"]["visual"]
    esim = Esim(out)
    assert (esim.half_x, esim.half_y) == pytest.approx((0.365, 0.25))
    assert (esim.foot_dx, esim.foot_dy) == pytest.approx((0.025, 0.0))
    assert esim.front == pytest.approx(0.39)
    assert esim.radius == pytest.approx(math.hypot(0.39, 0.25))
    assert esim.ground_clearance == pytest.approx(Esim(model).ground_clearance)


def test_a_base_without_a_box_gets_the_declared_height_and_clearance():
    model = robot_model("steward-bot")
    _base_box(model).update({"shape": "cylinder", "size": [0.3, 0.3]})
    out = with_base_footprint(model, declared_base({"base": {"footprint": [0.6, 0.4], "height": 0.2,
                                                             "groundClearance": 0.05}}))
    box = _base_box(out)
    assert box["shape"] == "box" and box["size"] == pytest.approx([0.6, 0.4, 0.2])
    assert box["pose"]["p"] == pytest.approx([0.0, 0.0, 0.15])


def test_collision_checks_place_the_footprint_ahead_of_the_pivot():
    default = Esim(robot_model("steward-bot"))
    omron = Esim(with_base_footprint(robot_model("steward-bot"), declared_base({"base": OMRON})))
    # A counter whose face is 0.33 m ahead of the pivot: clear of steward-bot's 0.25 m front, not of the Omron's 0.39 m.
    for yaw in (0.0, math.pi / 2, -2.0):
        c, s = math.cos(yaw), math.sin(yaw)
        counter = Box2D("counter", 0.33 * c + 0.3 * c, 0.33 * s + 0.3 * s, yaw, 0.3, 1.0)
        assert default._footprint_blocked([counter], (0.0, 0.0), yaw) is None
        assert omron._footprint_blocked([counter], (0.0, 0.0), yaw) == "counter"
    # Behind the pivot the Omron base reaches 0.34 m (0.365 - 0.025): a wall 0.36 m behind stays clear.
    wall = Box2D("wall", -0.36 - 0.05, 0.0, 0.0, 0.05, 1.0)
    assert omron._footprint_blocked([wall], (0.0, 0.0), 0.0) is None
    assert Esim(with_base_footprint(robot_model("steward-bot"),
                                    declared_base({"base": {"footprint": [0.73, 0.50]}})))._footprint_blocked(
        [wall], (0.0, 0.0), 0.0) == "wall"


def test_escape_prefix_moves_the_offset_footprint():
    # The base overlaps a counter ahead by 2 cm only when its footprint sits 0.1 m ahead of the pivot.
    counter = Box2D("counter", 0.6, 0.0, 0.0, 0.1, 1.0)
    kw = dict(turn_radius=0.3, margin=0.05, max_distance=0.5)
    centred = escape_prefix([counter], (0.0, 0.0), 0.0, (0.42, 0.2), **kw)
    ahead = escape_prefix([counter], (0.0, 0.0), 0.0, (0.42, 0.2), offset=(0.1, 0.0), **kw)
    assert centred is not None and ahead is not None
    assert centred == escape_prefix([counter], (0.0, 0.0), 0.0, (0.42, 0.2), offset=(0.0, 0.0), **kw)
    assert ahead[0] < 0.0
    assert escape_prefix([counter], (0.0, 0.0), 0.0, (0.42, 0.2), offset=(0.2, 0.0), **kw) is None, \
        "an overlap deeper than the shallow bound is not escaped"


def _counter_with_cup():
    """A counter whose front faces the robot (+x room side) and a cup 0.15 m behind that front."""
    from test_esim_drawer_place import _track

    model = steward_bot().to_dict()
    est = EgoEstimator(robot_model=model)
    est.odometry = {"x": 1.6, "y": 0.0, "yaw": math.pi, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.joints = {"lift": 0.85, "reach": 0.15, "wrist_yaw": 0.0, "wrist_roll": 0.0}
    _track(est, "e:wall", "wall", [3.5, 0.0, 1.2], [0.2, 6.0, 2.4])
    _track(est, "e:2", "counter", [-0.3, 0.0, 0.45], [0.6, 2.0, 0.9])
    _track(est, "e:3", "cup", [-0.15, 0.0, 0.95], [0.08, 0.08, 0.10])
    return est.to_scene()


def _dock(receipt: dict) -> np.ndarray:
    plan = receipt["plan"]
    return np.asarray(plan["dock"][:2], float)


def test_pick_docks_farther_out_with_the_declared_longer_base():
    es = _counter_with_cup()
    near = Esim(robot_model("steward-bot")).predict(es, "pick", {"target": "e:3"})
    far = Esim(with_base_footprint(robot_model("steward-bot"), declared_base({"base": OMRON}))).predict(
        es, "pick", {"target": "e:3"})
    assert near["feasible"] and far["feasible"], (near.get("issues"), far.get("issues"))
    # The standoff is measured from the base's front face: 0.39 m ahead of the pivot instead of 0.25 m.
    gap_near = float(_dock(near)[0]) - 0.0
    gap_far = float(_dock(far)[0]) - 0.0
    assert gap_far == pytest.approx(gap_near + 0.14, abs=0.02)
    assert gap_far - 0.39 >= Esim(robot_model("steward-bot")).config.dock_gap - 1e-6, "the front face stays off the counter"
