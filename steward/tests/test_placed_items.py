"""Opt-in items the robot put down survive the chores layout rules."""
import numpy as np
import pytest

from steward.assets.generators import steward_bot
from steward.ego.estimator import EgoEstimator, Track

FLAG = "STEWARD_PLACED_ITEMS_FIX"


def _track(tid, category, pos, size, yaw=0.0, observations=20):
    return Track(id=tid, category_counts={category: 5.0}, pos=np.array(pos, float), var=np.full(3, 1e-4), yaw=yaw,
                 yaw_var=1e-3, size=np.array(size, float), observations=observations, first_seen=0.0, last_seen=0.0)


def _estimator(*tracks):
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    est.tracks = {t.id: t for t in tracks}
    est.odometry = {"x": -1.4, "y": 0.6, "yaw": 3.14}
    return est


def _swapped_sideboard():
    """The sideboard against the west wall, its drawer pulled out, and the pill bottle the robot just
    put into that drawer (it started in the cabinet drawer)."""
    sideboard = _track("e:21", "sideboard", [-2.756, 0.596, 0.435], [0.5, 1.41, 0.84], observations=40)
    drawer = _track("e:20", "drawer", [-2.42, 0.598, 0.706], [0.44, 0.56, 0.2])
    table = _track("e:9", "table", [0.6, -0.9, 0.38], [1.2, 0.8, 0.74])
    bottle = _track("e:92", "pill_bottle", [-2.30, 0.67, 0.66], [0.04, 0.03, 0.085])
    return _estimator(sideboard, drawer, table, bottle), bottle


def test_a_bottle_put_in_the_sideboard_drawer_is_kept(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    est, bottle = _swapped_sideboard()
    est.release_at(bottle.id, [-2.30, 0.67])
    est._drop_contents_on_the_wrong_piece()
    assert bottle.id not in est.tracks  # the start-layout rule: a bottle at the sideboard is a smear

    monkeypatch.setenv(FLAG, "1")
    est, bottle = _swapped_sideboard()
    est._drop_contents_on_the_wrong_piece()
    assert bottle.id not in est.tracks  # not put there by the robot: the rule still applies
    est, bottle = _swapped_sideboard()
    est.release_at(bottle.id, [-2.30, 0.67])
    est._drop_contents_on_the_wrong_piece()
    assert bottle.id in est.tracks


def test_a_placed_item_can_still_be_seen_through_or_merged(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    est, bottle = _swapped_sideboard()
    est.release_at(bottle.id, [-2.30, 0.67])
    est._drop(bottle, "seen through from 8 views")
    assert bottle.id not in est.tracks
    est, bottle = _swapped_sideboard()
    other = _track("e:93", "pill_bottle", [-2.31, 0.67, 0.66], [0.04, 0.03, 0.085])
    est.tracks[other.id] = other
    est.release_at(bottle.id, [-2.30, 0.67])
    est._drop(bottle, "merged: duplicate", into=other)
    assert "e:93" not in est.tracks and est.tracks["e:92"] is other  # the copy carries the robot's id on
    other.category_counts = {"toy_screw": 9.0}
    est._keep_placed_names()
    assert other.category == "pill_bottle"  # and its name


def test_the_name_is_the_one_it_had_when_grasped(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    est, bottle = _swapped_sideboard()
    est.__dict__.setdefault("_carried_names", {})[bottle.id] = "toy_airplane"
    bottle.category_counts = {"car_body": 3.0}
    est.release_at(bottle.id, [-2.30, 0.67])
    est._keep_placed_names()
    assert bottle.category == "toy_airplane"


def test_a_placed_item_keeps_its_name(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    est, bottle = _swapped_sideboard()
    est.release_at(bottle.id, [-2.30, 0.67])
    bottle.category_counts = {"wine_glass": 30.0}
    est._keep_placed_names()
    assert bottle.category == "pill_bottle"


def test_a_released_pistol_rests_on_the_table(monkeypatch):
    table = _track("e:9", "table", [0.6, -0.9, 0.38], [1.2, 0.8, 0.76])
    for flag, z in ((None, 0.85), ("1", 0.76 + 0.015)):
        if flag is None:
            monkeypatch.delenv(FLAG, raising=False)
        else:
            monkeypatch.setenv(FLAG, flag)
        pistol = _track("e:38", "pistol", [0.47, -0.77, 0.85], [0.18, 0.12, 0.03])
        est = _estimator(_track("e:9", "table", [0.6, -0.9, 0.38], [1.2, 0.8, 0.76]), pistol)
        est.release_at(pistol.id, [0.47, -0.77])
        assert float(est.tracks["e:38"].pos[2]) == pytest.approx(z, abs=1e-3)
    del table


def test_a_release_into_a_drawer_keeps_its_height(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    est, bottle = _swapped_sideboard()
    est.release_at(bottle.id, [-2.30, 0.67])
    assert float(bottle.pos[2]) == pytest.approx(0.66, abs=1e-6)
