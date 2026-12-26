"""A board displaced with seated screws is relocated from consistent whole-board views."""
from __future__ import annotations

import math

import numpy as np
import pytest

from steward.ego.perception import Segment

OLD_C, OLD_YAW = np.array([0.503, -0.015]), 0.0
NEW_C, NEW_YAW = np.array([0.666, 0.017]), math.radians(13.0)
SCREW_OLD = np.array([0.567, -0.071])
TOP = 0.769


def _rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _board_points(centre, yaw, rng, n=900, table=250, cut=None):
    """Points of a board top (and a strip of the table round it, as a SAM mask leaves) at ``centre``."""
    top = rng.uniform([-0.14, -0.10], [0.14, 0.10], (n, 2))
    if cut is not None:
        top = top[top[:, 0] <= cut]  # only part of the board in view
    ring = rng.uniform([-0.18, -0.14], [0.18, 0.14], (table * 3, 2))
    ring = ring[(np.abs(ring[:, 0]) > 0.145) | (np.abs(ring[:, 1]) > 0.105)][:table]
    xy = np.vstack([top, ring]) @ _rot(yaw).T + centre
    z = np.concatenate([np.full(len(top), TOP), np.full(len(ring), 0.751)]) + rng.normal(0, 0.001, len(top) + len(ring))
    return np.column_stack([xy, z])


def _measurement(points):
    from steward.ego.perception import box_of

    centre, size, yaw = box_of(points)
    seg = Segment(points=points, color=np.array([0.6, 0.5, 0.4]), pixels=len(points), invalid_frac=0.0,
                  border=False, range=1.0)
    return {"seg": seg, "centre": centre, "size": size, "yaw": yaw, "probs": {"screw_board": 1.0},
            "footprint": float(max(size[0], size[1])), "deferred": False}


def _scene(monkeypatch, flag=True):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track, _voxelize

    if flag:
        monkeypatch.setenv("STEWARD_BOARD_RELOCATE_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_BOARD_RELOCATE_FIX", raising=False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    rng = np.random.default_rng(0)

    def track(tid, cat, pos, size, obs, yaw=0.0, seen=480.0):
        t = Track(id=tid, category_counts={cat: 5.0}, pos=np.array(pos, float), var=np.full(3, 1e-5), yaw=yaw,
                  yaw_var=1e-4, size=np.array(size, float), observations=obs, first_seen=0.0, last_seen=seen,
                  existence=1.0)
        est.tracks[tid] = t
        return t

    board = track("e:12", "screw_board", (OLD_C[0], OLD_C[1], 0.760), (0.28, 0.20, 0.018), 200)
    board.label = "screw_board"
    board.voxels = _voxelize(_board_points(OLD_C, OLD_YAW, rng)[:900])
    board.__dict__["boss_pose"] = (OLD_C.copy(), OLD_YAW)
    screw = track("e:3", "toy_screw", (SCREW_OLD[0], SCREW_OLD[1], 0.775), (0.054, 0.05, 0.041), 60)
    screw.label = "toy_screw"
    loose = track("e:4", "toy_screw", (0.453, 0.19, 0.761), (0.05, 0.05, 0.022), 40)  # off the board
    table = track("e:9", "table", (0.82, -0.005, 0.375), (1.02, 0.95, 0.75), 400)
    return est, board, screw, loose, table, rng


def _frames(est, rng, centre, yaw, n, t0=493.0, dt=0.4, **kw):
    for k in range(n):
        est.stamp = t0 + k * dt
        est._relocate_moved_boards([_measurement(_board_points(centre, yaw, rng, **kw))])


def _screw_new():
    return NEW_C + _rot(NEW_YAW - OLD_YAW) @ (SCREW_OLD - OLD_C)


def test_consistent_whole_views_move_the_board_and_its_screw(monkeypatch):
    from steward.ego.estimator import _long_yaw

    est, board, screw, loose, table, rng = _scene(monkeypatch)
    _frames(est, rng, NEW_C, NEW_YAW, 3)
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9, "three views are not enough"
    _frames(est, rng, NEW_C, NEW_YAW, 2, t0=494.2)
    assert float(np.hypot(*(board.pos[:2] - NEW_C))) < 0.01
    assert abs(math.remainder(_long_yaw(board) - NEW_YAW, math.pi)) < 0.03
    assert float(np.hypot(*(board.__dict__["boss_pose"][0] - NEW_C))) < 0.01
    assert est.tracks["e:3"] is screw and float(np.hypot(*(screw.pos[:2] - _screw_new()))) < 0.012
    assert float(np.hypot(*(screw.pos[:2] - np.array([0.741, -0.024])))) < 0.02  # GT screw-1 after the shove
    assert tuple(loose.pos[:2]) == (0.453, 0.19) and tuple(table.pos[:2]) == (0.82, -0.005)
    assert est.boards_relocated == 1


def test_a_fresh_track_of_the_screw_at_its_new_place_takes_the_old_id(monkeypatch):
    from steward.ego.estimator import Track

    est, board, screw, *_ , rng = _scene(monkeypatch)
    at = _screw_new() + np.array([0.008, -0.004])
    fresh = Track(id="e:421", category_counts={"toy_screw": 5.0}, pos=np.array([at[0], at[1], 0.775]),
                  var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4, size=np.array([0.048, 0.026, 0.04]),
                  observations=8, first_seen=495.0, last_seen=495.0, existence=1.0)
    est.tracks["e:421"] = fresh
    _frames(est, rng, NEW_C, NEW_YAW, 5)
    assert "e:421" not in est.tracks and est.tracks["e:3"] is fresh and fresh.label == "toy_screw"
    assert [t.id for t in est.tracks.values() if t.category == "toy_screw"] == ["e:4", "e:3"]


def test_views_that_agree_or_wander_do_not_move_it(monkeypatch):
    est, board, screw, _l, _t, rng = _scene(monkeypatch)
    _frames(est, rng, OLD_C + 0.004, OLD_YAW, 6)
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9
    # Four views off the pose but each 6 cm from the last: no consistent pose, nothing moves.
    for k in range(6):
        est.stamp = 500.0 + k
        est._relocate_moved_boards([_measurement(_board_points(NEW_C + np.array([0.06 * (k % 2), 0.0]), NEW_YAW, rng))])
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9
    # Three moved views, then one that agrees with the pose: the votes start again.
    _frames(est, rng, NEW_C, NEW_YAW, 3, t0=510.0)
    _frames(est, rng, OLD_C, OLD_YAW, 1, t0=511.5)
    _frames(est, rng, NEW_C, NEW_YAW, 3, t0=512.0)
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9


def test_part_views_and_one_instant_do_not_vote(monkeypatch):
    est, board, *_ , rng = _scene(monkeypatch)
    _frames(est, rng, NEW_C, NEW_YAW, 8, cut=0.02)  # the near half of the board only
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9
    for _ in range(6):  # six cameras of one instant are one vote
        est.stamp = 520.0
        est._relocate_moved_boards([_measurement(_board_points(NEW_C, NEW_YAW, rng))])
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9


def test_a_track_split_or_new_id_alone_does_not_move_it(monkeypatch):
    from steward.ego.estimator import Track, _voxelize

    est, board, screw, _l, _t, rng = _scene(monkeypatch)
    # The board track is re-made at the true old place under a new id (a split): the old track's votes are
    # forgotten, and a second established board at the old place keeps the views that match it.
    twin = Track(id="e:197", category_counts={"screw_board": 5.0}, pos=board.pos.copy(), var=np.full(3, 1e-5),
                 yaw=0.0, yaw_var=1e-4, size=board.size.copy(), observations=40, first_seen=400.0,
                 last_seen=490.0, existence=1.0)
    twin.label = "screw_board"
    twin.voxels = _voxelize(_board_points(OLD_C, OLD_YAW, rng))
    est.tracks["e:197"] = twin
    _frames(est, rng, OLD_C, OLD_YAW, 6)
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9 and float(np.hypot(*(twin.pos[:2] - OLD_C))) < 1e-9
    # Three moved views, then the board's id goes away: its votes go with it.
    _frames(est, rng, NEW_C, NEW_YAW, 3, t0=530.0)
    del est.tracks["e:12"]
    est.stamp = 532.0
    est._relocate_moved_boards([])
    assert "e:12" not in est.__dict__.get("_relocate_votes", {})
    # A view of a second established board does not move the first.
    other_c = OLD_C + np.array([0.0, 0.25])
    twin.pos[:2] = other_c
    est.tracks["e:12"] = board
    _frames(est, rng, other_c, OLD_YAW, 6, t0=540.0)
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9


def test_held_or_young_boards_are_left(monkeypatch):
    est, board, *_ , rng = _scene(monkeypatch)
    board.held = True
    _frames(est, rng, NEW_C, NEW_YAW, 6)
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9
    board.held, board.observations = False, 5
    _frames(est, rng, NEW_C, NEW_YAW, 6, t0=600.0)
    assert float(np.hypot(*(board.pos[:2] - OLD_C))) < 1e-9


def test_update_rgbd_calls_the_step_only_with_the_flag():
    import inspect

    from steward.ego.estimator import EgoEstimator

    src = inspect.getsource(EgoEstimator.update_rgbd)
    i = src.index("self._relocate_moved_boards(")
    assert 'os.environ.get("STEWARD_BOARD_RELOCATE_FIX") == "1"' in src[max(0, i - 220):i]


@pytest.mark.parametrize("flag", [False, True])
def test_a_board_that_stays_put_is_unchanged(monkeypatch, flag):
    est, board, screw, *_ , rng = _scene(monkeypatch, flag)
    before = (board.pos.copy(), board.yaw, board.voxels.copy(), screw.pos.copy())
    _frames(est, rng, OLD_C, OLD_YAW, 6)
    assert np.array_equal(board.pos, before[0]) and board.yaw == before[1]
    assert np.array_equal(board.voxels, before[2]) and np.array_equal(screw.pos, before[3])
