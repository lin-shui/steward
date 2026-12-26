"""Opt-in, STEWARD_BOARD_LATCH_FIX=1: a track read as a screw board for
BOARD_LATCH_VIEWS fused views keeps that name, so a later plate or chair reading does not drop or rename it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def _fused_board(monkeypatch, flag, views, size=(0.289, 0.207, 0.024), counts=None):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track, _voxelize

    if flag:
        monkeypatch.setenv("STEWARD_BOARD_LATCH_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_BOARD_LATCH_FIX", raising=False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    # cobot-drive-screws phase1: the unnamed board e:7 at the table edge, 0.289 x 0.207 m.
    board = Track(id="e:7", category_counts=dict(counts or {"screw_board": 5.0, "plate": 4.0}), pos=np.array([0.501, -0.015, 0.762]),
                  var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4, size=np.array(size), observations=60, first_seen=0.0,
                  last_seen=0.0, existence=1.0)
    xs, ys = np.meshgrid(np.linspace(-0.14, 0.14, 29), np.linspace(-0.10, 0.10, 21))
    board.voxels = _voxelize(np.c_[xs.ravel() + 0.501, ys.ravel() - 0.015, np.full(xs.size, 0.775)])
    est.tracks[board.id] = board
    monkeypatch.setattr(est, "_rebuild_geometry", lambda track, cam_p, rng_m: None)
    monkeypatch.setattr(est, "_sample_interface", lambda *a, **k: None)
    seg = SimpleNamespace(points=np.array([[0.5, -0.01, 0.775]] * 30), span=None, color=(0.6, 0.4, 0.2), invalid_frac=0.0,
                          bottom_seen=True, range=0.8, semantics=None, border=False)
    m = {"seg": seg, "centre": np.array([0.5, -0.01, 0.775]), "size": np.array([0.28, 0.2, 0.02]), "probs": {}, "footprint": 0.28,
         "yaw": 0.0}
    for _ in range(views):
        est._fuse_cloud(board, m, np.array([0.5, -1.0, 1.2]))
    return board


def test_with_the_flag_ten_board_views_latch_the_name(monkeypatch):
    from steward.ego.estimator import BOARD_LATCH_VIEWS
    assert _fused_board(monkeypatch, True, BOARD_LATCH_VIEWS - 1).label is None
    board = _fused_board(monkeypatch, True, BOARD_LATCH_VIEWS)
    assert board.label == "screw_board"
    board.category_counts = {"chair": 50.0}  # a later chair reading of the box
    assert board.category == "screw_board"


def test_without_the_flag_or_off_the_prior_the_name_is_not_latched(monkeypatch):
    assert _fused_board(monkeypatch, False, 20).label is None
    assert _fused_board(monkeypatch, True, 20, size=(0.24, 0.24, 0.02)).label is None  # a plate-sized box
    assert _fused_board(monkeypatch, True, 20, counts={"plate": 9.0, "screw_board": 1.0}).label is None
