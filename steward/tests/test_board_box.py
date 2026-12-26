"""Protect a measured board footprint from truncated observations."""

from __future__ import annotations

import numpy as np


def _board(size, observations=900):
    from steward.ego.estimator import Track
    return Track(id="e:17", category_counts={"screw_board": 50.0}, pos=np.array([-0.003, -0.653, 0.763]), var=np.full(3, 1e-5),
                 yaw=0.166, yaw_var=1e-4, size=np.array(size), observations=observations, first_seen=0.0, last_seen=0.0,
                 existence=1.0, label="screw_board")


def test_a_cut_of_the_board_box_is_detected():
    from steward.ego.estimator import _holed_box_cut
    # Screw-board phase1: 0.287 x 0.209 -> 0.212 x 0.178 in one rebuild.
    assert _holed_box_cut(_board([0.212, 0.178, 0.023]), np.array([0.287, 0.209, 0.025]))


def test_a_moved_or_slightly_resized_board_is_not_a_cut():
    from steward.ego.estimator import _holed_box_cut
    assert not _holed_box_cut(_board([0.28, 0.205, 0.022]), np.array([0.287, 0.209, 0.025]))


def test_a_board_not_yet_boxed_to_its_prior_or_barely_seen_is_left_alone():
    from steward.ego.estimator import _holed_box_cut
    assert not _holed_box_cut(_board([0.15, 0.12, 0.02]), np.array([0.22, 0.16, 0.02]))
    assert not _holed_box_cut(_board([0.212, 0.178, 0.023], observations=2), np.array([0.287, 0.209, 0.025]))


def test_the_fuse_keeps_the_board_box(monkeypatch):
    from types import SimpleNamespace
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, _voxelize

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    board = _board([0.287, 0.209, 0.025])
    xs, ys = np.meshgrid(np.linspace(-0.14, 0.14, 29), np.linspace(-0.10, 0.10, 21))
    board.voxels = _voxelize(np.c_[xs.ravel() - 0.054, ys.ravel() - 0.656, np.full(xs.size, 0.775)])
    est.tracks[board.id] = board

    def cut(track, cam_p, rng_m):  # stands in for the rebuild that cut the board at the seated screw
        track.size, track.pos = np.array([0.212, 0.178, 0.023]), np.array([-0.003, -0.653, 0.763])
    monkeypatch.setattr(est, "_rebuild_geometry", cut)
    seg = SimpleNamespace(points=np.array([[0.0, -0.65, 0.775]] * 30), span=None, color=(0.6, 0.4, 0.2), invalid_frac=0.0,
                          bottom_seen=True, range=0.8, semantics=None, border=False)
    m = {"seg": seg, "centre": np.array([0.0, -0.65, 0.775]), "size": np.array([0.2, 0.18, 0.02]), "probs": {},
         "footprint": 0.2, "yaw": 0.0}
    monkeypatch.setattr(est, "_sample_interface", lambda *a, **k: None)
    est._fuse_cloud(board, m, np.array([0.0, -1.4, 1.2]))
    np.testing.assert_allclose(board.size, [0.287, 0.209, 0.025])
    assert est.board_box_kept == 1
