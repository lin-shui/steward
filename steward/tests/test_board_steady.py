"""Opt-in, STEWARD_BOARD_STEADY_FIX=1: a named screw board does not jump or swell
in one fuse, and a screw's mate for driving is a holed part, never another screw."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from steward.assets.generators import steward_bot
from steward.ego.arm import Arm
from steward.ego.esim import Esim
from steward.ego.estimator import EgoEstimator, Track


def _track(eid, category, pos, size, label=None):
    t = Track(id=eid, category_counts={category: 5.0}, pos=np.array(pos, dtype=float), var=np.full(3, 1e-4), yaw=0.0,
              yaw_var=1e-3, size=np.array(size, dtype=float), observations=40, first_seen=0.0, last_seen=0.0,
              existence=1.0)
    t.label = label
    return t


def _fused(monkeypatch, flag, shift=(0.0, -0.087, 0.0), grow=0.0):
    if flag:
        monkeypatch.setenv("STEWARD_BOARD_STEADY_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_BOARD_STEADY_FIX", raising=False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    board = _track("e:10", "screw_board", [0.50, -0.018, 0.762], [0.29, 0.208, 0.024], label="screw_board")
    est.tracks[board.id] = board

    def rebuild(t, cam_p, rng_m):  # one view moves the box 9 cm
        t.pos = t.pos + np.array(shift)
        t.size = t.size + np.array([0.0, 0.0, grow])
    monkeypatch.setattr(est, "_rebuild_geometry", rebuild)
    monkeypatch.setattr(est, "_sample_interface", lambda *a, **k: None)
    seg = SimpleNamespace(points=np.array([[0.5, -0.1, 0.775]] * 30), span=None, color=(0.6, 0.4, 0.2), invalid_frac=0.0,
                          bottom_seen=True, range=0.8, semantics=None, border=False)
    m = {"seg": seg, "centre": np.array([0.5, -0.1, 0.775]), "size": np.array([0.28, 0.2, 0.02]), "probs": {},
         "footprint": 0.28, "yaw": 0.0}
    est._fuse_cloud(board, m, np.array([0.5, -1.0, 1.2]))
    return board


def test_with_the_flag_a_named_board_neither_jumps_nor_swells(monkeypatch):
    assert abs(_fused(monkeypatch, True).pos[1] + 0.018) < 1e-9
    assert _fused(monkeypatch, True, shift=(0.0, 0.0, 0.0), grow=0.17).size[2] < 0.03
    assert abs(_fused(monkeypatch, True, shift=(0.0, -0.01, 0.0)).pos[1] + 0.028) < 1e-9  # a small refinement stays


def test_without_the_flag_the_fuse_moves_it(monkeypatch):
    assert abs(_fused(monkeypatch, False).pos[1] + 0.105) < 1e-9


def _drive_scene():
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    est.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.tracks["e:table"] = _track("e:table", "table", [0.6, 0.0, 0.375], [0.8, 1.2, 0.75])
    est.tracks["e:10"] = _track("e:10", "screw_board", [0.50, -0.018, 0.762], [0.29, 0.208, 0.024], label="screw_board")
    # A loose screw e:3 beside the board; the seated screw e:1983 in hole_0 (+0.07, +0.05).
    est.tracks["e:3"] = _track("e:3", "toy_screw", [0.45, 0.41, 0.80], [0.02, 0.02, 0.06])
    est.tracks["e:1983"] = _track("e:1983", "toy_screw", [0.57, 0.032, 0.79], [0.02, 0.02, 0.06])
    esim = Esim(steward_bot().to_dict())
    esim.arm = Arm(esim.arm.geometry)
    return esim, est.to_scene()


def test_with_the_flag_the_mate_is_the_board_not_a_screw(monkeypatch):
    monkeypatch.setenv("STEWARD_BOARD_STEADY_FIX", "1")
    esim, es = _drive_scene()
    mate = esim._holed_part_under_screw(es, es.find("e:1983"))
    assert mate is not None and mate.id == "e:10"
    assert all(e.category.value != "toy_screw" or e.id == "e:1983" for e in [mate])
