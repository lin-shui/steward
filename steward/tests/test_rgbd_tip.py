"""Opt-in, STEWARD_RGBD_TIP_FIX=1: two upright RGB-D views of a resting toy
screw confirm its tip, so drive_screw is not refused with tipSource=unknown."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np


def _screw(**kw):
    from steward.ego.estimator import Track
    return Track(id="e:1593", category_counts={"toy_screw": 40.0}, pos=np.array([-0.133, -0.609, 0.798]),
                 var=np.full(3, 1e-4), yaw=0.0, yaw_var=1e-4, size=np.array([0.046, 0.044, 0.085]), observations=90,
                 first_seen=0.0, last_seen=0.0, existence=1.0, label="toy_screw", **kw)


def _view(size, border=False):
    return {"seg": SimpleNamespace(border=border), "centre": np.array([-0.133, -0.609, 0.798]),
            "size": np.array(size), "footprint": float(max(size[:2]))}


def test_two_upright_views_confirm_a_seated_screw_tip_down():
    from steward.ego.estimator import _confirm_rgbd_tip
    track = _screw()
    _confirm_rgbd_tip(track, _view([0.046, 0.044, 0.085]))
    assert track.tip_roll_source == "unknown"
    _confirm_rgbd_tip(track, _view([0.046, 0.044, 0.085]))
    assert track.tip_roll_source == "observed" and track.tip_roll == 0.0


def test_a_screw_taken_head_down_stays_head_down():
    from steward.ego.estimator import _confirm_rgbd_tip
    track = _screw(tip_roll=math.pi)
    for _ in range(2):
        _confirm_rgbd_tip(track, _view([0.046, 0.044, 0.085]))
    assert track.tip_roll_source == "observed" and track.tip_roll == math.pi


def test_lying_views_and_held_screws_confirm_nothing():
    from steward.ego.estimator import _confirm_rgbd_tip
    lying, held = _screw(), _screw(held=True)
    for _ in range(3):
        _confirm_rgbd_tip(lying, _view([0.085, 0.046, 0.03]))
        _confirm_rgbd_tip(held, _view([0.046, 0.044, 0.085]))
    assert lying.tip_roll_source == "unknown" and held.tip_roll_source == "unknown"
