"""Opt-in, STEWARD_RGBD_SEAT_FIX=1: an RGB-D view of a small resting part is
kept as its raw view, so the seat check of an insert has a view taken after the release."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np


def _screw(**kw):
    from steward.ego.estimator import Track
    return Track(id="e:9", category_counts={"toy_screw": 40.0}, pos=np.array([-0.118, -0.609, 0.798]),
                 var=np.full(3, 1e-4), yaw=0.0, yaw_var=1e-4, size=np.array([0.05, 0.05, 0.085]), observations=300,
                 first_seen=0.0, last_seen=0.0, existence=1.0, label="toy_screw", **kw)


def _view(size, border=False):
    return {"seg": SimpleNamespace(border=border), "centre": np.array([-0.119, -0.607, 0.798]),
            "size": np.array(size), "footprint": float(max(size[:2]))}


def test_an_upright_screw_view_is_kept_with_tip_zero():
    from steward.ego.estimator import _remember_rgbd_view
    track = _screw()
    _remember_rgbd_view(track, _view([0.05, 0.05, 0.085]), 31.8)
    assert track.raw_det["stamp"] == 31.8 and track.raw_det["tip"] == 0.0
    assert abs(track.raw_det["pos"][0] + 0.119) < 1e-9


def test_a_lying_screw_view_reads_as_tipped_over():
    from steward.ego.estimator import _remember_rgbd_view
    track = _screw()
    _remember_rgbd_view(track, _view([0.085, 0.05, 0.03]), 31.8)
    assert abs(track.raw_det["tip"] - math.pi / 2) < 1e-9


def test_held_parts_and_border_views_are_not_kept():
    from steward.ego.estimator import _remember_rgbd_view
    held = _screw(held=True)
    _remember_rgbd_view(held, _view([0.05, 0.05, 0.085]), 31.8)
    cut = _screw()
    _remember_rgbd_view(cut, _view([0.05, 0.05, 0.085], border=True), 31.8)
    assert getattr(held, "raw_det", None) is None and getattr(cut, "raw_det", None) is None
