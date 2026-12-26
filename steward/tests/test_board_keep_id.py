"""Opt-in, STEWARD_BOARD_KEEP_ID_FIX=1: a latched screw board that is merged
away or dropped hands its id to the track that re-makes it at the same place."""

from __future__ import annotations

import numpy as np
import pytest


def _est(monkeypatch, flag):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator

    if flag:
        monkeypatch.setenv("STEWARD_BOARD_KEEP_ID_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_BOARD_KEEP_ID_FIX", raising=False)
    return EgoEstimator(robot_model=steward_bot().to_dict())


def _track(est, tid, pos, size, obs, label=None, views=0):
    from steward.ego.estimator import Track

    t = Track(id=tid, category_counts={"screw_board": 3.0, "plate": 2.0}, pos=np.array(pos, float), var=np.full(3, 1e-5),
              yaw=0.0, yaw_var=1e-4, size=np.array(size, float), observations=obs, first_seen=0.0, last_seen=0.0,
              existence=1.0)
    t.label = label
    t.board_views = views
    est.tracks[tid] = t
    return t


BOARD = dict(pos=(0.504, -0.021, 0.763), size=(0.29, 0.208, 0.024))


@pytest.mark.parametrize("merged", [True, False])
def test_with_the_flag_the_remade_board_takes_the_old_id(monkeypatch, merged):
    est = _est(monkeypatch, True)
    board = _track(est, "e:9", **BOARD, obs=400, label="screw_board", views=300)
    # Cobot-drive-screws phase1: the board is folded into a fresh fragment of itself, or dropped and re-made.
    frag = _track(est, "e:1054", (0.51, -0.03, 0.765), (0.27, 0.19, 0.02), obs=1)
    screw = _track(est, "e:3", (0.494, 0.27, 0.79), (0.02, 0.02, 0.05), obs=200)
    est._drop(board, "merged: same surfaces", into=frag if merged else None)
    est._reclaim_board_ids()
    assert "e:9" in est.tracks and "e:1054" not in est.tracks
    assert est.tracks["e:9"] is frag and frag.label == "screw_board"
    assert est.tracks["e:3"] is screw


def test_the_id_waits_for_a_board_sized_track_at_the_old_place(monkeypatch):
    est = _est(monkeypatch, True)
    board = _track(est, "e:9", **BOARD, obs=400, label="screw_board", views=300)
    est._drop(board, "not a chair: it does not stand on the floor")
    _track(est, "e:20", (0.80, -0.02, 0.765), (0.28, 0.2, 0.02), obs=5)  # elsewhere on the table
    _track(est, "e:21", (0.505, -0.02, 0.79), (0.03, 0.03, 0.05), obs=5)  # a screw on the old spot
    est._reclaim_board_ids()
    assert "e:9" not in est.tracks
    later = _track(est, "e:1262", (0.50, -0.015, 0.765), (0.30, 0.2, 0.02), obs=2)
    est._reclaim_board_ids()
    assert est.tracks.get("e:9") is later and later.label == "screw_board"


def test_without_the_flag_or_an_unlatched_track_ids_are_unchanged(monkeypatch):
    est = _est(monkeypatch, False)
    board = _track(est, "e:9", **BOARD, obs=400, label="screw_board", views=300)
    frag = _track(est, "e:1054", (0.51, -0.03, 0.765), (0.27, 0.19, 0.02), obs=1)
    est._drop(board, "merged: same surfaces", into=frag)
    est._reclaim_board_ids()
    assert "e:9" not in est.tracks and est.tracks["e:1054"] is frag

    est = _est(monkeypatch, True)
    plate = _track(est, "e:9", **BOARD, obs=400)  # never latched
    frag = _track(est, "e:1054", (0.51, -0.03, 0.765), (0.27, 0.19, 0.02), obs=1)
    est._drop(plate, "merged: same surfaces", into=frag)
    est._reclaim_board_ids()
    assert "e:9" not in est.tracks and est.tracks["e:1054"] is frag
