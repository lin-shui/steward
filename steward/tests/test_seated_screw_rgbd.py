"""Fresh RGB-D evidence after release distinguishes a seated screw from its pre-release view."""

from __future__ import annotations

import types
from types import SimpleNamespace

import numpy as np
import pytest

from steward.ego.runtime import EgoRuntime
from steward.ego.skills import SkillFailed

FLAGS = ("STEWARD_RGBD_SEAT_FIX", "STEWARD_RGBD_TIP_FIX", "STEWARD_PRE_RELEASE_SEAT_FIX",
         "STEWARD_SEATED_TIP_FIX", "STEWARD_HONEST_RECEIPTS")


@pytest.fixture
def flags(monkeypatch):
    for f in FLAGS:
        monkeypatch.setenv(f, "1")


def _track(**kw):
    from steward.ego.estimator import Track
    return Track(id="e:220", category_counts={"toy_screw": 40.0}, pos=np.array([0.57, -0.05, 0.80]),
                 var=np.full(3, 1e-4), yaw=0.0, yaw_var=1e-4, size=np.array([0.039, 0.021, 0.040]),
                 observations=300, first_seen=0.0, last_seen=0.0, existence=1.0, label="toy_screw", **kw)


def _seated_view():
    # The seated screw's SAM box includes the boss ring.
    size = [0.039, 0.021, 0.040]
    return {"seg": SimpleNamespace(border=False), "centre": np.array([0.571, -0.049, 0.80]),
            "size": np.array(size), "footprint": float(max(size[:2]))}


def test_seated_screw_box_after_release_is_an_upright_raw_view(flags):
    from steward.ego.estimator import _remember_rgbd_view
    t = _track()
    _remember_rgbd_view(t, _seated_view(), 912.0)
    assert t.raw_det["stamp"] == 912.0 and t.raw_det["tip"] == 0.0 and t.raw_det["source"] == "rgbd"


def test_fresh_raw_detection_finds_the_rgbd_view_newer_than_the_release(flags):
    from steward.ego.estimator import _remember_rgbd_view
    t = _track()
    est = SimpleNamespace(tracks={"e:220": t}, stamp=900.0)

    class _Lock:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    polls = []

    def _poll():
        polls.append(1)
        if len(polls) == 2:  # a keyframe lands on the second poll after the release
            est.stamp = 912.0
            _remember_rgbd_view(t, _seated_view(), est.stamp)

    rt = SimpleNamespace(_poll_once=_poll, _lock=_Lock(), estimator=est)
    raw = EgoRuntime._fresh_raw_detection(rt, "e:220", after=905.0, wait_s=2.5)
    assert raw is not None and raw["stamp"] == 912.0


def test_an_rgbd_view_from_before_the_release_does_not_count(flags):
    from steward.ego.estimator import _remember_rgbd_view
    t = _track()
    _remember_rgbd_view(t, _seated_view(), 880.0)

    class _Lock:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    rt = SimpleNamespace(_poll_once=lambda: None, _lock=_Lock(), estimator=SimpleNamespace(tracks={"e:220": t}))
    assert EgoRuntime._fresh_raw_detection(rt, "e:220", after=905.0, wait_s=0.2) is None


def test_pre_release_gate_unchanged_with_the_rgbd_flags(flags):
    class _Ent:
        def __init__(self, eid, p, holes=()):
            self.id, self.holes = eid, list(holes)
            self.pose = types.SimpleNamespace(value={"p": list(p), "q": [1.0, 0.0, 0.0, 0.0]})

    class _Es:
        def __init__(self, ents):
            self.ents = {e.id: e for e in ents}

        def find(self, eid):
            return self.ents.get(eid)

    board = _Ent("e:25", [0.5, 0.0, 0.76], [{"id": "hole_1", "p": [0.07, -0.05, 0.02]}])
    plan = {"insert": True, "alignTo": "e:25", "insertParams": {"object": "e:220", "on": "e:25", "hole": "hole_1"}}

    def rt(xy):
        return types.SimpleNamespace(
            _poll_once=lambda: None, ego_state=lambda: _Es([board, _Ent("e:220", [xy[0], xy[1], 0.8])]),
            esim=types.SimpleNamespace(_screw_holes=lambda e: e.holes), PRE_RELEASE_SEAT_M=EgoRuntime.PRE_RELEASE_SEAT_M)

    EgoRuntime._pre_release_seat(rt([0.574, -0.046]), plan)
    with pytest.raises(SkillFailed, match="PRE_RELEASE_SEAT"):
        EgoRuntime._pre_release_seat(rt([0.589, -0.037]), plan)


def test_seated_box_confirms_the_tip_with_rgbd_tip(flags):
    from steward.ego.estimator import _confirm_rgbd_tip
    t = _track()
    for _ in range(3):
        _confirm_rgbd_tip(t, _seated_view())
    assert t.tip_roll_source == "observed"
