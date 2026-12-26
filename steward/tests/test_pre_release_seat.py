"""An insert keeps the screw if the Ego sees it more than 1 cm from its hole before release."""

from __future__ import annotations

import types

import pytest

from steward.ego.runtime import EgoRuntime
from steward.ego.skills import SkillFailed


class _Ent:
    def __init__(self, eid, p, holes=()):
        self.id = eid
        self.pose = types.SimpleNamespace(value={"p": list(p), "q": [1.0, 0.0, 0.0, 0.0]})
        self.holes = list(holes)


class _Es:
    def __init__(self, ents):
        self.ents = {e.id: e for e in ents}

    def find(self, eid):
        return self.ents.get(eid)


def _rt(screw_xy):
    board = _Ent("e:25", [0.5, 0.0, 0.76], [{"id": "hole_1", "p": [0.07, -0.05, 0.02]},
                                            {"id": "hole_0", "p": [0.07, 0.05, 0.02]}])
    screw = _Ent("e:220", [screw_xy[0], screw_xy[1], 0.8])
    rt = types.SimpleNamespace(_poll_once=lambda: None, ego_state=lambda: _Es([board, screw]),
                               esim=types.SimpleNamespace(_screw_holes=lambda ent: ent.holes),
                               PRE_RELEASE_SEAT_M=EgoRuntime.PRE_RELEASE_SEAT_M)
    return rt


PLAN = {"insert": True, "alignTo": "e:25",
        "insertParams": {"object": "e:220", "on": "e:25", "hole": "hole_1"}}


def test_screw_19mm_off_its_hole_is_kept():
    with pytest.raises(SkillFailed, match="PRE_RELEASE_SEAT"):
        EgoRuntime._pre_release_seat(_rt([0.589, -0.037]), PLAN)


def test_screw_over_its_hole_is_released():
    EgoRuntime._pre_release_seat(_rt([0.574, -0.046]), PLAN)


def test_named_hole_is_used_not_the_nearest():
    # Near hole_0 but asked for hole_1: kept.
    with pytest.raises(SkillFailed):
        EgoRuntime._pre_release_seat(_rt([0.57, 0.05]), PLAN)


def test_flag_off_validate_placement_never_checks(monkeypatch):
    monkeypatch.delenv("STEWARD_PRE_RELEASE_SEAT_FIX", raising=False)
    called = []
    rt = types.SimpleNamespace(_pre_release_seat=lambda plan: called.append(plan), _lock=None)
    try:
        EgoRuntime._validate_placement(rt, dict(PLAN))
    except (AttributeError, TypeError):
        pass  # the stub has no estimator: past the flag check
    assert called == []
