"""Tip checks for a re-tracked seated screw."""
import numpy as np
import pytest

from tests.test_screw_tracking_and_insert import _gate_runtime, _hole_xy


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.delenv("STEWARD_FRESH_SEAT_TIP_FIX", raising=False)
    monkeypatch.delenv("STEWARD_SEAT_TIP_RELAX_FIX", raising=False)


def _standing(rt, es, h, dx=0.0, size=(0.021, 0.039, 0.040), held=False):
    xy = _hole_xy(es, h)
    tr = rt.estimator.tracks["e:4"]
    tr.pos = np.array([xy[0] + dx, xy[1], xy[2]])
    tr.size = np.array(size)
    tr.held = held
    tr.carried = False
    return tr


def test_relax_off_still_refuses(monkeypatch):
    rt, es, h = _gate_runtime(monkeypatch, None)
    _standing(rt, es, h)
    assert "not yet confirmed" in rt._drive_screw_tip_gate("e:4")


def test_relax_accepts_a_standing_screw_on_a_hole(monkeypatch):
    monkeypatch.setenv("STEWARD_SEAT_TIP_RELAX_FIX", "1")
    rt, es, h = _gate_runtime(monkeypatch, None)
    _standing(rt, es, h, dx=0.011)
    assert rt._drive_screw_tip_gate("e:4") is None
    assert rt.relaxed_seat_tips == 1


def test_relax_refuses_lying_off_hole_or_held(monkeypatch):
    monkeypatch.setenv("STEWARD_SEAT_TIP_RELAX_FIX", "1")
    rt, es, h = _gate_runtime(monkeypatch, None)
    _standing(rt, es, h, size=(0.066, 0.02, 0.024))  # lying: longer than tall
    assert "not taller than wide" in rt._drive_screw_tip_gate("e:4")
    _standing(rt, es, h, dx=0.03)
    assert "from the nearest hole" in rt._drive_screw_tip_gate("e:4")
    _standing(rt, es, h, held=True)
    assert "held" in rt._drive_screw_tip_gate("e:4")


def test_relax_keeps_the_upright_check_for_observed_tips(monkeypatch):
    monkeypatch.setenv("STEWARD_SEAT_TIP_RELAX_FIX", "1")
    rt, es, h = _gate_runtime(monkeypatch, None)
    tr = _standing(rt, es, h)
    tr.tip_roll_source, tr.tip_roll = "observed", 3.14
    assert "not upright" in rt._drive_screw_tip_gate("e:4")
