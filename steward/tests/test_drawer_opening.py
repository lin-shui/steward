"""Drawer opening from the observed front panel."""
import types

import numpy as np
import pytest

from steward.ego import esim as esim_mod
from steward.ego.esim import Esim
from steward.ego.estimator import EgoEstimator, Track
from steward.ego.planner import Box2D


def _track(tid, category, pos, size, yaw=0.0, observations=20):
    return Track(id=tid, category_counts={category: 5.0}, pos=np.array(pos, float), var=np.full(3, 1e-4), yaw=yaw,
                 yaw_var=1e-3, size=np.array(size, float), observations=observations, first_seen=0.0, last_seen=0.0)


def _estimator(*tracks):
    est = object.__new__(EgoEstimator)
    est.tracks = {t.id: t for t in tracks}
    est._pulled_open = {}
    return est


def _scene(smear=False):
    """A cabinet against the east wall (front face at x = 2.455, facing -x), its drawer pulled 0.30 m
    out: the panel at x = 2.155, the fused box swollen 10 cm toward the room. A table makes the room."""
    cabinet = _track("e:1", "cabinet", [2.715, 0.595, 0.41], [0.52, 0.62, 0.8], observations=40)
    table = _track("e:10", "table", [0.0, -0.9, 0.38], [1.2, 0.8, 0.74])
    drawer = _track("e:7", "drawer", [2.335, 0.595, 0.66], [0.54, 0.56, 0.23], yaw=0.0)
    drawer.front = np.array([2.155, 0.6])
    tracks = [cabinet, table, drawer]
    if smear:  # a room-long box along the furniture fronts, boxed as an unknown support surface
        tracks.append(_track("e:9", "unknown", [0.18, 0.7, 0.4], [5.5, 0.8, 0.8], observations=5))
    return _estimator(*tracks), drawer


def test_swollen_open_drawer_reads_its_panel():
    est, drawer = _scene()
    assert est.drawer_opening(drawer) == pytest.approx(0.30, abs=0.005)


def test_a_smear_across_the_room_is_not_the_drawer_host():
    est, drawer = _scene(smear=True)
    assert est.drawer_opening(drawer) == pytest.approx(0.30, abs=0.005)


def test_the_panel_moves_with_the_drawer():
    est, drawer = _scene()
    est._translate_track(drawer, np.array([0.30, 0.0, 0.0]))  # pushed shut
    assert drawer.front[0] == pytest.approx(2.455)
    assert est.drawer_opening(drawer) == pytest.approx(0.0, abs=0.005)
    est._translate_track(drawer, np.array([-0.30, 0.0, 0.0]))
    assert drawer.front[0] == pytest.approx(2.155)
    assert est.drawer_opening(drawer) == pytest.approx(0.30, abs=0.005)


def test_esim_reads_the_measured_opening_and_places_up_to_the_panel(monkeypatch):
    sim = object.__new__(Esim)
    # The drawer box seated back in the carcass (a new track of the open drawer): its front at x = 2.465.
    front = Box2D("e:7", 2.685, 0.595, np.pi, 0.22, 0.28)
    measured = types.SimpleNamespace(value={"openingM": 0.30, "panelAlongM": -2.155, "axisYaw": float(np.pi)})
    drawer = types.SimpleNamespace(id="e:7", state_vars={"drawerOpening": measured})
    monkeypatch.setattr(sim, "_front", lambda es, d: front, raising=False)
    monkeypatch.setattr(sim, "_contents", lambda es, d, exclude=None: [], raising=False)
    monkeypatch.setattr(esim_mod, "entity_box", lambda e: (front, 0.55, 0.77))
    held = types.SimpleNamespace(id="e:30")
    assert sim._opening(None, drawer) == pytest.approx(0.30)
    spot, area, _bottom, _issues = sim._drawer_spot(None, drawer, held, 0.04)
    assert 2.155 + 0.04 < spot[0] < 2.455  # in the part that is out, short of the panel
    drawer.state_vars.clear()
    monkeypatch.setattr(sim, "_opening", lambda es, d: 0.30, raising=False)
    spot, _area, _bottom, _issues = sim._drawer_spot(None, drawer, held, 0.04)
    assert spot[0] > 2.455  # Without a panel, measure from the box.


def test_a_carcass_recentred_on_the_open_drawer_keeps_the_shut_front():
    est, drawer = _scene()
    est._translate_track(drawer, np.array([0.30, 0.0, 0.0]))  # seen shut: the panel on the face
    assert est.drawer_opening(drawer) == pytest.approx(0.0, abs=0.005)
    est._translate_track(drawer, np.array([-0.30, 0.0, 0.0]))  # pulled out again
    est.tracks["e:1"].pos = est.tracks["e:1"].pos + np.array([-0.22, 0.0, 0.0])  # carcass box moved onto it
    assert est.drawer_opening(drawer) == pytest.approx(0.30, abs=0.005)
