"""Opt-in a track every pick of which missed is dropped once fresh
views see through it, and meanwhile does not take up a drawer spot."""
import types

import numpy as np
import pytest

from steward.assets.generators import steward_bot
from steward.ego import esim as esim_mod
from steward.ego.esim import Esim, PredictionError
from steward.ego.estimator import EgoEstimator, Track
from steward.ego.planner import Box2D

FLAG = "STEWARD_UNGRASPABLE_GHOST_FIX"


def _track(tid, category, pos, size, observations=20):
    return Track(id=tid, category_counts={category: 5.0}, pos=np.array(pos, float), var=np.full(3, 1e-4), yaw=0.0,
                 yaw_var=1e-3, size=np.array(size, float), observations=observations, first_seen=0.0, last_seen=0.0)


def _estimator():
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    ghost = _track("e:291", "car_body", [1.5, 0.0, 0.70], [0.13, 0.06, 0.08])
    est.tracks = {ghost.id: ghost}
    est.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    return est


CAM = {"p": [0.0, 0.0, 1.0], "q": [1.0, 0.0, 0.0, 0.0]}  # looks along +x from 1 m up


def _frame(metres):
    return {"depth": np.full((120, 160), metres, float), "fovy": 60.0}


def _views(est, metres, stamps):
    for t in stamps:
        est.stamp = t
        est._drop_ungraspable_ghosts(CAM, _frame(metres))


def test_two_misses_and_two_views_through_it_drop_it():
    est = _estimator()
    est.stamp = 10.0
    est.note_grasp_miss("e:291")
    _views(est, 3.0, [10.5, 11.6])
    assert "e:291" in est.tracks  # one miss is not enough
    est.note_grasp_miss("e:291")
    _views(est, 3.0, [11.9, 12.2])
    assert "e:291" in est.tracks  # two views, but under a second apart
    _views(est, 3.0, [13.0])
    assert "e:291" not in est.tracks
    assert est.dropped[-1]["reason"].startswith("never grasped (2 misses)")


def test_a_surface_where_it_should_be_keeps_it():
    est = _estimator()
    est.stamp = 10.0
    est.note_grasp_miss("e:291")
    est.note_grasp_miss("e:291")
    _views(est, 1.4, [11.0, 12.5, 14.0])  # something at or before the box top answers
    assert "e:291" in est.tracks


def test_the_scene_marks_it_only_with_the_flag(monkeypatch):
    est = _estimator()
    est.note_grasp_miss("e:291")
    est.note_grasp_miss("e:291")
    monkeypatch.delenv(FLAG, raising=False)
    ent = next(e for e in est.to_scene().entities if e.id == "e:291")
    assert "graspMisses" not in ent.state_vars
    monkeypatch.setenv(FLAG, "1")
    ent = next(e for e in est.to_scene().entities if e.id == "e:291")
    assert ent.state_vars["graspMisses"].value == 2


def _sim(monkeypatch, others):
    sim = object.__new__(Esim)
    front = Box2D("e:1", 0.0, 0.0, 0.0, 0.28, 0.22)  # drawer floor 56 x 44 cm, front towards +x
    monkeypatch.setattr(sim, "_front", lambda es, drawer: front, raising=False)
    monkeypatch.setattr(sim, "_opening", lambda es, drawer: 0.28, raising=False)
    monkeypatch.setattr(sim, "_contents", lambda es, drawer, exclude=None: others, raising=False)
    # the open part is filled by one ghost across it
    boxes = {"g": Box2D("g", 0.09, 0.0, 0.0, 0.12, 0.22)}
    monkeypatch.setattr(esim_mod, "entity_box", lambda e: (boxes.get(getattr(e, "id", e), front), 0.6, 0.7))
    return sim


def test_a_missed_track_does_not_take_up_the_spot(monkeypatch):
    ghost = types.SimpleNamespace(id="g", state_vars={"graspMisses": types.SimpleNamespace(value=3)})
    sim = _sim(monkeypatch, [ghost])
    held, drawer = types.SimpleNamespace(id="e:9"), types.SimpleNamespace(id="e:1")
    monkeypatch.delenv(FLAG, raising=False)
    with pytest.raises(PredictionError, match="no free spot left"):
        sim._drawer_spot(None, drawer, held, 0.04)
    monkeypatch.setenv(FLAG, "1")
    spot, _area, _bottom, _issues = sim._drawer_spot(None, drawer, held, 0.04)
    assert spot is not None


def test_a_missed_pick_is_reported_to_the_estimator(monkeypatch):
    import threading

    from steward.ego.runtime import EgoRuntime

    rt = object.__new__(EgoRuntime)
    rt._lock = threading.Lock()
    rt._log = lambda *a, **k: None
    rt.estimator = _estimator()
    job = types.SimpleNamespace(skill="pick", state="failed", message="grasp missed e:291 (7 probes)")
    monkeypatch.delenv(FLAG, raising=False)
    rt._skill_finished(job)
    assert rt.estimator.grasp_misses("e:291") == 0
    monkeypatch.setenv(FLAG, "1")
    rt._skill_finished(job)
    rt._skill_finished(types.SimpleNamespace(skill="pick", state="failed", message="no feasible approach"))
    assert rt.estimator.grasp_misses("e:291") == 1


def test_a_flat_ghost_on_a_floor_is_seen_through():
    # A 3 cm "pistol" box on a floor 1 cm under it; the camera 1 m up and 1.5 m back sees the floor
    # beyond the box top along each ray: about 5 cm further than the top, but nearer than 3 cm under it.
    est = _estimator()
    ghost = est.tracks["e:291"]
    ghost.size = np.array([0.17, 0.12, 0.03])
    est.stamp = 10.0
    est.note_grasp_miss("e:291")
    est.note_grasp_miss("e:291")
    rows = np.full((120, 160), 1.5 * (1.0 - 0.685) / (1.0 - 0.715), float)  # floor range along the top rays
    for t in (11.0, 12.5):
        est.stamp = t
        est._drop_ungraspable_ghosts(CAM, {"depth": rows, "fovy": 60.0})
    assert "e:291" not in est.tracks
