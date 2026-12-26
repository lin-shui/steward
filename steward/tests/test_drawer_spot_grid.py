"""Opt-in search of the whole open part of a drawer."""
import types

import pytest

from steward.ego import esim as esim_mod
from steward.ego.esim import Esim, PredictionError
from steward.ego.planner import Box2D


def _sim(monkeypatch, others):
    sim = object.__new__(Esim)
    front = Box2D("e:1", 0.0, 0.0, 0.0, 0.28, 0.22)  # drawer floor 56 x 44 cm, front towards +x
    monkeypatch.setattr(sim, "_front", lambda es, drawer: front, raising=False)
    monkeypatch.setattr(sim, "_opening", lambda es, drawer: 0.28, raising=False)
    monkeypatch.setattr(sim, "_contents", lambda es, drawer, exclude=None: others, raising=False)
    boxes = {o: Box2D(o, *xy, 0.0, *half) for o, (xy, half) in _ITEMS.items()}
    monkeypatch.setattr(esim_mod, "entity_box", lambda e: (boxes.get(e, front), 0.6, 0.7) if isinstance(e, str)
                        else (front, 0.6, 0.7))
    return sim


# Two items across the middle line of the open part, one each side of centre and one in the middle.
_ITEMS = {"a": ((0.09, 0.0), (0.06, 0.06)), "b": ((0.09, 0.15), (0.06, 0.06)), "c": ((0.09, -0.15), (0.06, 0.06))}


def test_the_middle_line_only_finds_no_spot_and_the_whole_open_part_does(monkeypatch):
    sim = _sim(monkeypatch, ["a", "b", "c"])
    held = types.SimpleNamespace(id="e:9")
    monkeypatch.delenv("STEWARD_DRAWER_SPOT_GRID_FIX", raising=False)
    with pytest.raises(PredictionError, match="no free spot left"):
        sim._drawer_spot(None, types.SimpleNamespace(id="e:1"), held, 0.04)
    monkeypatch.setenv("STEWARD_DRAWER_SPOT_GRID_FIX", "1")
    spot, _area, _bottom, _issues = sim._drawer_spot(None, types.SimpleNamespace(id="e:1"), held, 0.04)
    assert all(((spot[0] - x) ** 2 + (spot[1] - y) ** 2) ** 0.5 >= 0.04 + 0.06 + 0.015 for (x, y), _ in _ITEMS.values())
