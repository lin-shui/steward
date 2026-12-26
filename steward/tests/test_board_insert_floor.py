"""Release height for a toy screw inserted into a board."""
from types import SimpleNamespace

import pytest

from steward.ego.esim import Esim


def _ent(cat):
    return SimpleNamespace(id="e:1", category=SimpleNamespace(value=cat))


def _floor(height, top=0.773, held="toy_screw", support="screw_board", params=None):
    issues = []
    sim = Esim.__new__(Esim)
    out = sim._board_insert_floor({"_insertRelease": True} if params is None else params, _ent(held), _ent(support),
                                  top, height, issues)
    return out, issues


@pytest.fixture(autouse=True)
def _flag_off(monkeypatch):
    monkeypatch.delenv("STEWARD_BOARD_INSERT_FLOOR_FIX", raising=False)


def test_off_keeps_the_planned_lift():
    assert _floor(0.779) == (0.779, [])


def test_on_raises_a_low_release_to_the_floor(monkeypatch):
    monkeypatch.setenv("STEWARD_BOARD_INSERT_FLOOR_FIX", "1")
    out, issues = _floor(0.779)
    assert out == pytest.approx(0.803) and len(issues) == 1 and "[BOARD_INSERT_FLOOR_FIX]" in issues[0]


def test_on_keeps_a_release_already_over_the_floor(monkeypatch):
    monkeypatch.setenv("STEWARD_BOARD_INSERT_FLOOR_FIX", "1")
    assert _floor(0.812) == (0.812, [])


def test_on_only_for_a_toy_screw_insert_into_a_screw_board(monkeypatch):
    monkeypatch.setenv("STEWARD_BOARD_INSERT_FLOOR_FIX", "1")
    assert _floor(0.779, support="airplane_wing") == (0.779, [])
    assert _floor(0.779, held="car_wheel") == (0.779, [])
    assert _floor(0.779, params={}) == (0.779, [])
