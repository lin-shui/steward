"""Board-height grasps and remembered table footprints."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from steward.ego.esim import Esim
from steward.ego.planner import Box2D
from steward.ego.skills import Job, SkillExecutor


@pytest.fixture(autouse=True)
def _flags_off(monkeypatch):
    for flag in ("STEWARD_BOARD_GRIP_FIX", "STEWARD_TABLE_MEMORY_FIX", "STEWARD_HIGH_CLOSE_FIX"):
        monkeypatch.delenv(flag, raising=False)


# ------------------------------------------------------------------ STEWARD_BOARD_GRIP_FIX
BOARD = {"id": "e:14", "cx": 0.51, "cy": -0.02, "yaw": 0.0, "hx": 0.14, "hy": 0.10, "top": 0.78}


def _grip(xy, lift, box=BOARD):
    ex = SkillExecutor.__new__(SkillExecutor)
    ex._state = lambda: {"joints": {"lift": lift}}
    ex._gripper_xy = lambda: np.array(xy, float)
    job = Job(id="job-1", skill="pick", receipt="r-1")
    return ex._board_grip(job, {"target": "e:6", "boardBoxes": [box]}, 0), job


def test_a_close_inside_the_board_edge_at_board_height_is_skipped():
    skipped, job = _grip([0.40, -0.03], 0.757)  # 3 cm inside the west edge at board height
    assert skipped and "[BOARD_GRIP] skipped probe 0 for e:6" in job.log[-1] and "board e:14" in job.log[-1]


def test_a_close_just_off_the_board_edge_at_board_height_is_skipped_too():
    assert _grip([0.355, -0.03], 0.757)[0]  # 1.5 cm outside: a finger still lands on the board


@pytest.mark.parametrize("xy,lift", [
    ([0.44, 0.03], 0.789),    # a screw standing in a hole: the pinch is over the board's top
    ([0.50, 0.00], 0.784),    # a screw lying on the board
    ([0.33, -0.03], 0.757),   # a screw on the table 4 cm from the board
    ([0.51, 0.13], 0.757),    # beside its long edge
])
def test_ordinary_closes_go_ahead(xy, lift):
    skipped, job = _grip(xy, lift)
    assert not skipped and job.log == []


def test_the_board_is_judged_in_its_own_frame():
    turned = {**BOARD, "yaw": math.pi / 2}  # long side along y now
    assert _grip([0.51, 0.10], 0.757, turned)[0] and not _grip([0.66, -0.02], 0.757, turned)[0]


def _ent(eid, cat, p, size, yaw=0.0, existence=1.0):
    q = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    return SimpleNamespace(id=eid, category=SimpleNamespace(value=cat), existence=existence,
                           pose=SimpleNamespace(value={"p": list(p), "q": q}),
                           rigid=SimpleNamespace(links=[SimpleNamespace(geometry={"collision": [{"size": list(size)}]})]))


def test_board_boxes_list_every_screw_board_but_the_target():
    es = SimpleNamespace(self_id="self", entities=[
        _ent("self", "robot", [0, 0, 0], [0.7, 0.55, 1.0]), _ent("e:14", "screw_board", [0.51, -0.02, 0.765], [0.28, 0.2, 0.03]),
        _ent("e:8", "table", [0.85, 0.0, 0.378], [1.0, 0.9, 0.755]), _ent("e:6", "toy_screw", [0.4, 0.0, 0.76], [0.06, 0.05, 0.03])])
    boxes = Esim._board_boxes(es, es.entities[3])
    assert [b["id"] for b in boxes] == ["e:14"]
    assert boxes[0]["top"] == pytest.approx(0.78) and (boxes[0]["hx"], boxes[0]["hy"]) == pytest.approx((0.14, 0.10))
    assert Esim._board_boxes(es, es.entities[1]) == []


# ------------------------------------------------------------------ STEWARD_TABLE_MEMORY_FIX
def _table(cx, cy, size=(1.0, 0.9, 0.755), eid="e:9", cat="table"):
    return _ent(eid, cat, [cx, cy, size[2] / 2], size)


def _sim():
    sim = Esim.__new__(Esim)
    return sim


def _note(sim, *tables):
    for t in tables:
        sim._note_tables(SimpleNamespace(self_id="self", entities=[t]))


def test_a_table_whose_box_has_wandered_is_remembered_where_it_mostly_stood():
    sim = _sim()
    _note(sim, *[_table(0.84 + 0.001 * k, -0.045 + 0.001 * k) for k in range(12)])   # twelve readings in place
    _note(sim, _table(0.80, 0.08, eid="e:31"), _table(0.70, 0.34, eid="e:31"))        # then it wanders, renamed
    now = [Box2D("e:31", 0.70, 0.34, 0.0, 0.5, 0.45)]
    boxes = sim._table_memory(now)
    assert len(boxes) == 1 and boxes[0].id == "remembered-table-0"
    assert (boxes[0].cx, boxes[0].cy) == pytest.approx((0.846, -0.039), abs=0.01)
    assert boxes[0].distance(0.35, -0.45) < 0.03


def test_an_unchanged_table_adds_nothing():
    sim = _sim()
    _note(sim, *[_table(0.84 + 0.001 * k, -0.045) for k in range(12)])
    assert sim._table_memory([Box2D("e:9", 0.85, -0.045, 0.0, 0.5, 0.45)]) == []


def test_a_few_readings_are_not_a_memory_yet():
    sim = _sim()
    _note(sim, *[_table(0.84 + 0.001 * k, -0.045) for k in range(9)])
    assert sim._table_memory([]) == []
    _note(sim, _table(0.9, -0.045))
    assert len(sim._table_memory([])) == 1


def test_repeated_identical_readings_count_once_and_other_things_are_not_tables():
    sim = _sim()
    _note(sim, *[_table(0.84, -0.045) for _ in range(30)])
    _note(sim, *[_ent("e:14", "screw_board", [0.5 + 0.001 * k, 0, 0.765], [0.28, 0.2, 0.03]) for k in range(20)])
    assert [len(g) for g in sim.__dict__["_tables_seen"]] == [1]


def test_an_unnamed_table_sized_box_on_the_floor_counts_and_two_tables_stay_apart():
    sim = _sim()
    _note(sim, *[_table(0.84 + 0.001 * k, 0.0, eid="e:5", cat="unknown") for k in range(10)])
    _note(sim, *[_table(3.0 + 0.001 * k, 2.0, eid="e:6") for k in range(10)])
    assert [b.id for b in sim._table_memory([])] == ["remembered-table-0", "remembered-table-1"]


def _navigate(monkeypatch, on):
    if on:
        monkeypatch.setenv("STEWARD_TABLE_MEMORY_FIX", "1")
    sim = _sim()
    current = [Box2D("e:31", 0.70, 0.34, 0.0, 0.5, 0.45)]
    seen = {}
    sim._robot_xy_yaw = lambda es: (1.10, -1.03, 0.0)
    sim._held = lambda es: None
    sim._floor_obstacles = lambda es, exclude: list(current)
    sim._carry = lambda es: None
    sim._sweep = lambda carry: 0.445
    sim.config = SimpleNamespace(nav_margin=0.05, fixed_root=False)
    sim._footprint_blocked = lambda obstacles, goal, yaw, carry: None
    sim._navigation_path = lambda es, obstacles, goal, carry, grid: seen.setdefault("ids", [o.id for o in obstacles]) and [[1.10, -1.03], list(goal)]
    sim._affords = lambda held, what: False
    sim._receipt = lambda es, skill, params, risk, issues, plan: {"issues": issues, "plan": plan}
    sim.__dict__["_tables_seen"] = [[(0.84 + 0.001 * k, -0.045, 0.0, 0.5, 0.45) for k in range(12)]]
    out = sim._predict_navigate(None, {"x": -0.28, "y": -0.21})
    return seen["ids"], out["issues"]


def test_navigate_plans_as_before_when_the_flag_is_off(monkeypatch):
    ids, issues = _navigate(monkeypatch, False)
    assert ids == ["e:31"] and not any("TABLE_MEMORY" in i for i in issues)


def test_navigate_keeps_clear_of_the_remembered_table_when_the_flag_is_on(monkeypatch):
    ids, issues = _navigate(monkeypatch, True)
    assert ids == ["e:31", "remembered-table-0"] and any("[TABLE_MEMORY] kept clear of remembered-table-0" in i for i in issues)
