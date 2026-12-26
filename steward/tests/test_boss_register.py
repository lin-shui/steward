"""Opt-in, STEWARD_BOSS_REGISTER_FIX=1: the screw board is registered to its
observed hole bosses, which stop being objects of their own."""

from __future__ import annotations

import math

import numpy as np


def _scene(monkeypatch, flag, board_cat="screw_board", n_bosses=4, noise=0.003):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track

    if flag:
        monkeypatch.setenv("STEWARD_BOSS_REGISTER_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_BOSS_REGISTER_FIX", raising=False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())

    def track(tid, cat, pos, size, obs):
        t = Track(id=tid, category_counts={cat: 5.0}, pos=np.array(pos, float), var=np.full(3, 1e-5), yaw=0.0,
                  yaw_var=1e-4, size=np.array(size, float), observations=obs, first_seen=0.0, last_seen=0.0,
                  existence=1.0)
        est.tracks[tid] = t
        return t

    # Screw-board phase1-sam: the board at (-0.038, -0.636), yaw 0.1; its box seen 2 cm off and 0.315 x 0.238.
    true_c, true_yaw = np.array([-0.038, -0.636]), 0.1
    board = track("e:7", board_cat, (-0.02, -0.65, 0.762), (0.315, 0.238, 0.03), 60)
    board.yaw = 0.05
    rot = np.array([[math.cos(true_yaw), -math.sin(true_yaw)], [math.sin(true_yaw), math.cos(true_yaw)]])
    rng = np.random.default_rng(0)
    layout = [(0.07, 0.05), (0.07, -0.05), (-0.07, 0.05), (-0.07, -0.05)]
    for k, h in enumerate(layout[:n_bosses]):
        xy = true_c + rot @ np.array(h) + rng.normal(0, noise, 2)
        track(f"e:{20 + k}", ("manual", "picture", "toy_screw", "manual")[k], (xy[0], xy[1], 0.782), (0.05, 0.05, 0.012), 15)
    screw = track("e:8", "toy_screw", (0.346, -0.825, 0.80), (0.10, 0.06, 0.07), 40)
    return est, board, screw, true_c, true_yaw


def test_with_the_flag_the_board_takes_the_boss_pose_and_the_bosses_go(monkeypatch):
    est, board, screw, true_c, true_yaw = _scene(monkeypatch, True, board_cat="puzzle_piece")
    est._register_board_bosses()
    assert board.label == "screw_board"
    assert float(np.hypot(*(board.pos[:2] - true_c))) < 0.004
    assert abs(math.remainder(board.yaw - true_yaw, math.pi)) < 0.03
    assert [t.id for t in est.tracks.values() if t.size[2] < 0.025 and t is not board] == []
    assert est.tracks.get("e:8") is screw
    # A later view without the bosses moves the box 2 cm; the registered pose holds.
    board.pos[:2] += 0.02
    est._register_board_bosses()
    assert float(np.hypot(*(board.pos[:2] - true_c))) < 0.004


def test_too_few_bosses_or_no_flag_leave_the_box(monkeypatch):
    est, board, *_ = _scene(monkeypatch, True, n_bosses=2)
    est._register_board_bosses()
    assert board.pos[0] == -0.02 and len(est.tracks) == 4
    est, board, *_ = _scene(monkeypatch, False)  # update_rgbd calls the registration only with the flag
    assert board.pos[0] == -0.02 and len(est.tracks) == 6


def test_a_boss_seen_again_on_a_kept_pose_is_dropped_but_a_seated_screw_stays(monkeypatch):
    est, board, screw, true_c, true_yaw = _scene(monkeypatch, True, board_cat="puzzle_piece")
    est._register_board_bosses()
    from steward.ego.estimator import Track

    rot = np.array([[math.cos(board.yaw), -math.sin(board.yaw)], [math.sin(board.yaw), math.cos(board.yaw)]])
    h0 = board.pos[:2] + rot @ np.array([0.07, 0.05])
    h1 = board.pos[:2] + rot @ np.array([0.07, -0.05])

    def track(tid, pos, size):
        t = Track(id=tid, category_counts={"toy_screw": 5.0}, pos=np.array(pos, float), var=np.full(3, 1e-5), yaw=0.0,
                  yaw_var=1e-4, size=np.array(size, float), observations=5, first_seen=0.0, last_seen=0.0,
                  existence=1.0)
        est.tracks[tid] = t
        return t

    # The hole_0 boss re-made as a flat toy_screw; a real screw seated in hole_1.
    ghost = track("e:343", (h0[0] + 0.002, h0[1], 0.782), (0.05, 0.05, 0.012))
    seated = track("e:400", (h1[0], h1[1], 0.80), (0.02, 0.02, 0.05))
    est._register_board_bosses()
    assert "e:343" not in est.tracks and est.tracks.get("e:400") is seated


def _boss_scene(monkeypatch, flag, extra=()):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track

    if flag:
        monkeypatch.setenv("STEWARD_BOSS_REGISTER_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_BOSS_REGISTER_FIX", raising=False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())

    def track(tid, pos, size):
        t = Track(id=tid, category_counts={"toy_screw": 5.0}, pos=np.array(pos, float), var=np.full(3, 1e-5), yaw=0.0,
                  yaw_var=1e-4, size=np.array(size, float), observations=8, first_seen=0.0, last_seen=0.0,
                  existence=1.0)
        est.tracks[tid] = t
        return t

    # Cobot-drive-screws phase1-sam: no board track; its four bosses 8 cm square, 3.2 cm tall on the table (top 0.75).
    for tid, xy in (("e:10", (0.445, -0.085)), ("e:11", (0.425, 0.015)), ("e:12", (0.565, 0.045)),
                    ("e:13", (0.585, -0.055))):
        track(tid, (xy[0], xy[1], 0.766), (0.08, 0.079, 0.032))
    for tid, pos, size in extra:
        track(tid, pos, size)
    return est


def test_with_no_board_track_the_board_is_made_from_its_bosses(monkeypatch):
    est = _boss_scene(monkeypatch, True, extra=[("e:30", (0.30, 0.30, 0.77), (0.02, 0.02, 0.04))])
    est._register_board_bosses()
    boards = [t for t in est.tracks.values() if t.category == "screw_board"]
    assert len(boards) == 1
    board = boards[0]
    assert float(np.hypot(board.pos[0] - 0.505, board.pos[1] + 0.020)) < 0.006
    assert abs(math.remainder(board.yaw - math.radians(12.2), math.pi / 2)) < 0.05
    assert abs(board.bottom() - 0.75) < 0.01 and tuple(np.round(board.size, 3)) == (0.28, 0.2, 0.018)
    assert sorted(est.tracks) == sorted([board.id, "e:30"])  # the bosses went, the screw stayed
    est._register_board_bosses()  # next frame: the board is kept, not made again
    assert [t.id for t in est.tracks.values() if t.category == "screw_board"] == [board.id]


def test_board_from_bosses_needs_three_fitting_bosses(monkeypatch):
    est = _boss_scene(monkeypatch, True)
    for tid in ("e:12", "e:13"):
        del est.tracks[tid]
    est._register_board_bosses()
    assert sorted(est.tracks) == ["e:10", "e:11"]
    est = _boss_scene(monkeypatch, True)
    est.tracks["e:12"].pos[:2] += 0.03  # two bosses 4 cm off the layout: only two fit
    est.tracks["e:13"].pos[:2] += 0.03
    est._register_board_bosses()
    assert not any(t.category == "screw_board" for t in est.tracks.values())
