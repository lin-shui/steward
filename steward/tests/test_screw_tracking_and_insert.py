from types import SimpleNamespace
"""Robot-body masking, loose and seated screw tracking, and insert motion around a screw board."""

import numpy as np

from steward.assets.cobot import cobot_magic
from steward.ego.estimator import EgoEstimator, Track


def _estimator():
    est = EgoEstimator(robot_model=cobot_magic().to_dict())
    est.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    return est


def _arm_points(est, monkeypatch):
    """Centres of the body boxes that only the collision geometry adds (the upper arm, forearm)."""
    monkeypatch.delenv("STEWARD_BODY_COLLISION_MASK_FIX", raising=False)
    visual = est.body_boxes()
    monkeypatch.setenv("STEWARD_BODY_COLLISION_MASK_FIX", "1")
    both = est.body_boxes()
    assert len(both) > len(visual)
    added = [c for c, _h, _r in both if c[2] > 0.5 and abs(c[1]) > 0.1
             and min(np.linalg.norm(c - v) for v, _h2, _r2 in visual) > 0.12]
    return np.array(added)


def test_flag_off_keeps_the_visual_only_body(monkeypatch):
    est = _estimator()
    pts = _arm_points(est, monkeypatch)
    monkeypatch.delenv("STEWARD_BODY_COLLISION_MASK_FIX")
    assert len(pts) and not est.on_body(pts).any(), "without the flag the arm capsules are not body"


def test_collision_only_links_are_the_robot_with_the_flag(monkeypatch):
    est = _estimator()
    pts = _arm_points(est, monkeypatch)
    assert est.on_body(pts).all()


def _ghost(est, tid, pos, size, obs=1, last_seen=0.0):
    t = Track(id=tid, category_counts={"cup": 1.0}, pos=np.asarray(pos, float), var=np.full(3, 0.01**2), yaw=0.0,
              yaw_var=0.01, size=np.asarray(size, float), observations=obs, first_seen=last_seen, last_seen=last_seen)
    est.tracks[tid] = t
    return t


def test_a_young_floating_track_unseen_for_a_while_is_dropped(monkeypatch):
    est = _estimator()
    _ghost(est, "e:1", [0.3, 0.3, 1.2], [0.08, 0.07, 0.1])                 # in the air, one view
    _ghost(est, "e:6", [0.2, 0.3, 1.35], [0.15, 0.09, 0.07])               # a forearm 'car body', above 1.25 m
    _ghost(est, "e:2", [0.3, -0.3, 0.05], [0.08, 0.07, 0.1])               # on the floor
    _ghost(est, "e:3", [0.3, 0.0, 1.2], [0.08, 0.07, 0.1], obs=6)          # established
    _ghost(est, "e:4", [0.0, 0.3, 1.2], [0.08, 0.07, 0.1], last_seen=95.0)  # seen just now
    est.stamp = 100.0
    monkeypatch.delenv("STEWARD_FLOATING_GHOST_FIX", raising=False)
    monkeypatch.setenv("STEWARD_FLOATING_GHOST_FIX", "1")
    est._drop_floating_ghosts()
    assert set(est.tracks) == {"e:2", "e:3", "e:4"}
    assert {d["id"] for d in est.dropped} == {"e:1", "e:6"}


def test_a_screw_on_the_table_is_not_a_floating_ghost(monkeypatch):
    est = _estimator()
    table = _ghost(est, "e:9", [0.8, 0.0, 0.375], [0.8, 1.2, 0.75], obs=50)
    table.category_counts = {"table": 1.0}
    _ghost(est, "e:5", [0.6, 0.1, 0.77], [0.02, 0.02, 0.04])
    est.stamp = 100.0
    monkeypatch.setenv("STEWARD_FLOATING_GHOST_FIX", "1")
    est._drop_floating_ghosts()
    assert "e:5" in est.tracks


def _screw(est, tid, pos, obs=5):
    t = _ghost(est, tid, pos, [0.02, 0.02, 0.04], obs=obs, last_seen=est.stamp)
    t.category_counts = {"toy_screw": 1.0}
    return t


def test_held_snap_off_books_the_stale_offset(monkeypatch):
    monkeypatch.delenv("STEWARD_HELD_SNAP_FIX", raising=False)
    est = _estimator()
    _screw(est, "e:3", [0.50, -0.08, 0.78])
    _screw(est, "e:214", [0.57, -0.08, 0.78])
    held = est.mark_held("e:3", at=[0.57, -0.08, 0.80])
    assert held == "e:3" and np.linalg.norm(est.tracks["e:3"].held_offset) > 0.06


def test_held_snap_hands_the_grasp_to_the_live_track(monkeypatch):
    monkeypatch.setenv("STEWARD_HELD_SNAP_FIX", "1")
    est = _estimator()
    _screw(est, "e:3", [0.50, -0.08, 0.78])
    _screw(est, "e:214", [0.57, -0.08, 0.78])
    _screw(est, "e:4", [0.46, 0.19, 0.76])
    held = est.mark_held("e:3", at=[0.57, -0.08, 0.80])
    assert held == "e:214" and "e:3" not in est.tracks and "e:4" in est.tracks
    assert np.linalg.norm(est.tracks["e:214"].held_offset[:2]) < 0.02


def test_held_snap_never_moves_a_lone_track(monkeypatch):
    # The modelled pinch is 4 cm from a correctly tracked screw.
    monkeypatch.setenv("STEWARD_HELD_SNAP_FIX", "1")
    est = _estimator()
    _screw(est, "e:3", [0.53, -0.08, 0.78])
    _screw(est, "e:4", [0.46, 0.19, 0.76])
    held = est.mark_held("e:3", at=[0.57, -0.08, 0.80])
    t = est.tracks[held]
    assert held == "e:3" and abs(t.pos[0] - 0.53) < 1e-9 and "e:4" in est.tracks


class _Seg:
    border = False


def _view(size, centre=(0.57, -0.07, 0.78)):
    return {"size": np.asarray(size, float), "centre": np.asarray(centre, float), "seg": _Seg(), "footprint": 0.04}


def test_seated_tip_off_leaves_a_seated_screw_unconfirmed(monkeypatch):
    from steward.ego.estimator import _confirm_rgbd_tip
    monkeypatch.delenv("STEWARD_SEATED_TIP_FIX", raising=False)
    est = _estimator()
    t = _screw(est, "e:89", [0.57, -0.07, 0.78])
    for _ in range(3):
        _confirm_rgbd_tip(t, _view([0.039, 0.021, 0.040]))
    assert t.tip_roll_source == "unknown"


def test_seated_tip_confirms_a_screw_standing_in_a_hole(monkeypatch):
    from steward.ego.estimator import _confirm_rgbd_tip, _remember_rgbd_view
    monkeypatch.setenv("STEWARD_SEATED_TIP_FIX", "1")
    est = _estimator()
    t = _screw(est, "e:89", [0.57, -0.07, 0.78])
    for _ in range(2):
        _confirm_rgbd_tip(t, _view([0.039, 0.021, 0.040]))
    assert t.tip_roll_source == "observed" and t.tip_roll == 0.0
    _remember_rgbd_view(t, _view([0.039, 0.021, 0.040]), 10.0)
    assert t.raw_det["tip"] == 0.0


def test_seated_tip_never_confirms_a_lying_screw(monkeypatch):
    from steward.ego.estimator import _confirm_rgbd_tip
    monkeypatch.setenv("STEWARD_SEATED_TIP_FIX", "1")
    est = _estimator()
    t = _screw(est, "e:4", [0.45, 0.19, 0.76])
    for _ in range(3):
        _confirm_rgbd_tip(t, _view([0.066, 0.024, 0.024]))
        _confirm_rgbd_tip(t, _view([0.026, 0.014, 0.023]))
    assert t.tip_roll_source == "unknown"


def test_held_snap_keeps_a_track_already_in_the_pinch(monkeypatch):
    monkeypatch.setenv("STEWARD_HELD_SNAP_FIX", "1")
    est = _estimator()
    _screw(est, "e:3", [0.565, -0.08, 0.78])
    _screw(est, "e:214", [0.57, -0.08, 0.78])
    assert est.mark_held("e:3", at=[0.57, -0.08, 0.80]) == "e:3" and "e:214" in est.tracks



def _sunk_scene():
    """Board box swollen to 3.9 cm, one screw seated below the box top and another loose on the table."""
    from steward.assets.generators import steward_bot
    from steward.ego.arm import Arm
    from steward.ego.esim import Esim
    from test_board_steady import _track
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    est.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.tracks["e:9"] = _track("e:9", "table", [0.84, 0.0, 0.375], [0.8, 1.2, 0.75])
    est.tracks["e:12"] = _track("e:12", "screw_board", [0.507, -0.02, 0.768], [0.29, 0.21, 0.039], label="screw_board")
    est.tracks["e:4"] = _track("e:4", "toy_screw", [0.579, 0.033, 0.776], [0.053, 0.047, 0.041])
    est.tracks["e:80"] = _track("e:80", "toy_screw", [0.448, 0.203, 0.762], [0.077, 0.042, 0.024])
    esim = Esim(steward_bot().to_dict())
    esim.arm = Arm(esim.arm.geometry)
    return esim, est.to_scene()


def test_screw_mate_flag_off_picks_the_loose_screw(monkeypatch):
    monkeypatch.delenv("STEWARD_BOARD_STEADY_FIX", raising=False)
    monkeypatch.delenv("STEWARD_SCREW_MATE_FIX", raising=False)
    esim, es = _sunk_scene()
    assert esim._holed_part_under_screw(es, es.find("e:4")).id == "e:80"


def test_screw_mate_flag_takes_the_board_under_a_sunk_screw(monkeypatch):
    """A sunk screw mates with its board, not a nearby loose screw."""
    monkeypatch.delenv("STEWARD_BOARD_STEADY_FIX", raising=False)
    monkeypatch.setenv("STEWARD_SCREW_MATE_FIX", "1")
    esim, es = _sunk_scene()
    assert esim._holed_part_under_screw(es, es.find("e:4")).id == "e:12"
    assert esim._holed_part_under_screw(es, es.find("e:80")).id == "e:9"  # a loose screw is not on the board



def _gate_runtime(monkeypatch, raw, stamp=100.0):
    """Minimal drive-tip state with a screw seated in the first hole."""
    import threading
    from steward.ego.runtime import EgoRuntime
    monkeypatch.setenv("STEWARD_SCREW_MATE_FIX", "1")
    esim, es = _sunk_scene()
    rt = EgoRuntime.__new__(EgoRuntime)
    rt._lock = threading.RLock()
    rt.esim = esim
    track = SimpleNamespace(tip_roll_source="unknown", tip_roll=0.0, raw_det=raw, category="toy_screw")
    rt.estimator = SimpleNamespace(tracks={"e:4": track}, stamp=stamp)
    rt.ego_state = lambda: es
    hole0 = esim._screw_holes(es.find("e:12"))[0]
    return rt, es, hole0


def _hole_xy(es, hole):
    from steward.math3d import matrix_from_quat
    b = es.find("e:12")
    p = np.asarray(b.pose.value["p"], float) + matrix_from_quat(b.pose.value["q"]) @ np.asarray(hole["p"][:3], float)
    return [float(p[0]), float(p[1]), 0.776]


def test_fresh_seat_tip_off_still_refuses(monkeypatch):
    monkeypatch.delenv("STEWARD_FRESH_SEAT_TIP_FIX", raising=False)
    rt, es, h = _gate_runtime(monkeypatch, None)
    rt.estimator.tracks["e:4"].raw_det = {"stamp": 90.0, "pos": _hole_xy(es, h), "tip": 0.0}
    assert "not yet confirmed" in rt._drive_screw_tip_gate("e:4")


def test_fresh_seat_tip_accepts_a_fresh_upright_seat(monkeypatch):
    """A fresh upright view at the hole satisfies the tip check."""
    monkeypatch.setenv("STEWARD_FRESH_SEAT_TIP_FIX", "1")
    rt, es, h = _gate_runtime(monkeypatch, None)
    rt.estimator.tracks["e:4"].raw_det = {"stamp": 90.0, "pos": _hole_xy(es, h), "tip": 0.0}
    assert rt._drive_screw_tip_gate("e:4") is None


def test_fresh_seat_tip_refuses_stale_off_or_lying(monkeypatch):
    monkeypatch.setenv("STEWARD_FRESH_SEAT_TIP_FIX", "1")
    rt, es, h = _gate_runtime(monkeypatch, None)
    xy = _hole_xy(es, h)
    tr = rt.estimator.tracks["e:4"]
    tr.raw_det = {"stamp": 30.0, "pos": xy, "tip": 0.0}  # 70 s old
    assert rt._drive_screw_tip_gate("e:4") is not None
    tr.raw_det = {"stamp": 90.0, "pos": [xy[0] + 0.008, xy[1], xy[2]], "tip": 0.0}  # 0.8 cm off
    assert rt._drive_screw_tip_gate("e:4") is not None
    tr.raw_det = {"stamp": 90.0, "pos": xy, "tip": 1.5708}  # lying
    assert rt._drive_screw_tip_gate("e:4") is not None


def _stow_calls(monkeypatch, flag):
    from steward.ego.skills import Job, SkillExecutor

    calls = []

    class FakeExec(SkillExecutor):
        def _exit_long_reach(self, plan):  # noqa: ANN001
            calls.append(("exit",))

        def _set_joint(self, name, target, *a, **k):  # noqa: ANN001
            calls.append(("joint", name, target))

        def _backoff(self, plan):  # noqa: ANN001
            calls.append(("backoff",))

    if flag:
        monkeypatch.setenv("STEWARD_INSERT_EXIT_CLEAR_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_INSERT_EXIT_CLEAR_FIX", raising=False)
    ex = FakeExec(lambda _c: None, lambda: {"joints": {"lift": 0.9}, "stamp": 0.0}, lambda *_a, **_k: None)
    job = Job(id="j", skill="insert_screw_into_hole", receipt="r")
    ex._stow_after_insert(job, {"wristYaw": 0.3, "predock": [0.0, 0.0], "yaw": 0.0})
    return calls, job.log, ex.config.stow_lift


def test_insert_exit_lowers_to_stow_before_backing_off_by_default(monkeypatch):
    calls, log, stow = _stow_calls(monkeypatch, False)
    assert calls == [("exit",), ("joint", "lift", stow), ("joint", "wrist_yaw", 0.0), ("backoff",)]
    assert log == []


def test_insert_exit_clear_backs_off_before_lowering_to_stow(monkeypatch):
    """Back off before lowering to stow so the gripper cannot drag the board."""
    calls, log, stow = _stow_calls(monkeypatch, True)
    assert calls == [("exit",), ("backoff",), ("joint", "lift", stow), ("joint", "wrist_yaw", 0.0)]
    assert "[INSERT_EXIT_CLEAR]" in log[-1]


def _reach_over_calls(monkeypatch, flag, insert=True):
    from steward.ego.skills import SkillExecutor

    calls = []

    class FakeExec(SkillExecutor):
        def _reach_out(self, xy, pitch):  # noqa: ANN001
            calls.append(("reach_out",))

        def _set_joint(self, name, target, *a, **k):  # noqa: ANN001
            calls.append(("joint", name, target))

        def _wait(self, seconds):  # noqa: ANN001
            calls.append(("wait", seconds))

    if flag:
        monkeypatch.setenv("STEWARD_INSERT_REACH_FIRST_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_INSERT_REACH_FIRST_FIX", raising=False)
    ex = FakeExec(lambda _c: None, lambda: {"joints": {"lift": 0.86, "reach": 0.24}, "stamp": 0.0}, lambda *_a, **_k: None)
    ex._reach_over({"insert": insert} if insert else {}, [0.6, -0.07], 0.776)
    return calls


def test_insert_lowers_then_reaches_by_default(monkeypatch):
    assert _reach_over_calls(monkeypatch, False) == [("joint", "lift", 0.776), ("reach_out",)]


def test_insert_reach_first_reaches_and_settles_over_the_hole_before_lowering(monkeypatch):
    """Reach over the hole before lowering so the screw does not push against the bore."""
    from steward.ego.skills import INSERT_HOVER_SETTLE_S

    assert _reach_over_calls(monkeypatch, True) == [("reach_out",), ("wait", INSERT_HOVER_SETTLE_S),
                                                    ("joint", "lift", 0.776)]


def test_insert_reach_first_leaves_other_places_alone(monkeypatch):
    assert _reach_over_calls(monkeypatch, True, insert=False) == [("joint", "lift", 0.776), ("reach_out",)]
