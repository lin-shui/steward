"""Lost grasps, high closes, turn clearance and the resting height of a released part."""
from types import SimpleNamespace

import numpy as np
import pytest

from steward.ego import estimator as est_mod
from steward.ego.esim import Esim
from steward.ego.estimator import EgoEstimator as Estimator, _merged_load
from steward.ego.planner import Box2D
from steward.ego.runtime import EgoRuntime
from steward.ego.skills import Job, OutOfReach, SkillExecutor, SkillFailed

FLAGS = ("STEWARD_LOST_GRASP_FIX", "STEWARD_HIGH_CLOSE_FIX", "STEWARD_LOOK_CLEAR_FIX", "STEWARD_SAM_BOARD_PRIOR_FIX")


@pytest.fixture(autouse=True)
def _flags_off(monkeypatch):
    for flag in FLAGS:
        monkeypatch.delenv(flag, raising=False)


# ------------------------------------------------------------------ executor double
class Rig:
    """A SkillExecutor with its body replaced by a script: records every command and motion."""

    def __init__(self, lift=0.84, z=0.761, reach=0.45, holding=True, lowest=0.0, entities=True):
        self.calls, self.lift, self.reach, self.holding, self.lowest = [], lift, reach, holding, lowest
        self.z, self.entities, self.closed = z, entities, True
        ex = SkillExecutor.__new__(SkillExecutor)
        ex.config = SimpleNamespace(grasp_wait_s=0.5, retract_reach=0.10)
        ex._state = self.state
        ex._command = self.command
        ex._wait = lambda s: self.calls.append(("wait", s))
        ex._set_joint = self.set_joint
        ex._withdraw = lambda plan: self.calls.append(("withdraw", dict(plan)))
        ex._untilt = lambda: self.calls.append(("untilt",))
        ex._backoff = lambda plan: self.calls.append(("backoff",))
        ex._translate_to = lambda x, y, yaw: self.calls.append(("translate", round(x, 3), round(y, 3), round(yaw, 3)))
        self.ex, self.job = ex, Job(id="job-1", skill="pick", receipt="r-1")

    def state(self):
        return {"posed": True, "odometry": {"x": 0.168, "y": -0.238, "yaw": 0.3},
                "joints": {"lift": self.lift, "reach": self.reach},
                "gripper": {"holding": self.holding and self.closed},
                "entities": {"e:4": {"p": [0.5, 0.2, self.z]}} if self.entities else {}}

    def command(self, cmd):
        self.calls.append(("command", dict(cmd)))
        if "gripper" in cmd:
            self.closed = cmd["gripper"] == "close"

    def set_joint(self, name, value, **_):
        if name == "lift" and value < self.lowest:
            raise OutOfReach(f"cannot put the gripper at {value:.3f} m")
        self.calls.append(("set", name, round(value, 4)))
        if name == "lift":
            self.lift = value

    def names(self):
        return [c[0] if c[0] != "command" else c[1].get("gripper") for c in self.calls]


PLAN = {"target": "e:4", "lift": 0.761, "predock": [0.0, 0.0], "yaw": 0.0, "highCloseGuard": "act"}


# ------------------------------------------------------------------ STEWARD_LOST_GRASP_FIX: release
def test_a_lost_grasp_opens_the_hand_before_anything_else_and_fails_saying_so():
    rig = Rig()
    with pytest.raises(SkillFailed, match="e:16 is no longer in the ego state.*released it"):
        rig.ex._release_lost_grasp(rig.job, PLAN, "e:16 is no longer in the ego state and nothing else is in the gripper")
    assert rig.names() == ["open", "wait", "withdraw", "untilt", "backoff"]
    assert any("[LOST_GRASP]" in line for line in rig.job.log)


def test_a_lost_grasp_still_fails_as_released_when_the_arm_cannot_draw_back():
    rig = Rig()

    def stuck(plan):
        raise SkillFailed("joint reach did not reach")

    rig.ex._withdraw = stuck
    with pytest.raises(SkillFailed, match="released it"):
        rig.ex._release_lost_grasp(rig.job, PLAN, "e:16 is gone")
    assert rig.names()[:2] == ["open", "wait"] and "backoff" in rig.names()
    assert "withdraw failed" in rig.job.log[-1]


# ------------------------------------------------------------------ STEWARD_LOST_GRASP_FIX: merged target
def _est(dropped, tracks):
    return SimpleNamespace(dropped=dropped, tracks=tracks)


def _track(pos, held=False):
    return SimpleNamespace(pos=np.array(pos, float), held=held)


def test_a_target_merged_into_a_live_track_near_the_pinch_is_that_track():
    est = _est([{"id": "e:16", "into": "e:40"}], {"e:40": _track([0.60, -0.30, 0.78])})
    assert _merged_load(est, "e:16", np.array([0.50, -0.42, 0.80])) == "e:40"  # 16 cm: past the 10 cm fallback


def test_a_merge_chain_is_followed_to_its_live_end():
    est = _est([{"id": "e:16", "into": "e:30"}, {"id": "e:30", "into": "e:40"}], {"e:40": _track([0.55, -0.40, 0.78])})
    assert _merged_load(est, "e:16", np.array([0.50, -0.42, 0.80])) == "e:40"


@pytest.mark.parametrize("dropped,tracks", [
    ([{"id": "e:16"}], {"e:40": _track([0.5, -0.42, 0.8])}),                      # dropped, not merged
    ([{"id": "e:16", "into": "e:40"}], {"e:40": _track([0.9, -0.42, 0.8])}),      # the heir is 40 cm away
    ([{"id": "e:16", "into": "e:40"}], {"e:40": _track([0.5, -0.42, 0.8], True)}),  # the heir is held already
    ([{"id": "e:16", "into": "e:40"}], {}),                                       # the heir is gone too
    ([], {"e:40": _track([0.5, -0.42, 0.8])}),                                    # never dropped
])
def test_no_heir_is_named_otherwise(dropped, tracks):
    assert _merged_load(_est(dropped, tracks), "e:16", np.array([0.50, -0.42, 0.80])) is None


def _bare_estimator():
    est = Estimator.__new__(Estimator)
    est.rigid_carry, est.held_id, est.tracks, est.dropped = {}, None, {}, [{"id": "e:16", "into": "e:40"}]
    est.held_gripper = ""
    est.grippers = {}
    est._rigid_carries, est._held_ids, est._held_fallbacks = {}, {}, {}
    est.merged_into = {}
    est._unmark_held = lambda track: None
    return est


def test_mark_held_does_not_ask_for_an_heir_when_the_flag_is_off(monkeypatch):
    asked = []
    monkeypatch.setattr(est_mod, "_merged_load", lambda *a: asked.append(a) or None)
    with pytest.raises(KeyError, match="no longer in the ego state"):
        _bare_estimator().mark_held("e:16", at=[0.5, -0.42, 0.8])
    assert asked == []


def test_mark_held_asks_for_an_heir_when_the_flag_is_on(monkeypatch):
    monkeypatch.setenv("STEWARD_LOST_GRASP_FIX", "1")
    asked = []
    monkeypatch.setattr(est_mod, "_merged_load", lambda *a: asked.append(a[1]) or None)
    with pytest.raises(KeyError, match="no longer in the ego state"):
        _bare_estimator().mark_held("e:16", at=[0.5, -0.42, 0.8])
    assert asked == ["e:16"]


# ------------------------------------------------------------------ STEWARD_HIGH_CLOSE_FIX
def _mode(target, support):
    ent = lambda cat: None if cat is None else SimpleNamespace(category=SimpleNamespace(value=cat))  # noqa: E731
    return Esim._high_close_mode(ent(target), ent(support))


def test_only_a_screw_off_the_board_is_guarded():
    assert _mode("toy_screw", "table") == "act" and _mode("toy_screw", None) == "act"
    assert _mode("toy_screw", "screw_board") == "log"
    assert _mode("electric_screwdriver", "table") is None and _mode("bowl", "table") is None


def test_a_close_at_the_screw_is_left_alone():
    rig = Rig(lift=0.772)  # 1.1 cm over the centre: an ordinary side grasp
    rig.ex._high_close_guard(rig.job, PLAN)
    assert rig.calls == []
    rig = Rig(lift=0.795)  # 3.4 cm: a +2.5 cm height probe
    rig.ex._high_close_guard(rig.job, PLAN)
    assert rig.calls == []


def test_a_close_in_the_air_opens_goes_down_to_the_screw_and_closes_again():
    rig = Rig(lift=0.84)  # pinch 7.6 cm above the screw
    rig.ex._high_close_guard(rig.job, PLAN)
    assert rig.names() == ["open", "wait", "set", "close", "wait"]
    assert rig.calls[2] == ("set", "lift", 0.761) and rig.closed
    assert "closed again" in rig.job.log[-1]


def test_it_goes_as_low_as_the_arm_can_within_the_limit():
    rig = Rig(lift=0.84, lowest=0.775)  # the screw's height is out of reach, 2 cm over it is not
    rig.ex._high_close_guard(rig.job, PLAN)
    assert ("set", "lift", round(0.761 + 0.079 / 4, 4)) in rig.calls and rig.closed


def test_a_screw_the_arm_cannot_come_down_to_is_released_and_the_pick_fails():
    rig = Rig(lift=0.84, lowest=0.83)
    with pytest.raises(SkillFailed, match="closed 7.9 cm above e:4 .*cannot go lower.*released it"):
        rig.ex._high_close_guard(rig.job, PLAN)
    assert rig.names() == ["open", "wait", "withdraw", "untilt", "backoff"] and not rig.closed


def test_a_second_close_on_nothing_is_released_and_the_pick_fails():
    rig = Rig(lift=0.84)
    states = iter([True, False])  # holding at the first read, nothing after the second close

    def state():
        st = Rig.state(rig)
        st["gripper"] = {"holding": next(states, False)}
        return st

    rig.ex._state = state
    with pytest.raises(SkillFailed, match="closed on nothing.*released it"):
        rig.ex._high_close_guard(rig.job, PLAN)
    assert rig.names()[-5:] == ["open", "wait", "withdraw", "untilt", "backoff"]


def test_on_a_screw_board_a_high_close_is_only_logged(capsys):
    rig = Rig(lift=0.845, z=0.783)
    rig.ex._high_close_guard(rig.job, {**PLAN, "highCloseGuard": "log"})
    assert rig.calls == [] and "[HIGH_CLOSE] e:4 closed with the pinch +6.2 cm" in capsys.readouterr().err


def test_a_target_the_belief_lost_is_left_to_the_grasp_booking():
    rig = Rig(entities=False)
    rig.ex._high_close_guard(rig.job, PLAN)
    assert rig.calls == []


# ------------------------------------------------------------------ STEWARD_LOOK_CLEAR_FIX: the spot
def _esim(robot=(0.168, -0.238, 0.0), boxes=None):
    sim = Esim.__new__(Esim)
    sim.half_x, sim.half_y, sim.radius = 0.35, 0.275, float(np.hypot(0.35, 0.275))
    sim.config = SimpleNamespace(nav_margin=0.05, carry_retreat_max=1.2)
    table = Box2D("e:8", 0.825, -0.005, 0.0, 0.49, 0.46)
    sim._held = lambda es: None
    sim._carry = lambda es: None
    sim._robot_xy_yaw = lambda es: robot
    sim._floor_obstacles = lambda es, exclude: [table] if boxes is None else boxes
    return sim


def test_a_turn_far_from_everything_needs_no_move():
    assert _esim(robot=(-0.6, 0.0, 0.0)).look_clear_spot(None) == {}
    assert _esim(boxes=[]).look_clear_spot(None) == {}


def test_a_turn_at_the_table_backs_straight_off_first():
    out = _esim().look_clear_spot(None)  # base facing the table from 0.17 m away
    assert out["turnBlocked"] == "e:8" and out["gapM"] < out["needM"]
    x, y = out["clearTo"]
    assert y == pytest.approx(-0.238) and x < 0.168  # straight back, heading unchanged
    assert Box2D("e:8", 0.825, -0.005, 0.0, 0.49, 0.46).distance(x, y) >= out["needM"]
    assert out["moveM"] == pytest.approx(0.35)


def test_the_nearest_free_straight_move_is_taken_whatever_the_heading():
    out = _esim(robot=(0.168, -0.238, np.pi / 2)).look_clear_spot(None)  # the table on its right
    x, y = out["clearTo"]
    assert y == pytest.approx(-0.238) and x == pytest.approx(0.168 - 0.35)  # a sidestep to the left


def test_no_spot_is_named_when_every_straight_move_is_boxed_in():
    walls = [Box2D("e:8", 0.825, -0.005, 0.0, 0.49, 0.46), Box2D("w:w", -0.45, -0.238, 0.0, 0.05, 3.0),
             Box2D("w:s", 0.0, -0.75, 0.0, 3.0, 0.05), Box2D("w:n", 0.0, 0.3, 0.0, 3.0, 0.05)]
    out = _esim(boxes=walls).look_clear_spot(None)
    assert out["turnBlocked"] is not None and "clearTo" not in out


# ------------------------------------------------------------------ the look-around before it turns
def test_the_look_moves_to_the_clear_spot_keeping_its_heading():
    rig = Rig(reach=0.10)
    rig.ex._look_clear(rig.job, {"turnBlocked": "e:8", "clearTo": [-0.182, -0.238], "moveM": 0.35})
    assert rig.calls == [("translate", -0.182, -0.238, 0.3)] and "[LOOK_CLEAR]" in rig.job.log[-1]


def test_without_a_clear_spot_the_look_goes_on_where_it_is():
    rig = Rig(reach=0.10)
    rig.ex._look_clear(rig.job, {"turnBlocked": "e:8"})
    assert rig.calls == [] and "looking anyway" in rig.job.log[-1]


def test_an_unbooked_hold_on_a_stretched_arm_is_released_and_the_arm_drawn_back_before_the_turn():
    rig = Rig(reach=0.45)
    rig.ex._look_clear(rig.job, {"unbookedHold": True, "turnBlocked": "e:8", "clearTo": [-0.182, -0.238]})
    assert rig.names() == ["open", "wait", "withdraw", "untilt", "translate"]


def test_an_unbooked_hold_on_a_retracted_arm_is_left_alone():
    rig = Rig(reach=0.10)
    rig.ex._look_clear(rig.job, {"unbookedHold": True})
    assert rig.calls == [] and "left as it is" in rig.job.log[-1]


# ------------------------------------------------------------------ runtime.explore
class _Runtime:
    def __init__(self, holding=False, booked=None, spot=None):
        import threading
        rt = EgoRuntime.__new__(EgoRuntime)
        self.started = []
        rt._check_control = lambda owner: None
        rt.executor = SimpleNamespace(start=lambda skill, receipt: self.started.append((skill, receipt))
                                      or SimpleNamespace(to_dict=lambda: {"skill": skill}))
        rt.esim = SimpleNamespace(look_clear_spot=lambda es: dict(spot or {}))
        rt.ego_state = lambda: None
        rt.link = SimpleNamespace(sensors=lambda: {"grippers": {"L_link6": {"holding": holding}}})
        rt.arm = SimpleNamespace(geometry=SimpleNamespace(gripper="L_link6"))
        rt.estimator = SimpleNamespace(held_id=booked)
        rt._lock = threading.RLock()
        rt._arm_selection_lock = threading.RLock()
        self.rt = rt

    def plan(self):
        self.rt.explore()
        return self.started[-1][1]["plan"]


def test_explore_starts_the_same_empty_plan_when_the_flags_are_off():
    run = _Runtime(holding=True, spot={"turnBlocked": "e:8", "clearTo": [0.0, 0.0]})
    assert run.plan() == {} and run.started[-1] == ("look_around", {"id": "look-around", "plan": {}})


def test_explore_carries_the_clear_spot_when_look_clear_is_on(monkeypatch):
    monkeypatch.setenv("STEWARD_LOOK_CLEAR_FIX", "1")
    assert _Runtime(spot={"turnBlocked": "e:8", "clearTo": [0.0, 0.0]}).plan() == {"turnBlocked": "e:8", "clearTo": [0.0, 0.0]}
    assert _Runtime(holding=True).plan() == {}  # the hold check belongs to the other flag


def test_explore_marks_a_hold_the_belief_does_not_book_when_lost_grasp_is_on(monkeypatch):
    monkeypatch.setenv("STEWARD_LOST_GRASP_FIX", "1")
    assert _Runtime(holding=True).plan() == {"unbookedHold": True}
    assert _Runtime(holding=True, booked="e:16").plan() == {}
    assert _Runtime(holding=False).plan() == {}


# ------------------------------------------------------------------ STEWARD_RELEASE_REST_FIX
from steward.ego.estimator import _rest_on_support  # noqa: E402


def _t(cat, pos, size, yaw=0.0, held=False, tid="e:x"):
    return SimpleNamespace(id=tid, category=cat, pos=np.array(pos, float), size=np.array(size, float), yaw=yaw, held=held)


TABLE = _t("table", [0.825, -0.005, 0.378], [0.981, 0.921, 0.755], tid="e:8")
BOARD = _t("screw_board", [0.54, 0.03, 0.765], [0.28, 0.20, 0.03], tid="e:10")


def _rest(screw, *others):
    return _rest_on_support(SimpleNamespace(tracks={t.id: t for t in (screw, *others)}), screw)


def test_a_screw_let_go_in_the_air_over_the_table_is_booked_resting_on_it():
    screw = _t("toy_screw", [0.794, -0.231, 0.817], [0.067, 0.057, 0.03], tid="e:4")
    assert _rest(screw, TABLE, BOARD) == pytest.approx(0.7555 + 0.015)


def test_a_screw_set_down_on_the_table_stays_where_it_was_booked():
    screw = _t("toy_screw", [0.794, -0.231, 0.775], [0.067, 0.057, 0.03], tid="e:4")
    assert _rest(screw, TABLE) is None


@pytest.mark.parametrize("screw,others", [
    (_t("toy_screw", [0.61, 0.065, 0.83], [0.067, 0.057, 0.03], tid="e:4"), (TABLE, BOARD)),   # over the board: an insert
    (_t("toy_screw", [0.41, 0.03, 0.83], [0.067, 0.057, 0.03], tid="e:4"), (TABLE, BOARD)),    # 1 cm off its edge
    (_t("toy_screw", [0.2, -0.231, 0.817], [0.067, 0.057, 0.03], tid="e:4"), (TABLE,)),         # nothing under it
    (_t("electric_screwdriver", [0.794, -0.231, 0.86], [0.20, 0.05, 0.04], tid="e:16"), (TABLE,)),  # not a small part
    (_t("toy_screw", [0.794, -0.231, 0.817], [0.067, 0.057, 0.03], tid="e:4"), ()),
])
def test_nothing_is_moved_otherwise(screw, others):
    assert _rest(screw, *others) is None


def test_a_held_track_is_no_support():
    screw = _t("toy_screw", [0.794, -0.231, 0.817], [0.067, 0.057, 0.03], tid="e:4")
    held = _t("table", [0.825, -0.005, 0.378], [0.981, 0.921, 0.755], held=True, tid="e:8")
    assert _rest(screw, held) is None


def _release(monkeypatch, on):
    if on:
        monkeypatch.setenv("STEWARD_RELEASE_REST_FIX", "1")
    asked = []
    monkeypatch.setattr(est_mod, "_rest_on_support", lambda est, track: asked.append(track.id) or 0.7705)
    est = Estimator.__new__(Estimator)
    track = SimpleNamespace(id="e:4", pos=np.array([0.5, 0.2, 0.817]), held=False, held_offset=None, held_interface=None)
    est.tracks, est.rigid_carry, est.held_id, est.flip_capture, est.stamp = {"e:4": track}, {}, None, None, 12.0
    est.merged_into = {}
    est.held_gripper = ""
    est.grippers = {}
    est._rigid_carries, est._held_ids, est._held_fallbacks = {}, {}, {}

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop()

    est.assembly_memory = SimpleNamespace(released=stop)  # the first reader of the booked pose
    with pytest.raises(Stop):
        est.release_at("e:4", [0.794, -0.231])
    return asked, track.pos.tolist()


def test_release_at_books_the_hand_height_when_the_flag_is_off(monkeypatch):
    assert _release(monkeypatch, False) == ([], [0.794, -0.231, 0.817])


def test_release_at_books_the_resting_height_when_the_flag_is_on(monkeypatch):
    assert _release(monkeypatch, True) == (["e:4"], [0.794, -0.231, 0.7705])
