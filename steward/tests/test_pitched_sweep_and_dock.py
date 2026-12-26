"""Pitched-drive reach sweeps and docks with the bit on the gripper's left."""
import math
from types import SimpleNamespace

import pytest

from steward.ego import esim, pitched_drive
from steward.ego.skills import OutOfReach
from steward.math3d import quat_from_yaw


class FakeEx:
    def __init__(self, unreachable_above=None):
        self.calls = []
        self.config = SimpleNamespace(wrist_turn_s=1.0)
        self.unreachable_above = unreachable_above

    def _dock(self, job, plan): self.calls.append(("dock",))
    def _align_lateral(self, grip): self.calls.append(("lateral",))
    def _restore_planned_reach(self, plan, grip): pass
    def _state(self): return {"joints": {"wrist_roll": 0.0, "wrist_yaw": 0.0}}
    def _ramp_joint(self, name, value, s): self.calls.append(("ramp", name, value))
    def _ramp_joints(self, d, s): self.calls.append(("ramps", tuple(sorted(d.items()))))
    def _reach_to(self, grip): return 0.60
    def _wait(self, s): self.calls.append(("wait",))
    def _backoff(self, plan): self.calls.append(("backoff",))

    def _set_joint(self, name, value):
        if name == "reach" and self.unreachable_above is not None and value > self.unreachable_above:
            raise OutOfReach(f"reach {value:.3f} out of reach")
        self.calls.append(("set", name, round(value, 4)))


PLAN = {"pitchedDrive": {"pitch": 1.32, "roll": -1.57, "bitTiltDeg": 14.4, "retractReach": 0.28},
        "spot": [0.5, 0.0], "gripSpot": [0.6, 0.0], "lift": 1.0, "pressLift": 0.92, "driveS": 1.5,
        "target": "e:4", "object": "e:11"}


def _run(ex):
    job = SimpleNamespace(log=[], message=None)
    pitched_drive.execute(ex, job, dict(PLAN))
    return job


def _presses(ex):
    return [c for c in ex.calls if c == ("set", "lift", 0.92)]


def test_sweep_off_presses_once(monkeypatch):
    monkeypatch.delenv("STEWARD_PITCHED_SWEEP_FIX", raising=False)
    ex = FakeEx()
    job = _run(ex)
    assert len(_presses(ex)) == 1
    assert not any("PITCHED_SWEEP" in line for line in job.log)


def test_sweep_presses_at_each_offset_and_restores_reach(monkeypatch):
    monkeypatch.setenv("STEWARD_PITCHED_SWEEP_FIX", "1")
    ex = FakeEx()
    job = _run(ex)
    assert len(_presses(ex)) == 1 + len(pitched_drive.SWEEP_M)
    reaches = [c[2] for c in ex.calls if c[:2] == ("set", "reach")]
    assert reaches[2:] == [round(0.60 + o, 4) for o in pitched_drive.SWEEP_M] + [0.60]
    # Each sweep press goes down from and back up to the hover.
    i = ex.calls.index(("set", "reach", round(0.60 + pitched_drive.SWEEP_M[0], 4)))
    assert ex.calls[i + 1] == ("set", "lift", 0.92) and ex.calls[i + 3] == ("set", "lift", 1.0)
    assert any("[PITCHED_SWEEP] pressed again" in line for line in job.log)
    assert ex.calls[-1] == ("backoff",)


def test_sweep_skips_unreachable_offsets(monkeypatch):
    monkeypatch.setenv("STEWARD_PITCHED_SWEEP_FIX", "1")
    ex = FakeEx(unreachable_above=0.62)
    job = _run(ex)
    assert len(_presses(ex)) == 1 + 3
    assert any("[PITCHED_SWEEP] reach +0.030 m skipped" in line for line in job.log)
    assert ex.calls[-1] == ("backoff",)


def _target(yaw):
    return SimpleNamespace(id="e:11", pose=SimpleNamespace(value={"p": [0.0, 0.0, 0.0], "q": quat_from_yaw(yaw)}))


def test_bit_left_issue_prefers_docks_with_bit_on_robot_left():
    issue = esim._bit_left_issue(_target(0.0), lambda h: None)
    # Bit along world +x: facing -y (heading -90 deg) the bit points to the robot's left.
    assert issue(-math.pi / 2) is None
    assert "DRIVER_BIT_LEFT_FIX" in issue(math.pi / 2)
    issue = esim._bit_left_issue(_target(math.pi / 2), lambda h: None)
    assert issue(0.0) is None and issue(math.pi) is not None


def test_bit_left_issue_keeps_prior_issue():
    issue = esim._bit_left_issue(_target(0.0), lambda h: "end-on")
    assert issue(-math.pi / 2) == "end-on"


def test_bit_left_needs_flag_and_pitched_drive(monkeypatch):
    planner = SimpleNamespace(arm=SimpleNamespace(geometry=SimpleNamespace(wrist_pitch_max=1.05)))
    monkeypatch.setattr(pitched_drive, "enabled", lambda p: True)
    monkeypatch.delenv("STEWARD_DRIVER_BIT_LEFT_FIX", raising=False)
    assert not esim._bit_left_enabled(planner)
    monkeypatch.setenv("STEWARD_DRIVER_BIT_LEFT_FIX", "1")
    assert esim._bit_left_enabled(planner)
    monkeypatch.setattr(pitched_drive, "enabled", lambda p: False)
    assert not esim._bit_left_enabled(planner)
