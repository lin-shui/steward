"""Opt-in, STEWARD_DRIVE_PITCHED: posture for the Cobot Magic Piper."""
import math
from types import SimpleNamespace

import numpy as np

from steward.assets.cobot import cobot_magic
from steward.ego import pitched_drive
from steward.ego.bodies import body_arm


def _arm():
    return body_arm("cobot-magic", cobot_magic().to_dict())


def test_disabled_without_flag(monkeypatch):
    monkeypatch.delenv("STEWARD_DRIVE_PITCHED", raising=False)
    assert not pitched_drive.enabled(SimpleNamespace(arm=_arm()))
    monkeypatch.setenv("STEWARD_DRIVE_PITCHED", "1")
    assert pitched_drive.enabled(SimpleNamespace(arm=_arm()))


def test_bit_on_gripper_left_stands_within_twenty_degrees():
    arm = _arm()
    # Shaft across the fingers, bit along tool -y (the gripper's left with the tool down).
    cands = pitched_drive.postures(arm, np.array([0.0, -1.0, 0.0]))
    assert cands
    pitch, roll, tilt = cands[0]
    assert roll == pytest_approx(-math.pi / 2)
    assert tilt <= 20.0 and abs(tilt - math.degrees(math.pi / 2 - pitch)) < 0.5


def pytest_approx(v):
    import pytest
    return pytest.approx(v, abs=1e-6)


def test_pitch_cap_is_restored():
    arm = _arm()
    before = arm.geometry.wrist_pitch_max
    with pitched_drive.pitch_cap(arm):
        assert arm.geometry.wrist_pitch_max == pitched_drive.PITCH_CAP
    assert arm.geometry.wrist_pitch_max == before


def test_piper_reaches_the_pitched_drive_continuously():
    arm = _arm()
    with arm._lock:
        solved, _ = arm._ik({"lift": 0.99, "reach": 0.28, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}, {})
    start = {"lift": solved[0], **dict(zip(arm.names, solved[1], strict=True))}
    legs = [{"lift": 0.99, "reach": 0.28}, {"reach": 0.58, "wrist_pitch": 1.25}, {"wrist_roll": -math.pi / 2},
            {"lift": 0.91}, {"lift": 0.99}]
    with pitched_drive.pitch_cap(arm):
        assert pitched_drive.path_ok(arm, start, legs, {"lift": 0.99, "reach": 0.28})
