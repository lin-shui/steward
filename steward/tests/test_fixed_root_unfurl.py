"""A fixed root's unfurl extends at a lift its arm table holds and never steps the base in."""
from __future__ import annotations

import math

import pytest

from steward.ego.bodies import _generated_config
from steward.ego.grid_arm import GridArm
from steward.ego.motion_errors import SkillFailed
from steward.ego.motion_policy import PlanarMotionPolicy
from steward.ego.runtime import RuntimeConfig

from test_fixed_root import _fixed


class _TableArm:
    """A driver whose arm follows a lift/reach command only where the arm table holds it."""

    def __init__(self, profile, lift, reach, stuck=False):
        self.arm = GridArm(profile)
        self.config = _generated_config(profile, RuntimeConfig()).motion
        self.joints = {"lift": lift, "reach": reach, "wrist_pitch": 0.0}
        self._setpoints = {}
        self.stamp = 0.0
        self.stuck = stuck
        self.lifts, self.base_moves = [], []

    def _state(self):
        return {"joints": dict(self.joints), "armResting": False, "stamp": self.stamp,
                "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}}

    def _tick(self):
        self.stamp += 0.5
        return self._state()

    def _wait(self, _s):
        self.stamp += _s

    def _reach_to(self, xy):
        return math.hypot(*xy)

    def _move(self, lift, reach):
        self.lifts.append(lift)
        if self.arm.reachable(lift, reach) and not (self.stuck and reach > self.joints["reach"]):
            self.joints.update(lift=lift, reach=reach)
            return True
        return False

    def _command(self, cmd):
        self._move(cmd.get("lift", self.joints["lift"]), cmd.get("reach", self.joints["reach"]))

    def _set_joint(self, name, value, **_kw):
        target = dict(self.joints, **{name: value})
        if not self._move(target["lift"], target["reach"]):
            raise SkillFailed(f"joint {name} did not reach {value:.3f}")

    def _translate_to(self, *a):
        self.base_moves.append(a)

    def _align_lateral(self, _xy):
        pass


def test_the_table_lifts_are_carried_to_the_motion_config():
    cfg = _generated_config(_fixed(lambda reach, lift: lift > 1.01), RuntimeConfig()).motion
    rows = dict(cfg.held_lifts)
    assert rows and all(max(lifts) <= 1.01 for lifts in rows.values())
    assert _generated_config(_fixed(), RuntimeConfig()).motion.held_lifts
    from test_grid_arm import grid_profile
    assert _generated_config(grid_profile(), RuntimeConfig()).motion.held_lifts == ()


def test_the_unfurl_extends_at_a_lift_the_table_holds_at_the_target():
    # Above 0.90 m the table holds nothing beyond a 0.50 m reach: the stow lift (1.00 m) cannot carry the tip there.
    hole = lambda reach, lift: lift > 1.01 or (reach > 0.50 and lift > 0.90)
    driver = _TableArm(_fixed(hole), lift=1.00, reach=0.45)
    PlanarMotionPolicy().unfurl(driver, [0.55, 0.0])
    assert driver.joints["reach"] == pytest.approx(0.55, abs=0.04)
    assert driver.joints["lift"] <= 0.90 + 1e-9
    assert all(lift <= 1.01 for lift in driver.lifts)
    assert driver.base_moves == []


def test_a_fixed_root_unfurl_that_cannot_extend_fails_without_moving_the_base():
    driver = _TableArm(_fixed(lambda reach, lift: lift > 1.01), lift=1.00, reach=0.45, stuck=True)
    with pytest.raises(SkillFailed, match="root is fixed"):
        PlanarMotionPolicy().unfurl(driver, [0.60, 0.0])
    assert driver.base_moves == []


def test_a_fixed_root_does_not_move_its_base_to_restore_the_planned_reach():
    from types import SimpleNamespace
    from steward.ego.skills import MotionConfig, SkillExecutor

    moves = []
    me = SimpleNamespace(config=MotionConfig(fixed_root=True), _reach_to=lambda xy: 0.56,
                         _state=lambda: {"odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}},
                         _translate_to=lambda *a, **k: moves.append(a))
    SkillExecutor._restore_planned_reach(me, {"reach": 0.40}, [0.56, 0.0])
    assert moves == []
    me.config = MotionConfig()
    SkillExecutor._restore_planned_reach(me, {"reach": 0.40}, [0.56, 0.0])
    assert moves
