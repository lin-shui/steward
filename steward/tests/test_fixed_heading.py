"""A fixed root that cannot turn either (``fixed_heading``): the arm's line is the one the robot stands with. A target on
that line is worked from here at the standing heading; one off it, a turn, or a turning alignment is refused."""
from __future__ import annotations

import pytest

from steward.ego.bodies import robot_model
from steward.ego.esim import Esim, EsimConfig
from steward.ego.grid_arm import GridArm

from test_fixed_root import _fixed, _near_cup


def _esim(heading=True):
    return Esim(robot_model("steward-bot"), config=EsimConfig(fixed_root=True, fixed_heading=heading),
                arm=GridArm(_fixed()))


def test_a_target_on_the_arm_line_is_picked_at_the_standing_heading():
    out = _esim().predict(_near_cup(0.50, 0.0), "pick", {"target": "e:3"})
    assert out["feasible"], out.get("issues")
    plan = out["plan"]
    assert plan["yaw"] == pytest.approx(0.0, abs=1e-9)
    assert plan["dock"][:2] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert plan["reach"] == pytest.approx(0.5, abs=0.02)


def test_a_target_off_the_arm_line_is_refused_not_turned_to():
    es = _near_cup(0.40, 0.30)
    assert _esim(heading=False).predict(es, "pick", {"target": "e:3"})["feasible"]
    out = _esim().predict(es, "pick", {"target": "e:3"})
    assert not out["feasible"]
    assert "cannot move or turn" in " ".join(out.get("issues", [])) + str(out.get("reason", ""))


def test_navigate_cannot_turn_a_fixed_heading():
    es = _near_cup(0.50, 0.0)
    esim = _esim()
    assert not esim.predict(es, "navigate", {"x": 0.0, "y": 0.0, "yaw": 1.0})["feasible"]
    still = esim.predict(es, "navigate", {"x": 0.0, "y": 0.0, "yaw": 0.0})
    assert still["feasible"], still.get("issues")


def test_the_skills_refuse_a_turn_and_only_check_the_line():
    from types import SimpleNamespace
    from steward.ego.skills import MotionConfig, SkillExecutor, SkillFailed

    cfg = MotionConfig(fixed_root=True, fixed_heading=True)
    me = SimpleNamespace(config=cfg)
    SkillExecutor._hold_heading(me, cfg.yaw_tol / 2)
    with pytest.raises(SkillFailed, match="cannot turn"):
        SkillExecutor._hold_heading(me, 0.5)
    turns = []
    me = SimpleNamespace(config=cfg, _turn_to=turns.append, _hold_heading=lambda d: SkillExecutor._hold_heading(me, d),
                         _state=lambda: {"odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "armLateral": 0.0})
    SkillExecutor._align_by_turning(me, [0.5, cfg.fixed_heading_capture / 2])
    assert turns == []
    with pytest.raises(SkillFailed, match="cannot turn"):
        SkillExecutor._align_by_turning(me, [0.4, 0.3])
    assert turns == []


def test_a_fixed_heading_is_told_to_the_model():
    from steward.ego.identity import EgoIdentity

    ident = EgoIdentity.create("r", "b", fixed_base=True, fixed_heading=True)
    data = ident.to_dict()
    assert data["fixedBase"] is True and data["fixedHeading"] is True
    assert "fixedHeading" not in EgoIdentity.create("r", "b", fixed_base=True).to_dict()
