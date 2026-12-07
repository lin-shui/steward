"""A robot port can declare the planar-arm envelope its real arm holds (``GET /identity`` "arm"); the ESim then
plans only grasps and releases inside it. Without a declaration nothing changes."""
from __future__ import annotations

import pytest

from steward.ego.bodies import declared_arm, prepare_body, robot_model, with_arm_envelope
from steward.ego.esim import Esim
from steward.ego.runtime import RuntimeConfig


def test_declared_arm_is_validated():
    assert declared_arm(None) is None
    assert declared_arm({"robotId": "r"}) is None
    assert declared_arm({"arm": {"lift": [0.4, 1.28]}}) == {"lift": [0.4, 1.28]}
    assert declared_arm({"arm": {"lift": [0.4, 1.28], "reach": [0.08, 0.6]}}) == {"lift": [0.4, 1.28], "reach": [0.08, 0.6]}
    for bad in ({}, [0.4, 1.2], {"lift": [1.2, 0.4]}, {"lift": [-0.1, 1.0]}, {"reach": [0.1]}, {"lift": [0.4, float("nan")]}):
        with pytest.raises(ValueError):
            declared_arm({"arm": bad})


@pytest.mark.parametrize("body", ["steward-bot", "cobot-magic"])
def test_registered_bodies_keep_their_envelope(body):
    assert prepare_body(body).config == prepare_body(body, arm_envelope=declared_arm({"robotId": "r"})).config


def test_envelope_only_narrows():
    cfg = RuntimeConfig()
    narrowed = with_arm_envelope(cfg, {"lift": [0.40, 2.0], "reach": [0.0, 0.60]})
    assert (narrowed.esim.lift_min, narrowed.esim.lift_max) == (0.40, cfg.esim.lift_max)
    assert (narrowed.esim.reach_min, narrowed.esim.reach_max) == (cfg.esim.reach_min, 0.60)
    with pytest.raises(ValueError):
        with_arm_envelope(cfg, {"lift": [1.5, 2.0]})


def test_esim_uses_the_declared_envelope():
    setup = prepare_body("steward-bot", arm_envelope={"lift": [0.40, 1.28]})
    esim = Esim(robot_model("steward-bot"), setup.config.esim)
    assert esim.lift_min == 0.40
    default = Esim(robot_model("steward-bot"), prepare_body("steward-bot").config.esim)
    assert default.lift_min == RuntimeConfig().esim.lift_min
