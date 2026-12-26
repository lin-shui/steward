"""Shaft length and flat-grasp bit direction for pitched drives."""
from types import SimpleNamespace

import numpy as np
import pytest

from steward.ego import pitched_drive


def _held(length=0.16):
    feature = {"tip": [0.0, -length / 2, 0.0], "head": [0.0, length / 2, 0.0]}
    return SimpleNamespace(id="e:16", state_vars={"toolFeature": SimpleNamespace(value=feature)})


@pytest.fixture(autouse=True)
def _clear(monkeypatch):
    monkeypatch.delenv("STEWARD_PITCHED_TIP_LENGTH_FIX", raising=False)
    monkeypatch.delenv("STEWARD_PITCHED_FLAT_BIT_FIX", raising=False)


def test_refine_is_identity_without_flags():
    off, bit = np.array([0.01, -0.1, 0.02]), np.array([0.0, -0.95, 0.31])
    off2, bit2, notes = pitched_drive._refine_held(_held(), 0.1, off, bit)
    assert np.allclose(off2, off) and np.allclose(bit2, bit) and notes == []


def test_tip_length_uses_half_the_feature_length(monkeypatch):
    monkeypatch.setenv("STEWARD_PITCHED_TIP_LENGTH_FIX", "1")
    centre = np.array([0.02, 0.0, 0.01])
    bit = np.array([0.0, -1.0, 0.0])
    off, bit2, notes = pitched_drive._refine_held(_held(0.16), 0.1, centre + 0.1 * bit, bit)
    assert np.allclose(off, centre + 0.08 * bit) and np.allclose(bit2, bit)
    assert notes and "PITCHED_TIP_LENGTH" in notes[0]


def test_tip_length_ignores_implausible_feature(monkeypatch):
    monkeypatch.setenv("STEWARD_PITCHED_TIP_LENGTH_FIX", "1")
    bit = np.array([0.0, -1.0, 0.0])
    off, _, notes = pitched_drive._refine_held(_held(0.9), 0.1, 0.1 * bit, bit)
    assert np.allclose(off, 0.1 * bit) and notes == []
    no_feature = SimpleNamespace(id="e:16", state_vars={})
    off, _, notes = pitched_drive._refine_held(no_feature, 0.1, 0.1 * bit, bit)
    assert np.allclose(off, 0.1 * bit) and notes == []


def test_flat_bit_drops_the_tool_axis_component(monkeypatch):
    monkeypatch.setenv("STEWARD_PITCHED_FLAT_BIT_FIX", "1")
    centre = np.array([0.0, 0.0, 0.03])
    bit = np.array([0.0, -np.cos(0.2), np.sin(0.2)])
    off, bit2, notes = pitched_drive._refine_held(_held(), 0.08, centre + 0.08 * bit, bit)
    assert np.allclose(bit2, [0.0, -1.0, 0.0])
    assert np.allclose(off, centre + 0.08 * bit2)
    assert "PITCHED_FLAT_BIT" in notes[0]


def test_flat_bit_restores_postures_for_a_tipped_estimate(monkeypatch):
    from steward.assets.cobot import cobot_magic
    from steward.ego.bodies import body_arm
    arm = body_arm("cobot-magic", cobot_magic().to_dict())
    tipped = np.array([0.0, -np.cos(np.radians(10)), -np.sin(np.radians(10))])
    assert not pitched_drive.postures(arm, tipped)
    monkeypatch.setenv("STEWARD_PITCHED_FLAT_BIT_FIX", "1")
    _, bit, _ = pitched_drive._refine_held(_held(), 0.08, 0.08 * tipped, tipped)
    assert pitched_drive.postures(arm, bit)


def test_flat_bit_leaves_a_shaft_along_the_tool_axis(monkeypatch):
    monkeypatch.setenv("STEWARD_PITCHED_FLAT_BIT_FIX", "1")
    bit = np.array([0.0, -0.5, 0.866])
    _, bit2, notes = pitched_drive._refine_held(_held(), 0.08, 0.08 * bit, bit)
    assert np.allclose(bit2, bit) and notes == []
