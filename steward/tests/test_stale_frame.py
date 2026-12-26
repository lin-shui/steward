"""Distinguish delayed observations from a new episode."""

from __future__ import annotations

from types import SimpleNamespace

from steward.ego.runtime import EgoRuntime


def _rt(stamp, episode=None):
    return SimpleNamespace(estimator=SimpleNamespace(stamp=stamp), _episode=episode)


def test_an_overtaken_frame_is_stale():
    # The Ego state at t=88.07 received a SAM-segmented frame from t=87.9.
    assert EgoRuntime._stale_frame(_rt(88.07), {"stamp": 87.9})
    assert EgoRuntime._stale_frame(_rt(88.07, "ep-1"), {"stamp": 87.9, "episode": "ep-1"})


def test_a_new_episode_or_a_clock_set_far_back_is_not_stale():
    assert not EgoRuntime._stale_frame(_rt(88.07), {"stamp": 0.1})
    assert not EgoRuntime._stale_frame(_rt(88.07, "ep-1"), {"stamp": 87.9, "episode": "ep-2"})
    assert not EgoRuntime._stale_frame(_rt(88.07), {"stamp": 88.2})


def test_within_a_numbered_episode_a_frame_far_behind_is_still_stale():
    # A remote SAM poll fell more than 5 s behind; the sim numbers every load and reset.
    assert EgoRuntime._stale_frame(_rt(379.4, 3), {"stamp": 371.0, "episode": 3})
    assert not EgoRuntime._stale_frame(_rt(379.4, 3), {"stamp": 0.1, "episode": 4})
    assert not EgoRuntime._stale_frame(_rt(379.4), {"stamp": 371.0})  # no numbering: a clock set back


def test_a_clock_reset_or_change_in_numbering_starts_a_new_episode():
    assert not EgoRuntime._stale_frame(_rt(5.0), {"stamp": 0.0})
    assert not EgoRuntime._stale_frame(_rt(3.0), {"stamp": 2.9, "episode": 7})
    assert not EgoRuntime._stale_frame(_rt(3.0, 7), {"stamp": 2.9})


def test_missing_gripper_data_and_individual_links_are_handled_independently():
    rt = SimpleNamespace(_arm_joints={})
    assert not EgoRuntime._arm_moved(rt, {}, {})
    frame = {"grippers": {"left": {"state": "open"}}}
    assert EgoRuntime._arm_moved(rt, {}, frame)
    assert not EgoRuntime._arm_moved(rt, frame, frame)
    assert EgoRuntime._arm_moved(rt, frame, {**frame, "gripper": {"holding": True}})
