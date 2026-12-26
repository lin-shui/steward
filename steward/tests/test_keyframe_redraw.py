"""A discarded segmented keyframe releases its slot without cancelling a newer frame."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import steward.ego.runtime as runtime
from steward.ego.runtime import EgoRuntime

MAX_S = 30.0  # STEWARD_SAM_KEYFRAME_THROTTLE max_s: a robot standing still is segmented this often


class Rt:
    """The parts of EgoRuntime that ``_poll_once`` touches, around the real poll, stale and redraw code."""

    _poll_once = EgoRuntime._poll_once
    _fuse_camera_frames = EgoRuntime._fuse_camera_frames
    _stale_frame = EgoRuntime._stale_frame
    _new_episode = EgoRuntime._new_episode
    _redraw_stale_keyframe = EgoRuntime._redraw_stale_keyframe

    def __init__(self):
        self.frames, self.during_segment = [], []
        self.fused, self.body, self.segmented = [], [], []
        self.link = SimpleNamespace(sensors=lambda: self.frames.pop(0), rgbd=lambda camera: {"camera": camera})
        self.executor = SimpleNamespace(_keyframed=False)
        self.perception_mode = "rgbd-segmenter"
        self._lock = threading.Lock()
        self._keyframe, self._episode = {}, 7
        self.config = SimpleNamespace(depth_join=0.0)
        self.segmentation = {"frames": 0, "cached": 0, "skipped": 0, "failures": 0, "lastSeconds": None, "lastError": None}
        est = SimpleNamespace(stamp=0.0)
        est.update_body = lambda frame: (self.body.append(frame["stamp"]), setattr(est, "stamp", frame["stamp"]))
        est.update_rgbd = lambda rgbd, defer=None: (self.fused.append(rgbd["header"]["stamp"]),
                                                    setattr(est, "stamp", rgbd["header"]["stamp"]))
        self.estimator = est

    def _cameras(self, frame):
        return ["head_camera"]

    def _keyframe_due(self, frame, camera):
        last = self._keyframe.get(camera)
        return last is None or frame["stamp"] - last["stamp"] >= MAX_S

    def _idle_near_frame(self, rgbd):
        return False

    def _perception_rows(self, rgbd):
        return 1

    def _segment(self, pairs):
        for rgbd, _whole in pairs:
            self._keyframe[rgbd["camera"]] = rgbd["header"]  # as EgoRuntime._segment: booked before the request
            self.segmented.append(rgbd["header"]["stamp"])
        while self.during_segment:  # the perception loop polls while the segmenter works
            self.frames.insert(0, self.during_segment.pop(0))
            self._poll_once()
        for rgbd, _whole in pairs:
            rgbd["mask"] = "mask"
        return True

    def _handoff(self, rgbd, frames):
        return None

    def _look_at_faces(self, full):
        pass

    def _publish_view_scene(self):
        pass

    def _keep_motion_belief(self):
        pass

    def _localization_frames(self, frame, frames):
        return []

    def _advance_localization(self, frame, frames):
        pass

    def _feedback_header(self, frame):
        return frame

    def _feedback_frame(self, rgbd):
        return rgbd

    def _restart(self):
        raise AssertionError("an overtaken frame must not restart the Ego state")


def _frame(stamp):
    return {"stamp": stamp, "episode": 7, "imaging": "rgbd", "masks": False, "cameras": [{"id": "head_camera"}]}


def _patch(monkeypatch, rt):
    frames = {}

    def decode(raw):
        # the header of the frame this poll read: the newest one handed out
        return {"camera": raw["camera"], "mask": None, "header": frames["last"]}

    sensors = rt.link.sensors

    def tracked():
        frames["last"] = sensors()
        return frames["last"]

    rt.link.sensors = tracked
    monkeypatch.setattr(runtime, "decode_rgbd", decode)
    monkeypatch.setattr(runtime, "decimated", lambda rgbd, rows, join: rgbd)


def _skill_poll_loses_its_keyframe(monkeypatch):
    rt = Rt()
    _patch(monkeypatch, rt)
    rt.frames = [_frame(100.0)]
    rt._poll_once()  # the loop's own keyframe: nothing overtakes it
    assert rt.fused == [100.0]
    # A skill's screw_holes poll at t=131 draws the next keyframe; while the segmenter works the loop polls at
    # t=131.4, has no keyframe due and only follows the body.
    rt.frames, rt.during_segment = [_frame(131.0)], [_frame(131.4)]
    rt._poll_once()
    assert rt.segmented == [100.0, 131.0] and rt.body == [131.4]
    assert rt.fused == [100.0]  # the segmented frame of t=131 was dropped as stale
    rt.frames = [_frame(131.8)]
    rt._poll_once()  # the loop's next poll
    return rt


def test_the_next_poll_draws_the_view_again(monkeypatch):
    rt = _skill_poll_loses_its_keyframe(monkeypatch)
    assert rt.segmented == [100.0, 131.0, 131.8] and rt.fused == [100.0, 131.8]
    assert rt.segmentation["redrawn"] == 1


def test_a_keyframe_fused_in_time_is_untouched(monkeypatch):
    rt = Rt()
    _patch(monkeypatch, rt)
    rt.frames = [_frame(100.0), _frame(100.4), _frame(130.0)]
    rt._poll_once(), rt._poll_once(), rt._poll_once()
    assert rt.fused == [100.0, 130.0] and rt.body == [100.4] and "redrawn" not in rt.segmentation


def test_a_slot_booked_by_a_newer_keyframe_is_kept():
    rt = Rt()
    rt.estimator.stamp = 140.0
    newer = {"stamp": 139.0}
    rt._keyframe["head_camera"] = newer
    rt._redraw_stale_keyframe(_frame(131.0), [({"camera": "head_camera", "header": {"stamp": 131.0}}, None)])
    assert rt._keyframe["head_camera"] is newer and "redrawn" not in rt.segmentation


def test_an_unbooked_camera_leaves_other_slots_alone():
    rt = Rt()
    header = {"stamp": 131.0}
    rt._keyframe["head_camera"] = header
    rt._redraw_stale_keyframe(_frame(131.0), [({"camera": "wide_camera", "header": header}, None)])
    assert rt._keyframe == {"head_camera": header} and "redrawn" not in rt.segmentation
