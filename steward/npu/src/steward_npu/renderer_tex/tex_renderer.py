"""mujoco.Renderer-compatible adapter that renders live MuJoCo scenes with the T2 NPU worker."""

import atexit
import json
import os
import subprocess
import sys
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path

import mujoco
import numpy as np

from . import protocol, scene_export

_ORIGINAL = mujoco.Renderer
_lock = threading.RLock()
_worker = None
_loaded = set()  # scene keys resident in the current worker
_models = {}  # id(model) -> (model, static signature, {dynamic signature: SceneExport})
_blocks = {}  # pixel count -> shared memory block


class _Worker:
    def __init__(self):
        device = os.environ.get("NPU_DEVICE")
        if device is None or not device.isdecimal():
            raise RuntimeError("NPU_DEVICE must name one physical NPU card index")
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = device
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        python = os.environ.get("STEWARD_NPU_TEX_PYTHON") or os.environ.get("STEWARD_NPU_PYTHON") or sys.executable
        started = time.perf_counter()
        self.owner_pid = os.getpid()
        self.process = subprocess.Popen([python, "-m", "steward_npu.renderer_tex.worker"], env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.spawn_s = time.perf_counter() - started

    def request(self, message):
        try:
            protocol.send(self.process.stdin, message)
            reply = protocol.receive(self.process.stdout)
        except (BrokenPipeError, EOFError, OSError) as error:
            raise RuntimeError("NPU tex render worker exited") from error
        if not reply.get("ok"):
            raise RuntimeError("NPU tex renderer: " + reply.get("error", "unknown error"))
        return reply

    def alive(self):
        return self.process.poll() is None

    def close(self):
        process = self.process
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()


def _cull():
    """Back-face culling like MuJoCo's OpenGL renderer (1, default) or none (0)."""
    value = os.environ.get("STEWARD_NPU_TEX_CULL", "1")
    if value not in ("0", "1"):
        raise ValueError("STEWARD_NPU_TEX_CULL must be 0 or 1")
    return float(value)


def _get_worker():
    global _worker
    # A worker belongs to the process that started it; a forked child starts its own.
    if _worker is None or _worker.owner_pid != os.getpid() or not _worker.alive():
        _loaded.clear()
        _worker = _Worker()
    return _worker


def _block(pixels):
    block = _blocks.get(pixels)
    if block is None:
        block = shared_memory.SharedMemory(create=True, size=pixels * 15)  # rgb 3 + depth 4 + segmentation 8 bytes
        _blocks[pixels] = block
    return block


def _scene_for(model, option):
    entry = _models.get(id(model))
    if entry is None or entry[0] is not model:
        entry = (model, scene_export.static_signature(model), {})
        _models[id(model)] = entry
    _, static_key, exports = entry
    dynamic = scene_export.dynamic_signature(model, option)
    export = exports.get(dynamic)
    if export is None:
        export = scene_export.export_model(model, option, static_key=static_key)
        exports[dynamic] = export
    return export


def clear_scene_cache():
    """Release all exported World models and device scenes between independent previews."""
    with _lock:
        _loaded.clear()
        _models.clear()
        if _worker is not None and _worker.owner_pid == os.getpid() and _worker.alive():
            _worker.request({"op": "clear"})


def shutdown_worker():
    global _worker
    with _lock:
        worker, _worker = _worker, None
        _loaded.clear()
        if worker is not None:
            worker.close()
        for block in _blocks.values():
            block.close()
            try:
                block.unlink()
            except FileNotFoundError:
                pass
        _blocks.clear()


atexit.register(shutdown_worker)


class TexNpuRenderer:
    """Drop-in for ``mujoco.Renderer``: RGB (unlit textured clay), depth and segmentation."""

    def __init__(self, model, height=240, width=320, max_geom=10000, font_scale=None):
        self._model = model
        self._height = int(height)
        self._width = int(width)
        self._scene = mujoco.MjvScene(model, maxgeom=max_geom)
        self._scene_option = mujoco.MjvOption()
        self._mode = 0
        self._data = None
        self._option = self._scene_option
        self._buffers = None
        self._handed_out = set()
        self._closed = False
        self.last_timing = None

    @property
    def scene(self):
        return self._scene

    @property
    def model(self):
        return self._model

    @property
    def width(self):
        return self._width

    @property
    def height(self):
        return self._height

    def update_scene(self, data, camera=-1, scene_option=None):
        _ORIGINAL.update_scene(self, data, camera, scene_option)
        self._data = data
        self._option = scene_option or self._scene_option
        self._buffers = None

    def enable_depth_rendering(self):
        self._mode = 1

    def disable_depth_rendering(self):
        self._mode = 0

    def enable_segmentation_rendering(self):
        self._mode = 2

    def disable_segmentation_rendering(self):
        self._mode = 0

    def render(self, *, out=None):
        with _lock:
            if self._closed:
                raise RuntimeError("Renderer closed")
            if self._data is None:
                raise RuntimeError("update_scene must be called before render")
            if self._buffers is None:
                self._buffers = self._render_all()
                self._handed_out = set()
            result = self._buffers[self._mode]
            if out is not None:
                np.copyto(out, result)
                return out
            # Like mujoco.Renderer, every call returns an array the caller owns: the first
            # request of each mode gets the frame buffer itself, later ones a copy.
            if self._mode in self._handed_out:
                return result.copy()
            self._handed_out.add(self._mode)
            return result

    def _render_all(self):
        started = time.perf_counter()
        export = _scene_for(self._model, self._option)
        exported = time.perf_counter()
        worker = _get_worker()
        load = None
        if export.key not in _loaded:
            load = worker.request({"op": "load", "key": export.key, "pack": str(export.pack),
                                   "texpack": str(export.texpack), "entities": len(export.ent_bodies)})["timing"]
            _loaded.add(export.key)
        loaded = time.perf_counter()
        intrinsics, world_from_camera, near, far = scene_export.camera_from_scene(self._scene, self._width, self._height)
        pixels = self._width * self._height
        block = _block(pixels)
        reply = worker.request({"op": "render", "key": export.key,
                                "poses": scene_export.entity_poses(self._data, export.ent_bodies),
                                "intrinsics": intrinsics, "world_from_camera": world_from_camera,
                                "near": near, "far": far, "width": self._width, "height": self._height,
                                "cull": _cull(),
                                "shm": block.name})
        h, w = self._height, self._width
        rgb = np.ndarray((h, w, 3), np.uint8, block.buf, 0).copy()
        depth = np.ndarray((h, w), np.float32, block.buf, pixels * 3).copy()
        seg = np.ndarray((h, w, 2), np.int32, block.buf, pixels * 7).copy()
        done = time.perf_counter()
        self.last_timing = {"export_s": exported - started, "export_from_cache": export.from_cache,
                            "worker_load": load, "worker": reply["timing"], "frame_s": done - loaded,
                            "adapter_wall_s": done - started, "width": w, "height": h}
        recording = os.environ.get("STEWARD_OPERATOR_RECORD_DIR")
        if recording:
            with (Path(recording).parent / "npu_tex_render_timing.jsonl").open("a") as f:
                f.write(json.dumps(self.last_timing) + "\n")
        return rgb, depth, seg

    def close(self):
        self._closed = True
        self._buffers = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def install():
    if os.environ.get("STEWARD_RENDER_BACKEND") != "npu_tex":
        raise RuntimeError("STEWARD_RENDER_BACKEND=npu_tex required")
    mujoco.Renderer = TexNpuRenderer
    # Start the worker and wait for its torch_npu/CANN import (several seconds) here, before
    # Steward starts, so it does not delay the first frame, which may be requested by a mission
    # thread that waits only 10 s for the main thread to render.
    if os.environ.get("STEWARD_NPU_TEX_EAGER", "1") != "0" and os.environ.get("NPU_DEVICE", "").isdecimal():
        with _lock:
            _get_worker().request({"op": "ping"})
