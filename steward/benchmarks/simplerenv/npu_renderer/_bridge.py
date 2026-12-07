"""Bounded subprocess protocol between the simulator process and the NPU renderer sidecar."""

import json
import struct
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

RGB = np.dtype("u1")
DEPTH = np.dtype("<f4")
SEG = np.dtype("<i2")


def send_message(stream, payload):
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    stream.write(struct.pack("<I", len(encoded)))
    stream.write(encoded)
    stream.flush()


def read_message(stream):
    raw = stream.read(4)
    if not raw:
        return None
    if len(raw) != 4:
        raise EOFError("Truncated renderer header")
    length, = struct.unpack("<I", raw)
    if not 0 < length < 1 << 22:
        raise ValueError("Invalid renderer packet length")
    raw = stream.read(length)
    if len(raw) != length:
        raise EOFError("Truncated renderer packet")
    response = json.loads(raw)
    if "error" in response:
        raise RuntimeError(response["error"])
    return response


class Bridge:
    """Strictly serial request/response: the caller blocks until the device round trip returns."""

    def __init__(self, command, init, *, wait=True):
        self.command = str(Path(command).resolve())
        self.init = init
        self.cameras = tuple(init["cameras"])
        self.height, self.width = int(init["height"]), int(init["width"])
        pixels = self.height * self.width
        self.lengths = (pixels * 3 * RGB.itemsize, pixels * DEPTH.itemsize, pixels * SEG.itemsize)
        self.spawn_started = perf_counter()
        self.worker = subprocess.Popen(["bash", self.command], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        send_message(self.worker.stdin, init)
        self.spawn_returned = perf_counter()
        self.runtime = None
        self.ready_wait_s = 0.0
        if wait:
            self.await_ready()

    def await_ready(self):
        if self.runtime is not None:
            return self.runtime
        started = perf_counter()
        try:
            self.runtime = read_message(self.worker.stdout)
        except BaseException:
            self.close()
            raise
        self.ready_wait_s = perf_counter() - started
        if not self.runtime or self.runtime.get("ready") is not True:
            self.close()
            raise RuntimeError("Renderer failed to initialize")
        self.setup_s = perf_counter() - self.spawn_started
        return self.runtime

    def render(self, episode, index, poses, views):
        send_message(self.worker.stdin, {"episode": episode, "index": index,
                                         "poses": poses.tolist(), "views": views})
        response = read_message(self.worker.stdout)
        if response is None or (response.get("episode"), response.get("index")) != (episode, index):
            raise RuntimeError(f"Renderer returned no frame or the wrong frame for {episode}/{index}")
        frames = []
        for _ in self.cameras:
            buffers = []
            for size, dtype in zip(self.lengths, (RGB, DEPTH, SEG)):
                data = self.worker.stdout.read(size)
                if len(data) != size:
                    raise EOFError(f"Incomplete camera buffer on {episode}/{index}")
                buffers.append(np.frombuffer(data, dtype=dtype))
            rgb, depth, seg = buffers
            frames.append((rgb.reshape(self.height, self.width, 3),
                           depth.reshape(self.height, self.width),
                           seg.reshape(self.height, self.width)))
        return frames, response["timing"]

    def close(self):
        if self.worker.stdin and not self.worker.stdin.closed:
            self.worker.stdin.close()
        try:
            self.worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.worker.terminate()
            try:
                self.worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
        if self.worker.stdout and not self.worker.stdout.closed:
            self.worker.stdout.close()
