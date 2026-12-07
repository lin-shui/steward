"""A planar arm whose workspace is a table computed from a robot's real kinematics.

A benchmark robot (a 7-DoF arm on a torso lift, say) is driven by its robot port, which solves its own
inverse kinematics for the planar arm's virtual joints (:mod:`steward.ego.arm`). What the planner needs from
Steward's side is only where that arm can hold its grasp point: the box of the kitchen robot's slide is
wrong for such an arm (its lowest reachable height depends on how far out it reaches). A generated profile
(``steward/embodiments/generated/*.yaml``, written by ``steward/tools/embodiment_from_model.py``) carries that
workspace as a bitmap over lift x reach x wrist yaw x wrist roll x wrist pitch, solved on the robot's own model.

:class:`GridArm` answers :meth:`~steward.ego.arm.Arm.reachable` from the bitmap. A point between grid nodes is
reachable only if every surrounding node is; a wrist angle between tabulated ones only if both neighbours are.
Commands and encoder readings pass through unchanged: the port takes virtual joints.
"""

from __future__ import annotations

import base64
import bisect
import math

import numpy as np

from steward.ego.arm import Arm, ArmGeometry

_EPS = 1e-9


def axis_values(spec: list[float]) -> list[float]:
    """The node values of a ``[lo, hi, step]`` grid axis."""
    lo, hi, step = (float(v) for v in spec)
    n = int(round((hi - lo) / step)) + 1
    return [lo + k * step for k in range(n)]


def decode_envelope(envelope: dict) -> tuple[dict[str, list[float]], np.ndarray]:
    """``(axes, bitmap)`` of a profile envelope: axis name -> node values, and a boolean array indexed
    ``[yaw, roll, pitch, reach, lift]``."""
    grid = envelope["grid"]
    axes = {"yaw": [float(v) for v in grid["yaw"]], "roll": [float(v) for v in grid["roll"]],
            "pitch": [float(v) for v in grid["pitch"]], "reach": axis_values(grid["reach"]),
            "lift": axis_values(grid["lift"])}
    shape = tuple(len(axes[k]) for k in ("yaw", "roll", "pitch", "reach", "lift"))
    bits = np.unpackbits(np.frombuffer(base64.b64decode(envelope["reachable"]), dtype=np.uint8))
    if bits.size < math.prod(shape):
        raise ValueError(f"envelope bitmap has {bits.size} bits, grid needs {math.prod(shape)}")
    return axes, bits[:math.prod(shape)].reshape(shape).astype(bool)


def encode_envelope(bitmap: np.ndarray) -> str:
    """The base64 text of a ``[yaw, roll, pitch, reach, lift]`` boolean bitmap (inverse of :func:`decode_envelope`)."""
    return base64.b64encode(np.packbits(np.asarray(bitmap, dtype=bool).ravel()).tobytes()).decode("ascii")


_ANGLE_AXES = ("yaw", "roll", "pitch")


def _bracket(values: list[float], x: float, snap: float = _EPS) -> tuple[int, ...] | None:
    """Indices of the grid nodes around ``x`` (one index within ``snap`` of a node), None outside the axis."""
    i = bisect.bisect_left(values, x)
    near = [k for k in (i - 1, i) if 0 <= k < len(values) and abs(values[k] - x) <= max(snap, _EPS)]
    if near:
        return (min(near, key=lambda k: abs(values[k] - x)),)
    if x < values[0] or x > values[-1]:
        return None
    return (i - 1, i)


class GridArm(Arm):
    """The planar arm of a generated body: geometry and workspace from its profile's ``arms[0]``."""

    tabulated_envelope = True

    def __init__(self, profile: dict, gripper_link: str = "gripper"):
        arm = profile["arms"][0]
        self.axes, self.bitmap = decode_envelope(arm["envelope"])
        # The generator accepted a cell when the tool's axes were within this angle of the cell's; a wrist turn,
        # tip or tilt that close to a tabulated angle is that angle.
        self.angle_tolerance = float(((profile.get("generated") or {}).get("ik") or {}).get("rot_tol_rad", 0.0))
        idx = np.argwhere(self.bitmap)
        if idx.size == 0:
            raise ValueError(f"generated arm of {profile.get('id')!r} has an empty envelope")
        lift, reach = self.axes["lift"], self.axes["reach"]
        yaws = [abs(self.axes["yaw"][i]) for i in set(idx[:, 0])]
        rolls = [abs(self.axes["roll"][i]) for i in set(idx[:, 1])]
        pitches = [self.axes["pitch"][i] for i in set(idx[:, 2])]
        super().__init__(ArmGeometry(
            tool_offset=float(arm["tool_offset"]), lateral=float(arm["lateral"]),
            reach_min=reach[idx[:, 3].min()], reach_max=reach[idx[:, 3].max()],
            lift_min=lift[idx[:, 4].min()], lift_max=lift[idx[:, 4].max()],
            wrist_yaw_max=self._symmetric_cap(self.axes["yaw"], yaws), wrist_roll_max=self._symmetric_cap(
                self.axes["roll"], rolls), gripper=gripper_link, wrist_pitch_max=max(pitches),
            jaw_opening=(profile.get("gripper") or {}).get("openingM")))

    @staticmethod
    def _symmetric_cap(values: list[float], reached: list[float]) -> float:
        """The largest |angle| such that both signs of it are tabulated (an axis tabulated one-sided caps at 0)."""
        caps = [abs(v) for v in values if abs(v) in reached and any(abs(w + v) <= _EPS for w in values)]
        return max(caps) if caps else 0.0

    def reachable(self, lift: float, reach: float, wrist_yaw: float = 0.0, wrist_roll: float = 0.0,
                  wrist_pitch: float = 0.0) -> bool:
        g = self.geometry
        # The geometry's box may be narrower than the table (a port's declaration, ``bodies.with_arm_geometry``).
        if (abs(wrist_yaw) > g.wrist_yaw_max + _EPS or abs(wrist_roll) > g.wrist_roll_max + _EPS
                or not (g.lift_min - _EPS <= lift <= g.lift_max + _EPS)
                or not (g.reach_min - _EPS <= reach <= g.reach_max + _EPS)):
            return False
        brackets = [_bracket(self.axes[k], v, self.angle_tolerance if k in _ANGLE_AXES else _EPS) for k, v in
                    (("yaw", wrist_yaw), ("roll", wrist_roll), ("pitch", wrist_pitch), ("reach", reach), ("lift", lift))]
        if any(b is None for b in brackets):
            return False
        return bool(self.bitmap[np.ix_(*brackets)].all())

    def pitch_for(self, lift: float, reach: float, wrist_yaw: float = 0.0, wrist_roll: float = 0.0) -> float | None:
        return next((p for p in self.axes["pitch"] if self.reachable(lift, reach, wrist_yaw, wrist_roll, p)), None)

    def min_lift_for(self, reach: float, wrist_pitch: float = 0.0, *,
                     wrist_yaw: float = 0.0, lo: float | None = None, hi: float | None = None) -> float | None:
        low = max(self.geometry.lift_min, lo) if lo is not None else self.geometry.lift_min
        high = min(self.geometry.lift_max, hi) if hi is not None else self.geometry.lift_max
        for h in [low] + [v for v in self.axes["lift"] if low < v <= high]:
            if self.reachable(h, reach, wrist_yaw=wrist_yaw, wrist_pitch=wrist_pitch):
                return h
        return None
