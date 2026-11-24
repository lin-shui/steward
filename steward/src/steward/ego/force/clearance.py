"""Measure the distance a hand's pose keeps from the parts, along a whole segment.

A pose can be reachable and still sweep through the work: a tool hanging below the pinch point
traces an arc while the hand travels in a straight line, and a step-by-step IK call never asks what
that arc passes through. This module answers the question a planner needs — *how close does the
hand or its tool come to the parts at every point of this path* — with MuJoCo's geometry distances,
without stepping the physics.

The model under test is the scene itself (the IK model carries only the robot), so the arm's joints
are written into the simulation, evaluated, and put back.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import mujoco
import numpy as np


def hand_geoms(sim, robot: str, arm: str, *, tool: str | None = None) -> list[int]:
    """The geoms of one hand: its palm and fingers, plus a held tool when named."""
    names = sim.build.names[robot].bodies
    links = [f'{arm}_link6', f'{arm}_link7', f'{arm}_link8']
    bodies = {mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, names[link])
              for link in links if link in names}
    if tool is not None:
        bodies |= {int(sim.model.geom_bodyid[geom]) for geom in range(sim.model.ngeom)
                   if sim._body_entity.get(int(sim.model.geom_bodyid[geom])) == tool}
    return [geom for geom in range(sim.model.ngeom)
            if int(sim.model.geom_bodyid[geom]) in bodies]


def part_geoms(sim, entities) -> list[int]:
    """The geoms of the scene entities a path must stay clear of."""
    ids = {entities} if isinstance(entities, str) else set(entities)
    return [geom for geom in range(sim.model.ngeom)
            if sim._body_entity.get(int(sim.model.geom_bodyid[geom])) in ids]


def _address(sim, robot: str, joint: str) -> int:
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, f'{robot}::{joint}')
    if jid < 0:
        raise KeyError(f'{robot}::{joint} is not a joint of this scene')
    return int(sim.model.jnt_qposadr[jid])


@contextmanager
def _posed(sim, robot: str, names, joints):
    """Evaluate the scene with the arm's joints set, then put the simulation back."""
    qpos = np.array(sim.data.qpos, dtype=float)
    qvel = np.array(sim.data.qvel, dtype=float)
    try:
        for name, value in zip(names, joints, strict=True):
            sim.data.qpos[_address(sim, robot, name)] = float(value)
        mujoco.mj_forward(sim.model, sim.data)
        yield
    finally:
        sim.data.qpos[:] = qpos
        sim.data.qvel[:] = qvel
        mujoco.mj_forward(sim.model, sim.data)


def distance(sim, first, second, *, max_m: float = 0.5) -> float:
    """Smallest distance between two geom sets, capped at ``max_m``."""
    best = max_m
    for geom_a in first:
        for geom_b in second:
            if geom_a == geom_b:
                continue
            dist = float(mujoco.mj_geomDistance(sim.model, sim.data, geom_a, geom_b, max_m, None))
            if dist < best:
                best = dist
    return best


def at_pose(sim, robot: str, names, joints, hand, parts, *, max_m: float = 0.5) -> float:
    """Clearance between the hand and the parts with the arm in ``joints``."""
    with _posed(sim, robot, names, joints):
        return distance(sim, hand, parts, max_m=max_m)


@dataclass(frozen=True)
class Sweep:
    """The closest approach along a straight move in joint space."""

    clearance_m: float
    at: float

    def to_dict(self) -> dict:
        """JSON-safe form for a report."""
        return {'clearanceM': round(self.clearance_m, 4), 'atFraction': round(self.at, 3)}


def clear_hand(sim, robot: str, names, start, end, hand, parts, *, samples: int = 8,
               max_m: float = 0.5) -> Sweep:
    """The closest the hand comes to the parts while moving from ``start`` to ``end``.

    The move is sampled along the straight line between two joint vectors, which is what commanding
    a joint target does. A caller compares the result with the clearance it needs and leaves the
    pose alone when it is too small.
    """
    first = np.asarray(start, float)
    last = np.asarray(end, float)
    worst, at = max_m, 0.0
    for index in range(samples + 1):
        fraction = index / samples
        measured = at_pose(sim, robot, names, first + (last - first) * fraction, hand, parts,
                           max_m=max_m)
        if measured < worst:
            worst, at = measured, fraction
    return Sweep(clearance_m=worst, at=at)
