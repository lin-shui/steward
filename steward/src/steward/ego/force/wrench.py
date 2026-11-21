"""Contact wrenches read from MuJoCo for the force harness.

A model cannot read a force curve; a harness can read one and report a few physical quantities.
This module is the reading half: the wrench contacts exert on one entity, in world coordinates
about the entity's root body centre of mass, including friction. Callers that need a *delta*
(tool load without the hand's own weight, insertion load without the part's weight) tare first
in free space and read the change, because absolute values drift with pose and contact history.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

GRAVITY = 9.81


@dataclass(frozen=True)
class Wrench:
    """Total contact wrench on one entity at one simulation instant, world frame about its root body."""

    force: np.ndarray
    torque: np.ndarray
    seconds: float
    contacts: int

    def along(self, axis) -> float:
        """Signed force component along a world-frame direction, in newtons."""
        return float(np.asarray(axis, float) @ self.force)

    @property
    def magnitude(self) -> float:
        """Length of the force, in newtons."""
        return float(np.linalg.norm(self.force))


@dataclass(frozen=True)
class TaredWrench:
    """A wrench minus the free-space reading taken earlier in the same episode."""

    force: np.ndarray
    torque: np.ndarray
    seconds: float
    contacts: int

    def along(self, axis) -> float:
        """Signed force component along a world-frame direction, in newtons."""
        return float(np.asarray(axis, float) @ self.force)

    @property
    def magnitude(self) -> float:
        """Length of the force, in newtons."""
        return float(np.linalg.norm(self.force))


def root_body(sim, entity: str) -> int:
    """MuJoCo body id of an entity's root link; raises ``KeyError`` for an unknown entity."""
    link = next(iter(sim.build.names[entity].bodies.values()))
    body = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, link)
    if body < 0:
        raise KeyError(f"entity {entity!r} has no body {link!r}")
    return int(body)


def body_axes(sim, entity: str) -> np.ndarray:
    """World-frame columns of the root body's rotation: local x, y, z of the entity."""
    return np.asarray(sim.data.xmat[root_body(sim, entity)], float).reshape(3, 3)


def contact_wrench(sim, entity: str, against=frozenset()) -> Wrench:
    """Wrench that contacts with ``against`` (every other entity when empty) exert on ``entity``.

    :param sim: a running WorldSim; only its model and data are read.
    :param entity: World State entity id receiving the force.
    :param against: entity ids whose contacts count; empty counts every contact.
    :returns: the summed contact wrench and the number of contributing contacts.
    """
    body = root_body(sim, entity)
    centre = np.asarray(sim.data.xpos[body], float)
    force = np.zeros(3)
    torque = np.zeros(3)
    result = np.zeros(6, dtype=np.float64)
    contacts = 0
    for index in range(sim.data.ncon):
        contact = sim.data.contact[index]
        first = sim._body_entity.get(int(sim.model.geom_bodyid[contact.geom1]))
        second = sim._body_entity.get(int(sim.model.geom_bodyid[contact.geom2]))
        if entity == first:
            other, sign = second, -1.0
        elif entity == second:
            other, sign = first, 1.0
        else:
            continue
        if against and other not in against:
            continue
        mujoco.mj_contactForce(sim.model, sim.data, index, result)
        if result[0] <= 0:
            continue
        # contact.frame holds the contact normal in its first three entries, pointing from geom1
        # to geom2; the normal force pushes geom2 along +normal and geom1 along -normal.
        pull = sign * result[0] * np.asarray(contact.frame[:3], float)
        force += pull
        torque += np.cross(np.asarray(contact.pos, float) - centre, pull)
        contacts += 1
    return Wrench(force=force, torque=torque, seconds=float(sim.data.time), contacts=contacts)


class WrenchChannel:
    """Reads one entity's contact wrench and reports changes from a free-space tare.

    Tare while the tool or part touches nothing: every later reading is then the load the task
    applied, without the hand's own weight or the reference pose's history.
    """

    def __init__(self, sim, entity: str, against=frozenset()):
        self.sim = sim
        self.entity = entity
        self.against = frozenset(against)
        self.reference: Wrench | None = None

    def tare(self) -> Wrench:
        """Record the current wrench as the zero point and return it."""
        self.reference = contact_wrench(self.sim, self.entity, self.against)
        return self.reference

    def read(self) -> TaredWrench:
        """Current wrench minus the tare; without a tare the reading is absolute."""
        sample = contact_wrench(self.sim, self.entity, self.against)
        reference = self.reference
        force = sample.force - (reference.force if reference else 0.0)
        torque = sample.torque - (reference.torque if reference else 0.0)
        return TaredWrench(force=force, torque=torque, seconds=sample.seconds, contacts=sample.contacts)
