"""Where a press gets its contact signal, and what to do when the arm cannot sense force.

The twin has no torque sensing: on hardware there is no wrist force/torque reading, so a press
cannot terminate on a measured newton. Three sources cover the cases this repository runs in:

``ContactForceSource``
    Sums the MuJoCo contact forces on the hand's bodies. This is the simulator's ground truth, so it
    is only available in simulation; it is what the numbers in the workshop transcripts come from.

``WristFtSource``
    Projects a six-axis wrench (newtons and newton-metres) from a real wrist sensor onto the press
    axis. A robot with a Bota/ATI/Robotiq sensor passes its own reader here and everything above
    stops caring which sensor it is.

``StallSource``
    For an arm without torque sensing, like the Piper: contact is inferred from motion. If the
    commanded descent keeps going but the measured pinch point stops following, the hand has met
    something. It is coarse and it cannot report a force, but every joint-encoder robot has it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import numpy as np

CONTACT_FLOOR_N = 0.08
"""A force source that reads above this has touched something."""


@dataclass(frozen=True)
class Reading:
    """One sample of the contact signal: a force when measurable, and where the number came from."""

    force_n: float | None
    source: str

    @property
    def measurable(self) -> bool:
        """Whether a force in newtons is available at all."""
        return self.force_n is not None

    @property
    def touched(self) -> bool:
        """Whether the reading shows contact (a stall source says so in its own way)."""
        return self.force_n is not None and self.force_n > CONTACT_FLOOR_N


class ForceSource(Protocol):
    """What a press needs from a force source."""

    name: str

    def measure(self) -> Reading:
        """The current contact signal."""

    def observe(self, commanded_z: float, measured_z: float) -> None:
        """Feed the commanded and measured height; stall sources need it, force sources ignore it."""

    def blocked(self) -> bool:
        """Whether the arm is pushing into something it cannot move (stall sources only)."""


@dataclass
class ContactForceSource:
    """Sum of the contact forces on the hand's own bodies, in newtons (simulation only)."""

    sim: object
    bodies: set[int]
    name: str = field(default='contact-force', init=False)

    def measure(self) -> Reading:
        """Total normal contact force on the hand, straight from the physics engine."""
        import mujoco

        total = 0.0
        result = np.zeros(6, dtype=np.float64)
        for index in range(self.sim.data.ncon):
            contact = self.sim.data.contact[index]
            first = int(self.sim.model.geom_bodyid[contact.geom1])
            second = int(self.sim.model.geom_bodyid[contact.geom2])
            if first in self.bodies or second in self.bodies:
                mujoco.mj_contactForce(self.sim.model, self.sim.data, index, result)
                total += max(0.0, float(result[0]))
        return Reading(force_n=float(total), source=self.name)

    def observe(self, commanded_z: float, measured_z: float) -> None:
        """Nothing to track: the force is read directly."""

    def blocked(self) -> bool:
        """A force source never reports a stall."""
        return False


@dataclass
class WristFtSource:
    """A six-axis wrist sensor on the real robot, projected onto the press direction."""

    read: Callable[[], Sequence[float]]
    axis: Sequence[float] = (0.0, 0.0, -1.0)
    name: str = field(default='wrist-ft', init=False)

    def measure(self) -> Reading:
        """The force part of the wrench along ``axis``, in newtons."""
        wrench = np.asarray(self.read(), dtype=float)
        if wrench.shape[0] < 3:
            raise ValueError('a wrist wrench needs at least three force components')
        direction = np.asarray(self.axis, dtype=float)
        direction = direction / float(np.linalg.norm(direction))
        return Reading(force_n=float(abs(wrench[:3] @ direction)), source=self.name)

    def observe(self, commanded_z: float, measured_z: float) -> None:
        """Nothing to track: the sensor is read directly."""

    def blocked(self) -> bool:
        """A wrist sensor never reports a stall."""
        return False


@dataclass
class StallSource:
    """Contact inferred from motion: a descent that stops following its command has hit something."""

    window_s: float = 0.4
    progress_m: float = 0.0005
    name: str = field(default='stall', init=False)
    _samples: deque = field(default_factory=lambda: deque(maxlen=64), init=False, repr=False)

    def measure(self) -> Reading:
        """No force is available; report it as unmeasurable rather than inventing a number."""
        return Reading(force_n=None, source=self.name)

    def observe(self, commanded_z: float, measured_z: float) -> None:
        """Record how far the measured point trails the command."""
        self._samples.append((float(commanded_z), float(measured_z)))

    def blocked(self) -> bool:
        """True when the command moved but the measured point did not, over the window."""
        if len(self._samples) < 4:
            return False
        commanded = [sample[0] for sample in self._samples]
        measured = [sample[1] for sample in self._samples]
        return (max(commanded) - min(commanded)) > self.progress_m and (
            max(measured) - min(measured)) < self.progress_m
