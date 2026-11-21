"""Fixed safety caps for force primitives.

The caller states intent (what to press, how hard); these limits bound the consequence and cannot
be raised by the request itself. A guard trip aborts the primitive and leaves the world as it is,
so the caller sees the failure instead of a damaged part.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Limits:
    """Caps applied to every primitive in a harness session."""

    max_force_n: float = 15.0
    max_torque_nm: float = 2.0
    max_travel_m: float = 0.12
    max_seconds: float = 20.0


class GuardTrip(RuntimeError):
    """A primitive exceeded a guard and was stopped before applying more force."""


def check(limits: Limits, force, torque) -> None:
    """Raise :class:`GuardTrip` when a wrench exceeds the session limits."""
    magnitude = float(np.linalg.norm(np.asarray(force, float)))
    moment = float(np.linalg.norm(np.asarray(torque, float)))
    if magnitude > limits.max_force_n:
        raise GuardTrip(f"contact force {magnitude:.2f} N exceeds {limits.max_force_n:.2f} N")
    if moment > limits.max_torque_nm:
        raise GuardTrip(f"contact torque {moment:.3f} N m exceeds {limits.max_torque_nm:.3f} N m")
