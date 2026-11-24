"""Streaming contact-event detection inside a force primitive.

Ported from ForceHarness (``forceharness/primitives/events.py``, MIT): thresholds with hysteresis and
a count of consecutive ticks, fed one reading per control tick. The rules are deliberately not
learned; what they buy is a primitive that ends on *what happened*, not on a planned distance.

- ``contact_start`` / ``contact_end``: the reaction magnitude crosses the contact threshold.
- ``force_cap`` / ``torque_cap``: a safety limit was crossed; the primitive stops at once.
- ``stall``: in contact, the command moves but the hand barely does.
- ``slip``: a held load's force drops suddenly.
- ``resistance_drop``: the resistance peaks and then clearly falls (a latch giving way, a part
  dropping into a hole).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

AXES = ("x", "y", "z")


@dataclass(frozen=True)
class ContactEvent:
    """One thing that happened, with the reading that produced it."""

    t: float
    kind: str
    force_n: float
    detail: str
    where: list[float]

    def to_dict(self) -> dict:
        """JSON-safe form for a report."""
        return {'t': round(float(self.t), 3), 'kind': self.kind,
                'forceN': round(float(self.force_n), 3), 'detail': self.detail}


def main_axis(vector) -> str:
    """The axis a vector lies mostly along, as ``+z`` or ``-x``."""
    values = np.asarray(vector, float)
    index = int(np.argmax(np.abs(values)))
    return f"{'+' if values[index] >= 0 else '-'}{AXES[index]}"


class EventDetector:
    """Threshold-and-hysteresis detector; one instance per primitive, reset at its start."""

    def __init__(self, f_contact: float = 2.0, f_release: float = 1.0, f_cap: float = 25.0,
                 t_cap: float = 3.0, min_samples: int = 2, stall_window: int = 6,
                 stall_ratio: float = 0.35, slip_window: int = 6, slip_drop: float = 0.5,
                 breakaway_drop: float = 0.35, breakaway_min_peak: float = 4.0,
                 filter_n: int = 4) -> None:
        self.filter_n = filter_n
        self.f_contact, self.f_release, self.f_cap, self.t_cap = f_contact, f_release, f_cap, t_cap
        self.min_samples = min_samples
        self.stall_window, self.stall_ratio = stall_window, stall_ratio
        self.slip_window, self.slip_drop = slip_window, slip_drop
        self.breakaway_drop, self.breakaway_min_peak = breakaway_drop, breakaway_min_peak
        self.reset()

    def reset(self) -> None:
        """Forget the stream; a primitive starts from here."""
        self.in_contact = False
        self._above = 0
        self._below = 0
        self._cmd = deque(maxlen=self.stall_window)
        self._act = deque(maxlen=self.stall_window)
        self._fhist = deque(maxlen=self.slip_window)
        self._ffilt = deque(maxlen=self.filter_n)
        self._stall_armed = True
        self._peak = 0.0
        self._breakaway_armed = True
        self.t0: float | None = None

    def update(self, t: float, reaction, torque, pos, commanded_step, actual_step,
               grip_closed: bool, suppress_contact: bool = False) -> list[ContactEvent]:
        """Process one tick; ``reaction`` and ``torque`` are world-frame vectors, forces in N."""
        if self.t0 is None:
            self.t0 = t
        relative = t - self.t0
        reaction = np.asarray(reaction, float)
        torque = np.asarray(torque, float)
        raw = float(np.linalg.norm(reaction))
        self._ffilt.append(raw)
        force = float(np.mean(self._ffilt))
        torque_norm = float(np.linalg.norm(torque))
        where = [round(float(value), 4) for value in pos]
        events: list[ContactEvent] = []

        if force >= self.f_contact:
            self._above += 1
            self._below = 0
        elif force < self.f_release:
            self._below += 1
            self._above = 0
        if not self.in_contact and self._above >= self.min_samples and not suppress_contact:
            self.in_contact = True
            self._peak = force
            self._breakaway_armed = True
            self._stall_armed = True
            events.append(ContactEvent(relative, 'contact_start', force,
                                       f'reaction force mainly along {main_axis(reaction)}', where))
        elif self.in_contact and self._below >= self.min_samples:
            self.in_contact = False
            events.append(ContactEvent(relative, 'contact_end', force, 'force dropped to ~0', where))

        if raw >= self.f_cap:
            events.append(ContactEvent(relative, 'force_cap', force,
                                       f'|F| >= {self.f_cap:g} N, along {main_axis(reaction)}', where))
        if torque_norm >= self.t_cap:
            events.append(ContactEvent(relative, 'torque_cap', force,
                                       f'|T| >= {self.t_cap:g} Nm', where))

        self._cmd.append(float(np.linalg.norm(commanded_step)))
        self._act.append(float(np.linalg.norm(actual_step)))
        if self.in_contact and len(self._cmd) == self.stall_window:
            commanded, actual = sum(self._cmd), sum(self._act)
            if commanded > 2e-3 and actual < self.stall_ratio * commanded:
                if self._stall_armed:
                    self._stall_armed = False
                    events.append(ContactEvent(
                        relative, 'stall', force,
                        f'commanded {commanded * 1000:.0f} mm but moved {actual * 1000:.0f} mm; '
                        f'reaction along {main_axis(reaction)}', where))
            else:
                self._stall_armed = True

        self._fhist.append(force)
        if grip_closed and len(self._fhist) == self.slip_window:
            peak = max(self._fhist)
            if (peak > self.f_contact and force < (1 - self.slip_drop) * peak
                    and self._fhist[-2] >= (1 - self.slip_drop) * peak):
                events.append(ContactEvent(relative, 'slip', force,
                                           f'force fell from {peak:.1f} N to {force:.1f} N', where))

        if self.in_contact:
            if force > self._peak:
                self._peak = force
                self._breakaway_armed = True
            elif (self._breakaway_armed and self._peak >= self.breakaway_min_peak
                  and force < (1 - self.breakaway_drop) * self._peak
                  and float(np.linalg.norm(actual_step)) > 1e-4):
                self._breakaway_armed = False
                events.append(ContactEvent(
                    relative, 'resistance_drop', force,
                    f'resistance peaked at {self._peak:.1f} N then fell to {force:.1f} N', where))
        return events
