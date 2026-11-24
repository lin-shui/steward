"""Self-terminating force primitives: a target pose that leads the hand, and events that end it.

Ported from ForceHarness (``forceharness/primitives/library.py``, MIT). A caller — a model or a
script — chooses a primitive and its parameters; inside, the loop runs at the control rate and a
fixed guard is always active.

Force through the lead
    The primitive keeps a target pose ``p*`` and advances it a little each tick. The hand is
    commanded to ``p*`` and its controller acts as a spring, so the contact force is roughly
    ``K (p* - p)``. The lead ``|p* - p|`` is clamped — a few millimetres while seeking contact —
    which bounds the force any primitive can build: when the hand is blocked the target stops
    leading, the force saturates and the event detector reports contact or stall.

One shared loop
    :meth:`Guard.run` is the loop; a primitive is a small control law
    ``controller(state) -> (dtarget, done)`` that reads the reaction force and the pose. It ends on
    an event (contact, stall, a resistance drop, or its own completion) or on its time limit, and
    after an early stop the target is pulled back next to the measured pose so the spring unloads.

Why this instead of planning a path: a positional move that sweeps a tool past a part has to know
where the part is and avoid it. A guarded move that *stops on contact* does not — it may touch the
part, and when it does the lead clamp makes that a few newtons rather than a shove.

Status: ported and validated on the fuselage. The command accumulates from the pose the primitive
started at rather than following the measured pose, because with softened joints the arm hangs
below its command and a measurement-relative target follows that sag instead of compressing the
spring. ``move_until_contact`` now descends, meets the part and terminates on ``contact`` (measured
4-15 cm of travel, peak 2.7-7.5 N from the joint-torque estimate). Two caveats: the descent must be
allowed to travel far enough to reach the part (the pads sit above the pinch point), and the
estimate reads about half the true force at 14 N, which is fine for detecting contact and not for
regulating it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from steward.ego.force.events import ContactEvent, EventDetector


@dataclass
class ContactReport:
    """What a primitive did: how it ended, what it measured, and the events it saw."""

    primitive: str
    params: dict
    termination: str
    duration_s: float
    events: list[ContactEvent]
    peak_force_n: float
    peak_torque_nm: float
    contact_force_n: float
    travel_m: float
    pose: list[float]

    def to_dict(self) -> dict:
        """JSON-safe form for a report or a transcript."""
        return {'primitive': self.primitive, 'params': self.params, 'termination': self.termination,
                'durationS': round(self.duration_s, 3),
                'peakForceN': round(self.peak_force_n, 3),
                'peakTorqueNm': round(self.peak_torque_nm, 3),
                'contactForceN': round(self.contact_force_n, 3),
                'travelM': round(self.travel_m, 4),
                'events': [event.to_dict() for event in self.events[-6:]],
                'pose': [round(float(value), 4) for value in self.pose]}


@dataclass
class Guard:
    """The guarded primitive loop bound to one hand (see the module docstring)."""

    hand: object
    speed_free: float = 0.10
    speed_near: float = 0.02
    f_contact: float = 1.0
    f_release: float = 0.5
    f_cap: float = 15.0
    t_cap: float = 3.0
    max_lead_contact: float = 0.006
    max_lead_guard: float = 0.012
    max_lead_free: float = 0.03
    detector: EventDetector = field(init=False)
    last: ContactReport | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.detector = EventDetector(f_contact=self.f_contact, f_release=self.f_release,
                                      f_cap=self.f_cap, t_cap=self.t_cap)
        self.target = np.asarray(self.hand.tcp(), float)
        self.grip_closed = False

    def _wrench(self) -> np.ndarray:
        source = getattr(self.hand, 'force', None)
        if hasattr(source, 'wrench'):
            return np.asarray(source.wrench(), float)
        force = float(source.measure().force_n or 0.0) if source is not None else 0.0
        return np.array([0.0, 0.0, -force, 0.0, 0.0, 0.0])

    def _state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        wrench = self._wrench()
        return np.asarray(self.hand.tcp(), float), wrench[:3], wrench[3:]

    def run(self, name: str, params: dict, controller, max_time: float, *,
            stop_on_contact: bool, stop_on_stall: bool = False, stop_on_drop: bool = False,
            compliant: bool = True, max_lead: float | None = None,
            suppress_contact: bool = False) -> ContactReport:
        """The shared loop of every primitive; see the module docstring."""
        hand = self.hand
        # ``f_contact`` is whatever the caller set on the detector (move_until_contact changes it);
        # reset() keeps it, so it must not be overwritten here.
        self.detector.reset()
        self.target = np.asarray(hand.tcp(), float)
        started = float(hand.sim.time)
        start_pose = self.target.copy()
        lead_cap = max_lead if max_lead is not None else (
            self.max_lead_contact if compliant else self.max_lead_free)
        if stop_on_contact and not compliant:
            lead_cap = min(lead_cap, self.max_lead_guard)
        if compliant:
            hand._set_compliance(True)
        events: list[ContactEvent] = []
        peak_force = peak_torque = 0.0
        contact_forces: list[float] = []
        termination = 'timeout'
        travelled = 0.0
        try:
            while float(hand.sim.time) - started < max_time:
                pos, force, torque = self._state()
                state = {'pos': pos, 'reaction': force, 'torque': torque,
                         't': float(hand.sim.time) - started, 'in_contact': self.detector.in_contact,
                         'target': self.target.copy()}
                step, done = controller(state)
                self.target = self.target + np.asarray(step, float)
                # The command accumulates from the pose the primitive started at and is *not*
                # pulled back to the measured pose: with softened joints the arm hangs below its
                # command, and a measurement-relative target then simply follows the sag, never
                # compressing the spring and never producing contact. The travelled distance is
                # what bounds the command here; ``lead_cap`` bounds how far it may ever lead.
                travel = self.target - start_pose
                distance = float(np.linalg.norm(travel))
                if distance > lead_cap + max_time * self.speed_free:
                    self.target = start_pose + travel / distance * (lead_cap + max_time * self.speed_free)
                commanded = self.target - pos
                hand._command(self.target.tolist())
                before = pos
                hand._step()
                pos, force, torque = self._state()
                actual = pos - before
                travelled = float(np.linalg.norm(pos - start_pose))
                produced = self.detector.update(float(hand.sim.time), force, torque, pos,
                                                commanded, actual, self.grip_closed,
                                                suppress_contact=suppress_contact)
                events.extend(produced)
                magnitude = float(np.linalg.norm(force))
                peak_force = max(peak_force, magnitude)
                peak_torque = max(peak_torque, float(np.linalg.norm(torque)))
                if self.detector.in_contact:
                    contact_forces.append(magnitude)
                kinds = {event.kind for event in produced}
                if 'force_cap' in kinds or 'torque_cap' in kinds:
                    termination = 'force_cap' if 'force_cap' in kinds else 'torque_cap'
                    break
                if stop_on_contact and 'contact_start' in kinds:
                    termination = 'contact'
                    break
                if stop_on_stall and 'stall' in kinds:
                    termination = 'stall'
                    break
                if stop_on_drop and 'resistance_drop' in kinds:
                    termination = 'resistance_drop'
                    break
                if done:
                    termination = 'completed'
                    break
        finally:
            if termination in ('contact', 'force_cap', 'torque_cap', 'stall', 'resistance_drop'):
                measured = np.asarray(hand.tcp(), float)
                self.target = measured + 0.1 * (self.target - measured)
                hand._command(self.target.tolist())
            for _ in range(2):
                hand._step()
            if compliant:
                hand._set_compliance(False)
        report = ContactReport(primitive=name, params=params, termination=termination,
                               duration_s=float(hand.sim.time) - started, events=events,
                               peak_force_n=peak_force, peak_torque_nm=peak_torque,
                               contact_force_n=float(np.mean(contact_forces)) if contact_forces else 0.0,
                               travel_m=travelled, pose=np.asarray(hand.tcp(), float).tolist())
        self.last = report
        return report

    def hold(self, seconds: float = 0.5) -> ContactReport:
        """Keep the current target and wait, reporting what the hand feels while it waits.

        Used after a guarded approach to let a fastener's dwell run (the world's gate needs the bit
        on the head for a fifth of a second) or to settle a part before the next move.
        """
        start = np.asarray(self.hand.tcp(), float)

        def controller(state):
            return np.zeros(3), state['t'] >= seconds

        return self.run('hold', {'seconds': seconds}, controller, seconds + 1.0,
                        stop_on_contact=False, compliant=False)

    def move_until_contact(self, direction, max_distance: float = 0.1,
                           f_threshold: float | None = None,
                           speed: float | None = None) -> ContactReport:
        """Move along ``direction`` until contact is detected or ``max_distance`` is spent.

        This is the guarded approach: the target leads the hand by at most a few millimetres and the
        arm is compliant, so meeting something stops the primitive instead of shoving the part —
        which is what a positional move cannot promise.
        """
        unit = np.asarray(direction, float)
        unit = unit / float(np.linalg.norm(unit))
        velocity = speed or self.speed_near
        start = np.asarray(self.hand.tcp(), float)
        threshold = float(f_threshold or self.f_contact)
        self.detector.f_contact = threshold

        def controller(state):
            if float(np.dot(state['pos'] - start, unit)) >= max_distance:
                return np.zeros(3), True
            return unit * velocity * self.hand.tick_s, False

        try:
            report = self.run('move_until_contact',
                              {'direction': [round(float(v), 3) for v in unit],
                               'maxDistance': max_distance, 'fThreshold': threshold},
                              controller, max_distance / velocity + 3.0, stop_on_contact=True)
        finally:
            self.detector.f_contact = self.f_contact
        if report.termination == 'completed':
            report.termination = 'no_contact_within_max_dist'
        return report
