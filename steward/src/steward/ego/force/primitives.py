"""Self-terminating force primitives and the harness that records them.

The caller states what to do and how hard; each primitive closes its own loop at the physics
rate and decides when to stop on a physical event (first contact, drop-in, engagement, travel or
a guard), then returns translated quantities instead of a pose or a force curve.

Applied force uses MuJoCo's external body wrench, which is how this world models a compliant
hand: the body keeps colliding, so the part reacts against whatever it is pressed onto. A held
gripper grasp is *not* usable here, because :meth:`WorldSim._suspend_contacts` disables the
contacts of a carried body and the part could never register the surface it is pressed on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from steward.ego.force import guards, translation, wrench

GRAVITY = wrench.GRAVITY
CONTACT_FLOOR_N = translation.CONTACT_FLOOR_N


@dataclass(frozen=True)
class Return:
    """What a primitive did and what it measured, in the form a model can act on."""

    primitive: str
    events: list[str]
    quantities: dict[str, translation.Quantity]
    flags: list[str]
    seconds: float

    def to_dict(self) -> dict:
        """JSON-safe transcript entry."""
        return {"primitive": self.primitive, "events": list(self.events),
                "quantities": {name: q.to_dict() for name, q in self.quantities.items()},
                "flags": list(self.flags), "seconds": round(self.seconds, 4)}

    def quantity(self, name: str) -> translation.Quantity:
        """One reported quantity; raises ``KeyError`` when the primitive did not report it."""
        return self.quantities[name]


class _Hand:
    """Compliant hand that applies one body wrench and nothing else."""

    def __init__(self, sim, entity: str):
        self.sim = sim
        self.body = wrench.root_body(sim, entity)

    def apply(self, force, torque=(0.0, 0.0, 0.0)) -> None:
        self.sim.data.xfrc_applied[self.body, :3] = np.asarray(force, float)
        self.sim.data.xfrc_applied[self.body, 3:] = np.asarray(torque, float)

    def release(self) -> None:
        self.sim.data.xfrc_applied[self.body, :] = 0.0


@dataclass
class Harness:
    """Runs primitives against one WorldSim and records each call as a transcript entry."""

    sim: object
    limits: guards.Limits = field(default_factory=guards.Limits)
    calls: list[dict] = field(default_factory=list)
    traces: dict[str, dict] = field(default_factory=dict)

    @property
    def timestep(self) -> float:
        """Physics step of the world this harness drives."""
        return float(self.sim.timestep)

    def tare(self, entity: str, against=frozenset()) -> wrench.Wrench:
        """Free-space zero point for an entity's contact wrench."""
        return wrench.WrenchChannel(self.sim, entity, against).tare()

    def press(self, entity: str, axis, force_n: float, *, against=frozenset(),
              seconds: float = 6.0, hold_s: float = 0.6, ramp_s: float = 0.4,
              follow=None, name: str | None = None) -> Return:
        """Press ``entity`` along ``axis`` until contact, then regulate ``force_n`` on it.

        The force ramps to ``force_n`` over ``ramp_s`` while the part travels; on first contact the
        loop switches to integral force hold, keeps it for ``hold_s``, then releases the hand. The
        part stays where physics leaves it.

        :param entity: World State entity the hand presses.
        :param axis: world-frame unit direction to push along.
        :param force_n: force to hold after contact, newtons.
        :param against: entities whose contacts count; empty counts every contact.
        :param seconds: abort with a ``timeout`` event after this many simulated seconds.
        :param hold_s: seconds to hold the target force after first contact.
        :param ramp_s: seconds the free-space force ramp takes to reach ``force_n``.
        :param follow: called once per tick before stepping, for a tool that must track the part.
        :param name: trace name; defaults to ``entity``.
        :returns: contact force, travel along the axis and the events that ended the press.
        """
        direction = np.asarray(axis, float)
        direction = direction / float(np.linalg.norm(direction))
        hand = _Hand(self.sim, entity)
        start = self.sim.time
        start_position = np.array(self.sim.data.xpos[hand.body], float, copy=True)
        target = float(force_n)
        magnitude = 0.0
        loads: list[float] = []
        applied: list[float] = []
        trace = {"t": [], "load": [], "travel": []}
        events: list[str] = []
        touched_at: float | None = None
        try:
            while self.sim.time - start < min(seconds, self.limits.max_seconds):
                sample = wrench.contact_wrench(self.sim, entity, against)
                load = max(0.0, sample.along(-direction))
                guards.check(self.limits, sample.force, sample.torque)
                if touched_at is None:
                    magnitude = min(magnitude + target * self.timestep / ramp_s, target)
                    if load > CONTACT_FLOOR_N:
                        touched_at = self.sim.time
                        events.append("contact")
                else:
                    magnitude = float(np.clip(magnitude + 12.0 * self.timestep * (target - load),
                                              0.0, self.limits.max_force_n))
                hand.apply(direction * magnitude)
                if follow is not None:
                    follow()
                self.sim.step()
                travel = float((np.asarray(self.sim.data.xpos[hand.body], float) - start_position) @ direction)
                loads.append(load)
                applied.append(magnitude)
                trace["t"].append(round(float(self.sim.time), 4))
                trace["load"].append(round(load, 4))
                trace["travel"].append(round(travel, 5))
                if abs(travel) > self.limits.max_travel_m:
                    events.append("travel_limit")
                    break
                if touched_at is not None and self.sim.time - touched_at >= hold_s:
                    break
            else:
                events.append("timeout")
            steady = translation.steady(loads, 0.25) or loads[-8:]
            quantities = {
                "contact_force": translation.summarize(steady, "N"),
                "commanded_force": translation.summarize(applied[-len(steady):], "N"),
                "travel": translation.summarize([trace["travel"][-1]], "m"),
            }
            flags = translation.contact_flags(loads, events)
            result = Return("press", events, quantities, flags, self.sim.time - start)
            self._record(dict(primitive="press", entity=entity, axis=direction.tolist(),
                              force_n=force_n), result, trace, name or entity)
            return result
        finally:
            hand.release()

    def drive(self, screw: str, *, follow=None, done=None, force_n: float = 1.5,
              seconds: float = 8.0, against=frozenset(), name: str | None = None) -> Return:
        """Press a screw along its own axis while a driver tracks its head, until it engages.

        The screw's local +z points from tip to head; the press therefore runs along local -z. The
        driver must be re-placed on the head every tick (``follow``), because a powered driver only
        counts as driving while its tip is at the head. ``done`` reports the engagement event the
        caller can observe (a fastener record appearing); the primitive itself never judges it.

        :param screw: World State entity of the screw being driven.
        :param follow: called once per tick to keep the driver on the screw head.
        :param done: predicate that turns true when the screw is engaged in both holes.
        :param force_n: axial force held after contact, newtons.
        :param seconds: abort with a ``timeout`` event after this many simulated seconds.
        :param against: entities whose contacts count; empty counts every contact.
        :param name: trace name; defaults to ``screw``.
        :returns: insertion depth, axial contact force, lateral load and engagement.
        """
        hand = _Hand(self.sim, screw)
        axis = -np.asarray(wrench.body_axes(self.sim, screw)[:, 2], float)
        start = self.sim.time
        start_position = np.array(self.sim.data.xpos[hand.body], float, copy=True)
        magnitude = 0.0
        loads: list[float] = []
        applied: list[float] = []
        lateral: list[float] = []
        trace = {"t": [], "load": [], "depth": []}
        events: list[str] = []
        touched_at: float | None = None
        engaged = False
        try:
            while self.sim.time - start < min(seconds, self.limits.max_seconds):
                axis = -np.asarray(wrench.body_axes(self.sim, screw)[:, 2], float)
                sample = wrench.contact_wrench(self.sim, screw, against)
                load = max(0.0, sample.along(-axis))
                guards.check(self.limits, sample.force, sample.torque)
                if touched_at is None:
                    magnitude = min(magnitude + force_n * self.timestep / 0.4, force_n)
                    if load > CONTACT_FLOOR_N:
                        touched_at = self.sim.time
                        events.append("contact")
                else:
                    magnitude = float(np.clip(magnitude + 12.0 * self.timestep * (force_n - load),
                                              0.0, self.limits.max_force_n))
                hand.apply(axis * magnitude)
                if follow is not None:
                    follow()
                self.sim.step()
                depth = float((np.asarray(self.sim.data.xpos[hand.body], float) - start_position) @ axis)
                side = sample.force - sample.along(axis) * axis
                loads.append(load)
                applied.append(magnitude)
                lateral.append(float(np.linalg.norm(side)))
                trace["t"].append(round(float(self.sim.time), 4))
                trace["load"].append(round(load, 4))
                trace["depth"].append(round(depth, 5))
                if abs(depth) > self.limits.max_travel_m:
                    events.append("travel_limit")
                    break
                if done is not None and done():
                    engaged = True
                    events.append("engaged")
                    break
            else:
                events.append("timeout")
            steady = translation.steady(loads, 0.25) or loads[-8:]
            quantities = {
                "insertion": translation.summarize([trace["depth"][-1]], "m"),
                "axial_force": translation.summarize(steady, "N"),
                "commanded_force": translation.summarize(applied[-len(steady):], "N"),
                "lateral_force": translation.summarize(lateral[-len(steady):], "N"),
            }
            flags = translation.contact_flags(loads, events)
            result = Return("drive", events, quantities, flags, self.sim.time - start)
            self._record(dict(primitive="drive", screw=screw, force_n=force_n), result, trace,
                         name or screw)
            return result
        finally:
            hand.release()

    def weigh(self, entities, *, supports=None, seconds: float = 0.6,
              name: str | None = None) -> Return:
        """Report the mass the world's supports carry for ``entities``, from contact load alone.

        Parts welded into the assembly add their mass, so weighing is a force-only check that an
        invisible property came true: the wing or the gear is really attached, not merely nearby.
        Contacts between two members count zero, so only the supports' upward reaction is summed.
        """
        members = {entities} if isinstance(entities, str) else set(entities)
        supporters = None if supports is None else ({supports} if isinstance(supports, str) else set(supports))
        started = self.sim.time
        loads: list[float] = []
        trace = {"t": [], "load": []}
        force = np.zeros(6, dtype=np.float64)
        while self.sim.time - started < seconds:
            self.sim.step()
            total = 0.0
            for index in range(self.sim.data.ncon):
                contact = self.sim.data.contact[index]
                first = self.sim._body_entity.get(int(self.sim.model.geom_bodyid[contact.geom1]))
                second = self.sim._body_entity.get(int(self.sim.model.geom_bodyid[contact.geom2]))
                in_first, in_second = first in members, second in members
                if in_first == in_second:
                    continue
                if supporters is not None:
                    other = second if in_first else first
                    if other not in supporters:
                        continue
                mujoco.mj_contactForce(self.sim.model, self.sim.data, index, force)
                if force[0] <= 0:
                    continue
                sign = -1.0 if in_first else 1.0
                total += max(0.0, sign * force[0] * float(contact.frame[2]))
            loads.append(total)
            trace["t"].append(round(float(self.sim.time), 4))
            trace["load"].append(round(total, 4))
        sample = translation.summarize(loads, "N")
        result = Return("weigh", ["supported"], {
            "supported_mass": translation.Quantity(sample.mean / GRAVITY, sample.sigma / GRAVITY,
                                                   sample.samples, "kg")},
            [], self.sim.time - started)
        self._record(dict(primitive="weigh", entities=sorted(members),
                          supports=None if supporters is None else sorted(supporters)), result, trace,
                     name or "+".join(sorted(members)))
        return result

    def write(self, path) -> None:
        """Write the transcript as newline-delimited JSON and the traces beside it."""
        import json
        with open(path, "w", encoding="utf-8") as handle:
            for call in self.calls:
                handle.write(json.dumps(call, ensure_ascii=False) + "\n")

    def _record(self, call: dict, result: Return, trace: dict, name: str) -> None:
        self.calls.append({"call": call, "return": result.to_dict()})
        self.traces[name] = trace
