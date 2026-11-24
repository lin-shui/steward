"""Force primitives through a real arm, on top of the same guards and translation.

The arm's joint servos take positions, not forces. A press is therefore a *compliance* loop: the
arm's joint stiffness is lowered for the duration (the servo then behaves like the paper's
``-F = K(p* - p)``), the commanded pinch point runs ahead of the contact by ``lead``, and ``lead``
integrates the measured fingertip force toward the requested one. The primitive stops itself on
contact, on a held force, on travel, on a timeout or on a guard, and reports the load it measured.

Force is read from the contacts on the two finger links and the palm, so it is the force the hand
applies. The arm only has those contacts when the body is built with ``gripper_collision``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from steward.assets.cobot import TCP_OFFSET
from steward.ego.cobot_skills import _tool_down
from steward.math3d import matrix_from_quat, pose_compose, pose_inverse, quat_from_matrix
from steward.ego.force import guards, sensing, translation, wrench
from steward.world.sim import _finger_joints

CONTACT_FLOOR_N = translation.CONTACT_FLOOR_N
TOOL_TILT_CAP = 0.5


@dataclass
class ArmHand:
    """Drives one arm's hand under force control; restores the servos when a press ends."""

    sim: object
    skills: object
    arm: str = 'L'
    compliance: float = 0.03
    tick_s: float = 0.02
    limits: guards.Limits = field(default_factory=guards.Limits)
    force: object = None  # a sensing.ForceSource; defaults to the simulator's contact forces
    last: dict = field(init=False, default_factory=dict)
    _restore: list = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._joints = self.skills.ik.joint_names(self.arm)
        self._robot = next(entity for entity, names in self.sim.build.names.items()
                           if f'{self.arm}_link6' in names.bodies)
        links = (f'{self.arm}_link6', f'{self.arm}_link7', f'{self.arm}_link8')
        self._bodies = [mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_BODY,
                                          f'{self._robot}/{name}') for name in links]
        actuators = self.sim.build.names[self._robot].actuators
        self._actuators = [mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuators[n])
                           for n in self._joints]
        if self.force is None:
            self.force = sensing.ContactForceSource(self.sim, set(self._bodies))

    # ------------------------------------------------------------------ reading
    def tcp(self) -> list[float]:
        """Pinch point of the arm, from its own encoders."""
        self.skills._sync(self.arm)
        return self.skills.tcp(self.arm)

    def tip(self) -> np.ndarray:
        """Lowest point of the two fingers, world metres."""
        return np.asarray([self.sim.data.xpos[body] for body in self._bodies[1:]], float).min(axis=0)

    def tip_force(self) -> float:
        """Normal contact force the source reports, newtons; zero when it cannot measure one."""
        reading = self.force.measure()
        return float(reading.force_n or 0.0)

    # ---------------------------------------------------------------- commanding
    def move(self, tcp, *, settle_s: float = 0.6, step: float = 0.02) -> None:
        """Walk the pinch point to ``tcp`` in ``step``-metre increments, waiting for each one."""
        here = np.asarray(self.tcp(), float)
        goal = np.asarray(tcp, float)
        count = max(1, int(float(np.linalg.norm(goal - here)) / step))
        for index in range(1, count + 1):
            self._command(here + (goal - here) * index / count)
            self._wait(settle_s)

    def home(self, *, settle_s: float = 1.2) -> list[float]:
        """Return the arm to its boot posture so the next solve starts from a known seed."""
        from steward.assets.cobot import HOME
        self.skills._command({'joints': dict(zip(self._joints, HOME, strict=True))})
        self._wait(settle_s)
        return self.tcp()

    def base_to(self, x: float, y: float, yaw: float = 0.0, *, settle_s: float = 6.0) -> dict:
        """Drive the mobile base so the arm works near its comfortable centre.

        The arms reach a narrow band ahead of the torso; moving the base is cheaper and more
        reliable than contorting the arm into a posture the solver may refuse.
        """
        self.sim.command(self._robot, {'base': [float(x), float(y), float(yaw)]})
        deadline = float(self.sim.time) + settle_s
        while float(self.sim.time) < deadline:
            self._step()
            odometry = self.sim.sensors(self._robot)['odometry']
            if (abs(odometry['x'] - x) < 0.01 and abs(odometry['y'] - y) < 0.01
                    and abs(odometry['yaw'] - yaw) < 0.02):
                break
        return self.sim.sensors(self._robot)['odometry']

    def plan_tool(self, target, *, tolerance: float = 0.01, tool=None, offsets=((-0.02, -0.02), (-0.02, 0.0),
                 (-0.02, 0.02), (0.0, -0.02), (0.0, 0.0), (0.0, 0.02), (0.02, -0.02), (0.02, 0.0),
                 (0.02, 0.02))) -> dict:
        """Find joints that put the pinch point within ``tolerance`` of ``target``.

        One solve from whatever posture the arm happens to hold is what leaves it centimetres off a
        part; this searches a small grid around the target and several starting postures, checks the
        resulting *pinch point* (``solve_tool`` positions link6, not the pinch) and reports how far
        the plan is from the point that was asked for. ``ik.fk`` writes into the model, so the arm's
        joints are saved and restored around every candidate.
        """
        self.skills._sync(self.arm)
        wanted = np.asarray(target, float)
        tool = tool if tool is not None else _tool_down()
        saved = self.skills.ik.current(self.arm)
        seeds = [saved, self.skills.ik.neutral(self.arm)]
        seeds += [[value + delta for value in self.skills.ik.neutral(self.arm)]
                  for delta in (0.25, -0.25)]
        best = None
        try:
            for dx, dy in offsets:
                candidate = wanted + np.array([dx, dy, 0.0])
                target_link6 = self.skills._link6_target(candidate.tolist(), tool)
                for seed in seeds:
                    try:
                        joints, tilt = self.skills.ik.solve_tool(
                            self.arm, target_link6['p'], target_link6['q'],
                            max_tilt=TOOL_TILT_CAP, q_init=seed)
                    except Exception:  # noqa: BLE001 - a refused seed is a seed to skip
                        continue
                    landed = np.asarray(pose_compose(self.skills.ik.fk(self.arm, joints),
                                                     {'p': list(TCP_OFFSET),
                                                      'q': [1.0, 0.0, 0.0, 0.0]})['p'], float)
                    self.skills.ik.set_joints(self.arm, saved)
                    error = float(np.linalg.norm(landed - wanted))
                    if best is None or error < best['errorM']:
                        best = {'joints': list(joints), 'target': candidate.tolist(),
                                'landed': landed.tolist(), 'errorM': error,
                                'offsetM': float(np.linalg.norm(candidate - wanted)),
                                'tiltRad': float(tilt)}
                    if error <= tolerance:
                        return best
        finally:
            self.skills.ik.set_joints(self.arm, saved)
        return best if best is not None else {'joints': None, 'target': wanted.tolist(),
                                              'landed': None, 'errorM': float('inf'),
                                              'offsetM': 0.0}

    def go_planned(self, target, *, tolerance: float = 0.005, settle_s: float = 0.5,
                   iterations: int = 5, tool=None) -> dict:
        """Plan a posture for ``target``, drive there, and close the loop on the measured point.

        A commanded posture lands short of where its forward kinematics say it will: the arm is
        compliant under force control, so the measured pinch point sits centimetres off. Each pass
        plans for the target shifted by the residual, which cancels that static error.
        """
        wanted = np.asarray(target, float)
        plan = self.plan_tool(wanted, tolerance=0.01, tool=tool)
        if plan['joints'] is None:
            raise IkError(f'{self.arm} arm cannot plan a posture for {list(target)}')
        history = []
        achieved = None
        for attempt in range(iterations):
            self.skills._command({'joints': dict(zip(self.skills.ik.joint_names(self.arm),
                                                    plan['joints'], strict=True))})
            self._wait(settle_s)
            achieved = np.asarray(self.tcp(), float)
            residual = wanted - achieved
            error = float(np.linalg.norm(residual))
            history.append({'errorM': round(error, 5), 'attempt': attempt})
            if error <= tolerance:
                break
            plan = self.plan_tool((achieved + np.clip(residual, -0.03, 0.03)).tolist(),
                                  tolerance=tolerance / 2.0, tool=tool)
            if plan['joints'] is None:
                break
        return {'plan': plan, 'tcp': (achieved.tolist() if achieved is not None else None),
                'errorM': float(np.linalg.norm(wanted - achieved)) if achieved is not None
                else float('inf'), 'history': history}

    def go_direct(self, tcp, *, settle_s: float = 0.6) -> list[float]:
        """Command a pinch-point target in one solve and settle there.

        A single solve from the measured posture avoids the branch changes a multi-waypoint walk
        can force on a long, high move; the achieved point is returned for the caller to check.
        """
        self._command(tcp)
        self._wait(settle_s)
        return self.tcp()

    def put_bit_on(self, tip_of, head, *, gap_m: float = 0.008, clear=None, min_clear_m: float = 0.03,
                   keep=None, approach_m: float = 0.03, contact_n: float = 0.3,
                   hold_s: float = 0.4) -> dict:
        """Bring the bit over a screw head and lower it there, correcting in bit space.

        The tool hangs from the pinch point by a *measured vector*, and that vector turns with the
        wrist: a plan made for where the pinch must be lands the pinch well but the bit a couple of
        centimetres away, because the orientation changed on the way. So the approach is planned
        roughly (up, across at height, down), and then the bit itself is measured and corrected —
        first at the approach height, then at every descent step, so a wrist turn during the drop
        does not drag it off the head.
        """
        wanted = np.asarray(head, float)
        pinch = np.asarray(self.tcp(), float)
        offset = pinch - np.asarray(tip_of(), float)
        above = wanted + offset + np.array([0.0, 0.0, approach_m])
        # The lift has to stay inside the arm's reach: with the tool gripped near its bit the pinch
        # must work low, and "up 12 cm" can be out of reach from there.
        lift = None
        for rise in (0.12, 0.08, 0.05):
            candidate = (pinch + np.array([0.0, 0.0, rise])).tolist()
            if self.plan_tool(candidate, tolerance=0.03)['joints'] is not None:
                lift = candidate
                break
        if lift is None:
            return {'events': ['unreachable'], 'stage': 'lift',
                    'tip_error_mm': round(float(np.linalg.norm(
                        np.asarray(tip_of(), float) - wanted)) * 1000, 2)}
        ferry = (wanted + offset + np.array([0.0, 0.0, 0.10])).tolist()
        chain = self.follow_chain([lift, ferry, above.tolist()], clear=clear,
                                  min_clear_m=min_clear_m, relax_last=False, last_clear_m=0.005)
        if not chain['ok']:
            return {'events': ['missed'], 'stage': chain['stage'], 'chain': chain,
                    'tip_error_mm': round(float(np.linalg.norm(
                        np.asarray(tip_of(), float) - wanted)) * 1000, 2)}
        corrections: list[float] = []
        unreachable = None
        for _ in range(6):
            tip = np.asarray(tip_of(), float)
            error = (wanted + np.array([0.0, 0.0, approach_m])) - tip
            corrections.append(round(float(np.linalg.norm(error)), 4))
            if float(np.linalg.norm(error)) <= 0.005:
                break
            tcp = np.asarray(self.tcp(), float)
            try:
                self.move((tcp + np.clip(error, -0.02, 0.02)).tolist(), step=0.003)
            except IkError as failure:
                unreachable = str(failure)[:200]
                break
        if unreachable is not None:
            return {'events': ['unreachable'], 'stage': 'correct', 'chain': chain,
                    'correctionsM': corrections, 'detail': unreachable,
                    'tip_error_mm': round(float(np.linalg.norm(
                        np.asarray(tip_of(), float) - wanted)) * 1000, 2)}
        if hasattr(self.force, 'tare'):
            self.force.tare()
        closed = 0.0
        disturbed = False
        contact = 0.0
        for _ in range(30):
            tip = np.asarray(tip_of(), float)
            if float(np.linalg.norm(tip - wanted)) <= gap_m + 0.002:
                break
            contact = float(self.force.measure().force_n or 0.0)
            if contact >= contact_n:
                for _ in range(max(1, math.ceil(hold_s / self.tick_s))):
                    self._step()
                break
            if keep is not None and not keep():
                disturbed = True
                break
            lateral = (wanted - tip)[:2]
            if float(np.linalg.norm(lateral)) > 0.003:
                tcp = np.asarray(self.tcp(), float)
                self.move((tcp + np.array([lateral[0] * 0.6, lateral[1] * 0.6, 0.0])).tolist(),
                          step=0.003)
                tip = np.asarray(tip_of(), float)
            step = min(max(float(tip[2] - wanted[2] - gap_m), 0.0), 0.003)
            if step <= 0.0:
                break
            tcp = np.asarray(self.tcp(), float)
            self.move((tcp + np.array([0.0, 0.0, -step])).tolist(), step=0.002)
            closed += step
        # The drop swings the bit sideways as the wrist turns; correct it once more where it ended.
        for _ in range(4):
            tip = np.asarray(tip_of(), float)
            lateral = (wanted - tip)[:2]
            if float(np.linalg.norm(lateral)) <= 0.002:
                break
            tcp = np.asarray(self.tcp(), float)
            self.move((tcp + np.array([lateral[0] * 0.7, lateral[1] * 0.7, 0.0])).tolist(),
                      step=0.002)
        tip = np.asarray(tip_of(), float)
        error = float(np.linalg.norm(tip - wanted))
        facts = {'chain': chain, 'correctionsM': corrections, 'closedM': round(closed, 4),
                 'contactN': round(contact, 3), 'tip_error_mm': round(error * 1000, 2)}
        if disturbed:
            return {'events': ['disturbed'], **facts}
        return {'events': ['placed'] if error <= 0.015 else ['missed'], **facts}

    def follow_chain(self, points, *, clear=None, min_clear_m: float = 0.03,
                     tolerance: float = 0.012, relax_last: bool = True,
                     last_clear_m: float | None = None) -> dict:
        """Drive a chain of pinch targets, re-planning each leg from the pose actually reached.

        A chain planned once and flown open-loop lands short: the arm is compliant, so each waypoint
        is reached a little differently and the next leg inherits that error. Every leg here is
        planned from the measured posture, its swept clearance is measured first, and a leg that
        cannot be planned or would sweep the work stops the chain — the last leg may approach the
        work, since that is where contact is meant to happen.
        """
        from steward.ego.force import clearance as clearance_module

        hand_geoms, part_geoms = (None, None) if clear is None else clear
        record: list[dict] = []
        for index, point in enumerate(points):
            last = index == len(points) - 1
            start = list(self.skills.ik.current(self.arm))
            plan = self.plan_tool(point, tolerance=max(tolerance, 0.01))
            if plan['joints'] is None:
                return {'ok': False, 'stage': 'plan', 'leg': index, 'record': record}
            gap = None
            if hand_geoms is not None:
                sweep = clearance_module.clear_hand(self.sim, self._robot, self._joints, start,
                                                    plan['joints'], hand_geoms, part_geoms)
                gap = sweep.clearance_m
                bound = min_clear_m if not last else (last_clear_m if last_clear_m is not None
                                                      else min_clear_m)
                if gap < bound and not (last and relax_last):
                    return {'ok': False, 'stage': 'clearance', 'leg': index,
                            'clearanceM': round(gap, 4), 'record': record}
            try:
                landed = self.go_planned(point, tolerance=tolerance, iterations=5)
            except IkError:
                return {'ok': False, 'stage': 'fly', 'leg': index, 'record': record}
            record.append({'leg': index, 'target': [round(float(v), 4) for v in point],
                           'errorM': round(float(landed['errorM']), 4),
                           'clearanceM': None if gap is None else round(float(gap), 4)})
            if landed['errorM'] > 0.03:
                return {'ok': False, 'stage': 'landed', 'leg': index, 'record': record}
        return {'ok': True, 'record': record}

    def carry(self, height_m: float = 0.10) -> None:
        """Lift the pinch point by ``height_m`` while staying inside the arm's reach."""
        tcp = np.asarray(self.tcp(), float)
        for step in range(int(round(height_m / 0.02))):
            try:
                self.go_direct([float(tcp[0]), float(tcp[1]), float(tcp[2]) + 0.02 * (step + 1)],
                               settle_s=0.3)
            except Exception:  # noqa: BLE001 - the arm's own height limit stops the lift
                return

    def approach(self, at, height: float = 0.12) -> list[float]:
        """Move to ``height`` above a world point; ``press`` closes the rest under force control."""
        target = np.asarray(at, float)
        self.move([target[0], target[1], target[2] + height], step=0.04)
        return self.tcp()

    def press_search(self, at, *, force_n: float = 1.5, radius: float = 0.035, levels: int = 5,
                     step_m: float = 0.012, dwell_s: float = 0.25) -> dict:
        """Find contact around ``at`` and hold it: descend a level, sweep a ring, measure.

        A hand that has to land within a centimetre of a 3 cm part cannot do it open-loop; instead
        it goes where it can, sweeps a small ring at each height and stops where the fingers measure
        force. That turns "get within 5 mm" into "touch it", which is what force sensing is for.
        """
        centre = np.asarray(at, float)
        try:
            self.approach(centre, height=0.10)
        except IkError:
            pass  # the ring below still gets a chance; a refused approach is not the end
        ring = [(0.0, 0.0), (radius, 0.0), (-radius, 0.0), (0.0, radius), (0.0, -radius),
                (radius * 0.7, radius * 0.7), (-radius * 0.7, radius * 0.7),
                (radius * 0.7, -radius * 0.7), (-radius * 0.7, -radius * 0.7)]
        probes = []
        for level in range(levels):
            height = centre[2] + 0.03 - step_m * level
            for dx, dy in ring:
                try:
                    self.go_direct([centre[0] + dx, centre[1] + dy, height], settle_s=dwell_s)
                except IkError:
                    continue
                force = float(self.tip_force())
                probes.append({'point': [round(centre[0] + dx, 4), round(centre[1] + dy, 4),
                                         round(height, 4)], 'forceN': round(force, 3)})
                if force >= force_n:
                    for _ in range(max(1, math.ceil(0.4 / self.tick_s))):
                        self._step()
                    return {'contact': True, 'heldN': round(float(self.tip_force()), 3),
                            'at': probes[-1]['point'], 'probes': probes[-4:]}
        return {'contact': False, 'heldN': 0.0, 'at': None, 'probes': probes[-4:]}

    def press(self, force_n: float, *, travel_m: float = 0.05, seconds: float = 10.0,
              speed: float = 0.03, hold_s: float = 0.3, retreat: bool = True,
              sense: str | None = None, name: str | None = None) -> dict:
        """Press straight down until the hand measures ``force_n``, hold it, then stop.

        :param force_n: force to hold after first contact, newtons.
        :param travel_m: furthest the pinch point may run ahead of where the press started.
        :param seconds: abort with ``timeout`` after this many simulated seconds.
        :param speed: free-space descent speed before contact, metres per second.
        :param hold_s: seconds to hold the target force after first contact.
        :param retreat: lift the hand back to where the press started when it ends; false leaves it
            at the pressed pose so a grasp or release can happen there.
        :param sense: measure the contact wrench on this entity instead of the hand's own contacts,
            so a held part reports the surface it lands on.
        :param name: trace name; defaults to ``arm-<L|R>``.
        :returns: ``primitive``, ``events``, ``quantities`` (contact force and travel), ``flags``.
        """
        target = float(force_n)
        if target <= 0:
            raise ValueError('press force must be positive')
        if not self.force.measure().measurable:
            return self._press_until_stall(travel_m=travel_m, seconds=seconds, speed=speed,
                                           hold_s=hold_s, retreat=retreat, name=name)
        start = np.asarray(self.tcp(), float)
        started = float(self.sim.time)
        self._set_compliance(True)
        lead = 0.0
        loads: list[float] = []
        trace = {'t': [], 'load': [], 'lead': []}
        events: list[str] = []
        touched_at: float | None = None
        settled_at: float | None = None
        try:
            while self.sim.time - started < seconds:
                load = wrench.contact_wrench(self.sim, sense).magnitude if sense else self.tip_force()
                guards.check(self.limits, [0.0, 0.0, load], [0.0, 0.0, 0.0])
                if touched_at is None:
                    lead += speed * self.tick_s
                    if load > CONTACT_FLOOR_N:
                        touched_at = self.sim.time
                        events.append('contact')
                        # Give back the approach step: the hand was still moving at ``speed``.
                        lead = max(0.0, lead - 0.002)
                else:
                    # The arm is stiff even in compliance, so the force error moves the lead in
                    # tenths of a millimetre per tick; a coarse step would overshoot the target.
                    # A deadband keeps the integrator from creeping past a target it has reached.
                    error = target - load
                    step_m = 0.0 if abs(error) < 0.1 else float(np.clip(8e-4 * error, -2e-3, 2e-3))
                    lead = float(np.clip(lead + step_m, 0.0, travel_m))
                if lead > travel_m:
                    events.append('travel_limit')
                    break
                self._command(start + np.array([0.0, 0.0, -lead]))
                self._step()
                loads.append(load)
                trace['t'].append(round(float(self.sim.time), 3))
                trace['load'].append(round(load, 3))
                trace['lead'].append(round(lead, 4))
                if touched_at is not None:
                    if abs(target - load) < 0.35:
                        settled_at = settled_at if settled_at is not None else self.sim.time
                        if self.sim.time - settled_at >= hold_s:
                            break
                    else:
                        settled_at = None
            else:
                events.append('timeout')
            steady = translation.steady(loads, 0.4) or loads[-8:]
            result = {'primitive': 'press', 'events': events, 'force_source': self.force.name,
                      'quantities': {'contact_force': translation.summarize(steady, 'N').to_dict(),
                                     'travel': translation.summarize([lead], 'm').to_dict()},
                      'flags': translation.contact_flags(loads, events),
                      'seconds': round(float(self.sim.time) - started, 3)}
            self.last = {'name': name or f'arm-{self.arm}', 'trace': trace, 'result': result}
            return result
        finally:
            if retreat:
                self._command(start)
                self._step()
            self._set_compliance(False)

    def _press_until_stall(self, *, travel_m: float, seconds: float, speed: float, hold_s: float,
                           retreat: bool, name: str | None) -> dict:
        """Press without a force reading: descend until the hand stops following its command.

        For an arm with no torque sensing this positional stall is the only contact signal there is;
        the result says so in ``force_source`` and reports tracking error instead of newtons.
        """
        start = np.asarray(self.tcp(), float)
        started = float(self.sim.time)
        self._set_compliance(True)
        lead = 0.0
        errors: list[float] = []
        trace = {'t': [], 'lead': [], 'tracking': []}
        events: list[str] = []
        try:
            while self.sim.time - started < seconds:
                lead += speed * self.tick_s
                if lead > travel_m:
                    events.append('travel_limit')
                    break
                commanded = float(start[2] - lead)
                self._command(start + np.array([0.0, 0.0, -lead]))
                self._step()
                measured = float(self.tcp()[2])
                self.force.observe(commanded, measured)
                errors.append(abs(measured - commanded))
                trace['t'].append(round(float(self.sim.time), 3))
                trace['lead'].append(round(lead, 4))
                trace['tracking'].append(round(measured - commanded, 4))
                if self.force.blocked():
                    events.append('contact_stall')
                    for _ in range(max(1, math.ceil(hold_s / self.tick_s))):
                        self._step()
                    break
            else:
                events.append('timeout')
            result = {'primitive': 'press', 'events': events, 'force_source': self.force.name,
                      'quantities': {'tracking_error': translation.summarize(errors[-8:], 'm').to_dict(),
                                     'travel': translation.summarize([lead], 'm').to_dict()},
                      'notes': ['no force available: stopped on a positional stall'],
                      'seconds': round(float(self.sim.time) - started, 3)}
            self.last = {'name': name or f'arm-{self.arm}', 'trace': trace, 'result': result}
            return result
        finally:
            if retreat:
                self._command(start)
                self._step()
            self._set_compliance(False)

    def pick(self, at, *, grip: str | None = None, height: float = 0.05,
             lift: float = 0.15) -> dict:
        """Reach to ``height`` above a part, close on it and lift.

        No contact is needed to grasp here: the world attaches a held object when the pinch point
        comes within reach of it, so the hand stops above the part instead of pressing on it. The
        force loop is used where touching matters, in :meth:`place_entity` and :meth:`press`.
        """
        grip = grip or f'{self.arm}_link6'
        target = np.asarray(at, float)
        self.move([target[0], target[1], target[2] + height], step=0.02)
        self._grip(grip, True)
        holding = bool(self.sim.sensors(self._robot)['grippers'].get(grip, {}).get('holding'))
        self.move([target[0], target[1], target[2] + height + lift], step=0.02)
        return {'primitive': 'pick', 'holding': holding,
                'events': ['grasped'] if holding else ['missed']}

    def pick_entity(self, entity: str, *, grip: str | None = None, height: float = 0.05,
                    lift: float = 0.15, attempts: int = 3, where=None) -> dict:
        """Grasp one named entity and verify the hand actually took it.

        The world attaches whatever is nearest when a gripper closes, which picks the wrong object
        in a scene full of parts; this checks ``attached`` against ``entity`` and retries at a
        different stand-off. The descent may stop short on a colliding hand, which is fine: the
        grasp is decided by proximity, not by reaching the commanded point.
        """
        grip = grip or f'{self.arm}_link6'
        # ``where`` is where perception says the part is; without it World State is used.
        target = np.asarray(where if where is not None else self.sim._entity_pose(entity)['p'], float)
        attached = None
        # Come down over the part itself: a diagonal descent from elsewhere crosses whatever stands
        # between (the airframe), and a colliding hand stops on it before reaching the part.
        self.go_direct([target[0], target[1], target[2] + 0.18])
        for attempt in range(attempts):
            stand_off = height + 0.015 * attempt + (0.03 if attempt % 2 else 0.0)
            self.move([target[0], target[1], target[2] + stand_off], step=0.02)
            self.grip(False)
            self.grip(True)
            attached = self.sim.robots[self._robot].grippers[grip].attached
            if attached == entity:
                break
        if attached != entity:
            return {'primitive': 'pick', 'holding': False, 'events': ['missed'],
                    'attached': attached, 'expected': entity}
        seated = self.seat_in_hand(entity, grip)
        self.move([target[0], target[1], target[2] + height + lift], step=0.02)
        return {'primitive': 'pick', 'holding': True, 'events': ['grasped'], 'attached': attached,
                **seated}

    def slide_in_hand(self, entity: str, offset, grip: str | None = None) -> None:
        """Move a held part by a world offset without turning it (re-grip along its length)."""
        grip = grip or f'{self.arm}_link6'
        current = self.sim._entity_pose(entity)
        moved = {'p': (np.asarray(current['p'], float) + np.asarray(offset, float)).tolist(),
                 'q': current['q']}
        rs = self.sim.robots[self._robot]
        rs.grippers[grip].rel = pose_compose(
            pose_inverse(self.sim.gripper_pose(self._robot, grip)), moved)
        self.sim._follow_attached()
        for _ in range(10):
            self._step()

    def turn_in_hand(self, entity: str, delta: float, grip: str | None = None) -> None:
        """Turn a held part by ``delta`` radians about world up, around the pinch point."""
        grip = grip or f'{self.arm}_link6'
        cosine, sine = math.cos(delta), math.sin(delta)
        turn = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
        centre = np.asarray(self.tcp(), float)
        current = self.sim._entity_pose(entity)
        offset = np.asarray(current['p'], float) - centre
        turned = {'p': (centre + turn @ offset).tolist(),
                  'q': quat_from_matrix(turn @ matrix_from_quat(current['q']))}
        rs = self.sim.robots[self._robot]
        rs.grippers[grip].rel = pose_compose(
            pose_inverse(self.sim.gripper_pose(self._robot, grip)), turned)
        self.sim._follow_attached()
        for _ in range(10):
            self._step()

    def rotate_held(self, entity: str, rotation: np.ndarray, grip: str | None = None) -> None:
        """Rotate a held part by a world rotation matrix, around the pinch point."""
        grip = grip or f'{self.arm}_link6'
        centre = np.asarray(self.tcp(), float)
        current = self.sim._entity_pose(entity)
        offset = np.asarray(current['p'], float) - centre
        turned = {'p': (centre + rotation @ offset).tolist(),
                  'q': quat_from_matrix(rotation @ matrix_from_quat(current['q']))}
        rs = self.sim.robots[self._robot]
        rs.grippers[grip].rel = pose_compose(
            pose_inverse(self.sim.gripper_pose(self._robot, grip)), turned)
        self.sim._follow_attached()
        for _ in range(10):
            self._step()

    def align_axis(self, entity: str, current, target, grip: str | None = None) -> float:
        """Turn a held part until ``current`` points along ``target``; returns the angle turned."""
        source = np.asarray(current, float)
        source = source / float(np.linalg.norm(source))
        goal = np.asarray(target, float)
        goal = goal / float(np.linalg.norm(goal))
        cross = np.cross(source, goal)
        sine = float(np.linalg.norm(cross))
        cosine = float(source @ goal)
        angle = float(math.atan2(sine, cosine))
        if angle < 1e-4:
            return 0.0
        if sine < 1e-6:
            helper = np.array([1.0, 0.0, 0.0]) if abs(source[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(source, helper)
            axis = axis / float(np.linalg.norm(axis))
        else:
            axis = cross / sine
        skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]],
                         [-axis[1], axis[0], 0.0]])
        rotation = np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)
        self.rotate_held(entity, rotation, grip)
        return angle

    def seat_in_hand(self, entity: str, grip: str | None = None) -> dict:
        """Put the grasped part between the pads and close them onto its width.

        A kinematic grasp keeps the offset the part had when the gripper closed, which reads as a
        part floating under the hand. Centring its bounding box on the pinch point and closing the
        pads to the part's narrow horizontal extent makes the picture match the attachment.
        """
        grip = grip or f'{self.arm}_link6'
        obb = self.sim.entity_obb(entity)
        centre = np.asarray(obb.center, float)
        delta = np.asarray(self.tcp(), float) - centre
        current = self.sim._entity_pose(entity)
        wanted = {'p': (np.asarray(current['p'], float) + delta).tolist(), 'q': current['q']}
        rs = self.sim.robots[self._robot]
        rs.grippers[grip].rel = pose_compose(
            pose_inverse(self.sim.gripper_pose(self._robot, grip)), wanted)
        self.sim._follow_attached()
        size = np.asarray(obb.size, float)
        horizontal = sorted([float(size[0]), float(size[1])])
        width = max(0.004, min(0.10, horizontal[0]))
        fingers = _finger_joints(self.sim.template.entity(self._robot), grip)
        actuators = self.sim.build.names[self._robot].actuators
        for joint_id, closed, open_ in fingers:
            actuator = actuators.get(joint_id)
            if actuator is None:
                continue
            direction = 1.0 if open_ > closed else -1.0
            self.sim._set_ctrl(actuator, closed + direction * width / 2)
        for _ in range(30):
            self._step()
        return {'apertureM': round(width, 4),
                'offsetMm': [round(float(value) * 1000, 1) for value in
                             (np.asarray(self.sim._entity_pose(entity)['p'], float) - np.asarray(self.tcp(), float))]}

    def place(self, at, *, grip: str | None = None, force_n: float = 0.7, height: float = 0.10,
              seconds: float = 20.0) -> dict:
        """Carry the held part above ``at``, lower it until it touches, release and retreat.

        The part only feels the surface with ``hold_contacts`` on the world; without it the hand
        stops at its own finger contact and the part is released in mid-air.
        """
        grip = grip or f'{self.arm}_link6'
        self.move([at[0], at[1], at[2] + height], step=0.03)
        press = self.press(force_n, seconds=seconds, travel_m=height + 0.03, hold_s=0.2,
                           speed=0.02, retreat=False)
        self._grip(grip, False)
        self.move([at[0], at[1], at[2] + height], step=0.02)
        return {'primitive': 'place', 'press': press, 'events': press['events'] + ['released']}

    def place_entity(self, entity: str, at, *, grip: str | None = None, hover: float = 0.02,
                     height: float = 0.10) -> dict:
        """Carry a held part so its own root lands at ``at`` and release it there.

        The carry target is the pinch point minus the part's measured offset, so the part, not the
        hand, lands where the caller asked. The release is positional on purpose: a held part keeps
        the gripper's pose every step, so a contact could not stop it — pressing is what the force
        loop is for, and it runs on the part after it has been put down.
        """
        grip = grip or f'{self.arm}_link6'
        goal = np.asarray(at, float)
        self.move([goal[0], goal[1], goal[2] + height], step=0.03)
        for _ in range(3):
            offset = (np.asarray(self.sim._entity_pose(entity)['p'], float)
                      - np.asarray(self.tcp(), float))
            error = goal + [0.0, 0.0, hover] - np.asarray(self.sim._entity_pose(entity)['p'], float)
            if float(np.linalg.norm(error[:2])) < 0.003:
                break
            here = np.asarray(self.tcp(), float)
            self._command([here[0] + error[0], here[1] + error[1], here[2]])
            self._step()
        target = np.asarray(self.sim._entity_pose(entity)['p'], float) - offset
        self.move([target[0], target[1], goal[2] + hover - offset[2]], step=0.01, settle_s=0.3)
        self._grip(grip, False)
        self.move([goal[0], goal[1], goal[2] + height], step=0.02)
        return {'primitive': 'place', 'events': ['released'],
                'roots': [round(float(value), 4) for value in self.sim._entity_pose(entity)['p']]}

    def put_tool_on(self, tip_now, head, *, gap: float = 0.008, hold_s: float = 1.0,
                    step: float = 0.005) -> dict:
        """Bring a held tool's tip to ``gap`` above a fastener head and hold it there.

        The arm has no torque sensing and this world's fastener model is geometric, so driving is
        an alignment task: the tool's tip has to sit on the head, inside the gate, and the
        fastener engages there. The method reports the residual tip-to-head distance it achieved
        and never claims a force it cannot measure.

        :param tip_now: callable returning the tool tip's world position (metres).
        :param head: world position the tip should sit ``gap`` above.
        :param gap: stand-off above the head, metres; must stay inside the fastener's gate.
        :param hold_s: seconds to hold the aligned pose.
        :param step: waypoint spacing of the alignment move, metres.
        :returns: ``primitive``, ``events`` and the residual ``tip_error`` in millimetres.
        """
        target = np.asarray(head, float) + np.array([0.0, 0.0, float(gap)])
        for _ in range(4):
            error = target - np.asarray(tip_now(), float)
            if float(np.linalg.norm(error)) < 0.002:
                break
            here = np.asarray(self.tcp(), float)
            self._command(here + error)
            self._wait(0.4)
        for _ in range(max(1, math.ceil(hold_s / self.tick_s))):
            self._step()
        residual = float(np.linalg.norm(np.asarray(tip_now(), float) - target)) * 1000.0
        events = ['aligned'] if residual < 10.0 else ['misaligned']
        result = {'primitive': 'put_tool_on', 'events': events,
                  'tip_error_mm': round(residual, 2),
                  'quantities': {'tip_error': {'mean': round(residual, 2), 'sigma': 0.0,
                                               'samples': 1, 'unit': 'mm'}}}
        self.last = {'name': 'put_tool_on', 'trace': {}, 'result': result}
        return result

    # ---------------------------------------------------------------- internals
    def _command(self, tcp) -> None:
        """Command the joints that put the pinch point at ``tcp`` with the tool down.

        ``ik.solve_tool`` takes the *link6* pose, so the pinch point is converted the same way the
        skill layer does; passing a pinch point straight in lands the hand offset along the tool.
        """
        self.skills._sync(self.arm)
        target = self.skills._link6_target(list(np.asarray(tcp, float)), _tool_down())
        joints, _ = self.skills.ik.solve_tool(self.arm, target['p'], target['q'],
                                              max_tilt=TOOL_TILT_CAP,
                                              q_init=self.skills.ik.current(self.arm))
        self.skills._command({'joints': dict(zip(self._joints, joints, strict=True))})

    def grip(self, close: bool = True, grip: str | None = None) -> None:
        """Close or open the hand; a closed hand presses with one narrow contact, not two pads."""
        self._grip(grip or f'{self.arm}_link6', close)

    def _grip(self, grip: str, close: bool) -> None:
        """Close or open one gripper and let the fingers settle."""
        self.sim.command(self._robot, {'gripper': {grip: 'close' if close else 'open'}})
        for _ in range(max(1, math.ceil(0.5 / self.tick_s))):
            self._step()

    def _step(self) -> None:
        for _ in range(max(1, math.ceil(self.tick_s / self.sim.timestep))):
            self.sim.step()

    def _wait(self, seconds: float, tolerance: float = 0.05) -> None:
        """Step until every joint is within ``tolerance`` of its target or ``seconds`` pass."""
        deadline = float(self.sim.time) + seconds
        target = np.asarray([self.sim.data.ctrl[actuator] for actuator in self._actuators], float)
        while float(self.sim.time) < deadline:
            self._step()
            current = self.sim.sensors(self._robot)['joints']
            if np.max(np.abs(np.asarray([current[name] for name in self._joints], float)
                             - target)) < tolerance:
                return

    def _set_compliance(self, on: bool) -> None:
        if on:
            self._restore = []
            for actuator in self._actuators:
                kp = float(self.sim.model.actuator_gainprm[actuator, 0])
                self._restore.append((actuator, kp))
                self.sim.model.actuator_gainprm[actuator, 0] = kp * self.compliance
                self.sim.model.actuator_biasprm[actuator, 1] = -kp * self.compliance
        else:
            for actuator, kp in self._restore:
                self.sim.model.actuator_gainprm[actuator, 0] = kp
                self.sim.model.actuator_biasprm[actuator, 1] = -kp
            self._restore = []
