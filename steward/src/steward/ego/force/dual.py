"""Plan one mobile base pose that serves both arms at once.

Two hands on one chassis share a single base pose, so "the left hand screws while the right hand
holds the part" is not two plans; it is one base that keeps *both* work points inside their arm's
comfortable band. Solving that arm by arm is how this project kept landing in a dead end — the
right hand could reach the gear only from a base that put the screw head out of the left hand's
reach, and vice versa.

:func:`plan_dual` sweeps candidate chassis poses against the IK model (no physics stepping, so a
sweep costs milliseconds per pose), asks each arm for the best posture it can find for its own work
point, and keeps the pose whose worst arm is closest to its target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from steward.assets.cobot import TCP_OFFSET
from steward.ego.cobot_skills import _tool_down
from steward.math3d import pose_compose


@dataclass(frozen=True)
class Task:
    """One work point and the arm that has to serve it."""

    arm: str
    point: Sequence[float]
    name: str = ''


@dataclass(frozen=True)
class Plan:
    """A base pose with one posture per task, and how far each pinch point lands from its target."""

    base: tuple[float, float, float]
    postures: list[dict]
    worst_m: float

    @property
    def feasible(self) -> bool:
        """Whether every task landed within its tolerance."""
        return all(entry['feasible'] for entry in self.postures)

    def to_dict(self) -> dict:
        """JSON-safe form for a report."""
        return {'base': [round(float(value), 4) for value in self.base],
                'worstM': round(float(self.worst_m), 4), 'feasible': self.feasible,
                'tasks': [{'arm': entry['arm'], 'name': entry['name'],
                           'errorM': round(float(entry['errorM']), 4),
                           'feasible': entry['feasible']} for entry in self.postures]}


def _solve(skills, arm: str, point: Sequence[float], tool, seeds: list[list[float]]) -> dict | None:
    """Best posture one arm can find for ``point``, or None when every seed is refused."""
    ik = skills.ik
    wanted = np.asarray(point, float)
    link6 = skills._link6_target(wanted.tolist(), tool)  # noqa: SLF001
    saved = ik.current(arm)
    best = None
    try:
        for seed in seeds:
            try:
                joints, tilt = ik.solve_tool(arm, link6['p'], link6['q'],
                                             max_tilt=0.6, q_init=seed)
            except Exception:  # noqa: BLE001 - a refused seed is a seed to skip
                continue
            landed = np.asarray(pose_compose(ik.fk(arm, joints),
                                             {'p': list(TCP_OFFSET),
                                              'q': [1.0, 0.0, 0.0, 0.0]})['p'], float)
            error = float(np.linalg.norm(landed - wanted))
            if best is None or error < best['errorM']:
                best = {'joints': list(joints), 'errorM': error, 'tiltRad': float(tilt),
                        'landed': landed.tolist()}
    finally:
        ik.set_joints(arm, saved)
    return best


def apply_dual(skills, hands: dict, plan: Plan, *, settle_s: float = 0.8) -> dict:
    """Drive to the planned base, then put each arm in its planned posture.

    The base goes first: commanding an arm to a world-frame target before the chassis is where the
    plan assumed it would be lands the hand somewhere else entirely.
    """
    if not plan.postures:
        raise ValueError('the plan has no postures to apply')
    first = next(iter(hands.values()))
    first.base_to(float(plan.base[0]), float(plan.base[1]), float(plan.base[2]))
    for entry in plan.postures:
        hand = hands[entry['arm']]
        if entry.get('joints') is None:
            continue
        hand.skills._command({'joints': dict(zip(hand._joints, entry['joints'], strict=True))})  # noqa: SLF001
        hand._wait(settle_s)  # noqa: SLF001
    landed = {}
    for entry in plan.postures:
        hand = hands[entry['arm']]
        tcp = np.asarray(hand.tcp(), float)
        hand.skills._sync(entry['arm'])  # noqa: SLF001
        measured = np.asarray([hand.sim.sensors(hand._robot)['joints'][name]  # noqa: SLF001
                               for name in hand._joints], float)
        planned = np.asarray(entry['joints'], float)
        landed[entry['arm']] = {
            'tcp': tcp.tolist(),
            'errorM': float(np.linalg.norm(tcp - np.asarray(entry['point'], float))),
            # A joint that stays this far from its command is a posture the motors cannot hold:
            # the IK called it reachable, the torque limits say otherwise.
            'jointErrorRad': float(np.max(np.abs(measured - planned))),
        }
    return landed


def _command(skills, hand, joints) -> None:
    """Put one arm in a posture, if a posture was found for it."""
    if joints is None:
        return
    hand.skills._command({'joints': dict(zip(hand._joints, joints, strict=True))})  # noqa: SLF001


def plan_dual(skills, tasks: Sequence[Task], *, tolerance: float = 0.03, tool=None,
              xs: Sequence[float] = (-0.45, -0.40, -0.35, -0.30),
              ys: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20),
              yaws: Sequence[float] = (0.0,)) -> Plan | None:
    """Sweep base poses and return the one whose worst arm is closest to its work point.

    Candidate bases are expressed as offsets from the *first* task's point, because that is the
    point the whole pose has to be judged against: ``x`` is how far the base stands back from it and
    ``y`` how far it stands aside. ``yaws`` are absolute.
    """
    if not tasks:
        raise ValueError('plan_dual needs at least one task')
    anchor = np.asarray(tasks[0].point, float)
    ik = skills.ik
    tool = tool if tool is not None else _tool_down()
    seeds = {task.arm: [ik.current(task.arm), ik.neutral(task.arm)] for task in tasks}
    best: Plan | None = None
    for dx in xs:
        for dy in ys:
            base = (float(anchor[0]) + float(dx), float(anchor[1]) + float(dy), 0.0)
            for yaw in yaws:
                ik.set_base(base[0], base[1], float(yaw))
                postures = []
                for task in tasks:
                    found = _solve(skills, task.arm, task.point, tool, seeds[task.arm])
                    error = float('inf') if found is None else found['errorM']
                    postures.append({'arm': task.arm, 'name': task.name,
                                     'point': [float(value) for value in task.point],
                                     'errorM': error, 'feasible': error <= tolerance,
                                     'tiltRad': 0.0 if found is None else found['tiltRad'],
                                     'landed': None if found is None else found['landed'],
                                     'joints': None if found is None else found['joints']})
                worst = max(entry['errorM'] for entry in postures)
                if best is None or worst < best.worst_m:
                    best = Plan(base=base, postures=postures, worst_m=worst)
    if best is not None:
        ik.set_base(0.0, 0.0, 0.0)
    return best
