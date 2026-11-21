"""The toy-airplane workshop behind the Ego API force routes.

``ForceWorkshop`` owns one WorldSim of the workshop kit, one :class:`Harness` and the invisible grip
fixture that stands in for the hands. It exposes the model-facing actions the Ego API serves:
``state`` (what is on the table and what is fastened), ``seat`` (put a loose part 15 mm above its
seat), ``flip``/``upright`` (roll the welded assembly), and the three force primitives ``press``,
``drive`` and ``weigh``.

Fixtures move parts; only the primitives apply force, and only they report contact force, insertion
and carried mass. The service is meant for the workshop scene only: the seat rules and the screw kit
are the airplane kit's.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import mujoco
import numpy as np

from steward.ego.force import guards, primitives
from steward.math3d import matrix_from_quat, pose_compose, quat_from_axis_angle
from steward.net import HttpError, JsonServer
from steward.scene.fasteners import STATE_KEY, FastenConfig
from steward.scene.schema import pose
from steward.world.goals import evaluate
from steward.world.sim import WorldSim

BASE, WING, GEAR, TOOL = 'w:plane-fuselage', 'w:plane-wing', 'w:plane-gear', 'w:screwdriver'
WING_SCREWS = ('w:plane-screw-0', 'w:plane-screw-1')
GEAR_SCREWS = ('w:plane-screw-2', 'w:plane-screw-3')
TABLE = 'w:table-plane'
FIXTURE = 'w:grip-fixture'
PARTS = (BASE, WING, GEAR)
SCREWS = WING_SCREWS + GEAR_SCREWS
AIRPLANE = {'kind': 'relative-poses', 'upright': False,
            'tolerance': {'positionM': 0.04, 'yawDeg': 20.0},
            'entities': [BASE, WING, GEAR],
            'constraints': [{'a': BASE, 'b': WING, 'offset': [0.02, 0.0]},
                            {'a': BASE, 'b': GEAR, 'offset': [0.0, 0.0]}]}
TASK = ('组装玩具飞机：把机翼放到机身顶部并对准两个机翼孔，拧上两颗螺丝；把装好的飞机翻成腹面朝上，'
        '把起落架对准机身底面的两个起落架孔，再拧上两颗螺丝；最后把飞机翻回正立。')


@dataclass
class ForceWorkshop:
    """Model-facing workshop actions over one WorldSim; every method takes the workshop lock."""

    scene: dict
    limits: guards.Limits = field(default_factory=guards.Limits)
    appearance: str = 'textured'
    blind: bool = False
    sim: WorldSim = field(init=False)
    harness: primitives.Harness = field(init=False)
    upright_q: list = field(init=False)
    seated: set[str] = field(init=False, default_factory=set)
    _lock: threading.RLock = field(init=False, default_factory=threading.RLock)

    def __post_init__(self) -> None:
        self.sim = WorldSim(self.scene, fasten=FastenConfig(mode='driver'), appearance=self.appearance,
                            speed=math.inf)
        self.harness = primitives.Harness(self.sim, self.limits)
        self._settle(0.4)
        self.upright_q = self.sim._entity_pose(BASE)['q']
        self.seated: set[str] = set()

    def close(self) -> None:
        """Stop the world; safe to call once."""
        self.sim.stop()

    # ---------------------------------------------------------------- actions
    def state(self) -> dict:
        """Parts, screw engagement, welded members and goal progress, in world metres."""
        with self._lock:
            self._settle(0.05)
            parts = {}
            for eid in PARTS:
                current = self.sim._entity_pose(eid)
                parts[eid] = {'position': [round(float(v), 4) for v in current['p']],
                              'bottomZ': round(self._bounds(eid)[0], 4),
                              'welded': eid in self.sim._fastening.component(BASE)}
            return {'task': TASK, 'tableTopZ': round(self._bounds(TABLE)[1], 4), 'parts': parts,
                    'seated': sorted(self.seated),
                    'screws': {screw: self._screw_state(screw) for screw in SCREWS},
                    'goal': evaluate(AIRPLANE, self.sim._entity_pose),
                    'actions': {'ego_workshop': ['state', 'seat', 'flip', 'upright'],
                                'ego_force': ['press', 'drive', 'weigh']}}

    def seat(self, part: str) -> dict:
        """Put a loose part 15 mm above its seat; the caller presses it down with ``press``."""
        with self._lock:
            if part not in (WING, GEAR):
                raise HttpError(409, f'seat: {part!r} has no seat rule; use {WING} or {GEAR}')
            if part in self.sim._fastening.component(BASE):
                raise HttpError(409, f'seat: {part!r} is already welded to the airframe')
            target = pose(self._seat_target(part), self.upright_q)
            drop = dict(target, p=[target['p'][0], target['p'][1], target['p'][2] + 0.015])
            self._set_pose(part, drop)
            mujoco.mj_forward(self.sim.model, self.sim.data)
            self.seated.add(part)
            return {'action': 'seat', 'part': part, 'above': [round(float(v), 4) for v in drop['p']],
                    'hint': 'call ego_force press on this part to bring it onto its seat'}

    def flip(self) -> dict:
        """Roll the welded assembly 180 degrees about world x and set it belly up on the table."""
        with self._lock:
            self._require_assembly()
            base = self.sim._entity_pose(BASE)
            lifted = {'p': [base['p'][0], base['p'][1], base['p'][2] + 0.25], 'q': self.upright_q}
            self._place_component(lifted)
            self._settle(0.15)
            flipped = {'p': lifted['p'], 'q': pose_compose(pose(q=self.upright_q), pose(q=[0, 1, 0, 0]))['q']}
            self._place_component(flipped)
            self._transport(flipped)
            self._settle(0.8)
            return {'action': 'flip', 'base': self._pose_dict(BASE), 'parts': [self._pose_dict(eid) for eid in PARTS]}

    def upright(self) -> dict:
        """Roll the welded assembly back upright and set it down on the table."""
        with self._lock:
            self._require_assembly()
            base = self.sim._entity_pose(BASE)
            lifted = {'p': [base['p'][0], base['p'][1], base['p'][2] + 0.25], 'q': self.upright_q}
            self._place_component(lifted)
            self._settle(0.15)
            self._transport({'p': [base['p'][0], base['p'][1], base['p'][2]], 'q': self.upright_q})
            self._settle(0.4)
            return {'action': 'upright', 'parts': [self._pose_dict(eid) for eid in PARTS]}

    def press(self, entity: str, force_n: float = 1.0) -> dict:
        """Press a seated part down onto its seat until it measures contact, then hold ``force_n``."""
        with self._lock:
            if entity not in (WING, GEAR):
                raise HttpError(409, f'press: {entity!r} is not a part this hand seats; use {WING} or {GEAR}')
            if entity not in self.seated:
                raise HttpError(409, f'press: seat {entity!r} above its seat first')
            if self.blind:
                self._settle(0.6)
                return self._record_blind('press', {'entity': entity}, ['released'])
            against = {BASE} if entity == WING else {BASE, WING}
            result = self.harness.press(entity, [0, 0, -1], _force(force_n), against=against,
                                        seconds=4.0, hold_s=0.3, name=f'seat-{entity}')
            return {'action': 'press', 'entity': entity, **result.to_dict()}

    def drive(self, screw: str, force_n: float = 1.5) -> dict:
        """Stand a screw in the next free hole of its part, then press it until it engages."""
        with self._lock:
            if screw not in SCREWS:
                raise HttpError(409, f'drive: {screw!r} is not one of {list(SCREWS)}')
            if STATE_KEY in self.sim.template.entity(screw).state_vars:
                raise HttpError(409, f'drive: {screw!r} is already engaged')
            part = WING if screw in WING_SCREWS else GEAR
            if part not in self.seated:
                raise HttpError(409, f'drive: seat and press {part!r} first')
            index = int(screw.rsplit('-', 1)[1]) % 2
            hole = self._feature('screw-hole', part, f'mount_{index}')
            self._set_pose(screw, pose(hole['entry'], self.sim._entity_pose(part)['q']))
            mujoco.mj_forward(self.sim.model, self.sim.data)
            if self.blind:
                for _ in range(math.ceil(4.0 / self.sim.timestep)):
                    self._hold_tool_at(screw)
                    self.sim.step()
                    if STATE_KEY in self.sim.template.entity(screw).state_vars:
                        break
                engaged = STATE_KEY in self.sim.template.entity(screw).state_vars
                return self._record_blind('drive', {'screw': screw},
                                          ['engaged'] if engaged else ['timeout'])
            result = self.harness.drive(
                screw, follow=lambda: self._hold_tool_at(screw),
                done=lambda: STATE_KEY in self.sim.template.entity(screw).state_vars,
                force_n=_force(force_n), seconds=6.0, against={BASE, WING, GEAR}, name=screw)
            self._park_tool()
            return {'action': 'drive', 'screw': screw, 'part': part, **result.to_dict()}

    def weigh(self, entities) -> dict:
        """Report the mass the table carries for an assembly, from contact load only."""
        with self._lock:
            members = [BASE, WING, GEAR] if entities is None else list(entities)
            unknown = [eid for eid in members if eid not in PARTS]
            if unknown:
                raise HttpError(409, f'weigh: unknown entities {unknown}; use {list(PARTS)}')
            result = self.harness.weigh(members, supports={TABLE}, seconds=0.4)
            return {'action': 'weigh', 'entities': members, **result.to_dict()}

    def measure(self, seconds: float = 5.0) -> dict:
        """Goal progress, engaged screws, welded members and the drift of a settling window."""
        with self._lock:
            before = {eid: self.sim._entity_pose(eid) for eid in PARTS}
            self._settle(seconds)
            drift = max(float(np.linalg.norm(np.asarray(self.sim._entity_pose(eid)['p']) - before[eid]['p']))
                        for eid in PARTS)
            turn = max(2 * math.acos(min(1.0, abs(float(np.dot(self.sim._entity_pose(eid)['q'],
                                                           before[eid]['q']))))) for eid in PARTS)
            engaged = sum(1 for screw in SCREWS if STATE_KEY in self.sim.template.entity(screw).state_vars)
            return {'goal': evaluate(AIRPLANE, self.sim._entity_pose),
                    'screwsEngaged': engaged, 'component': sorted(self.sim._fastening.component(BASE)),
                    'driftM': drift, 'turnDeg': math.degrees(turn), 'seconds': seconds,
                    'tableTopZ': round(self._bounds(TABLE)[1], 4),
                    'parts': {eid: {'position': [round(float(v), 4) for v in self.sim._entity_pose(eid)['p']],
                                    'bottomZ': round(self._bounds(eid)[0], 4)} for eid in PARTS}}

    # ---------------------------------------------------------------- helpers
    def _record_blind(self, primitive: str, call: dict, events: list[str]) -> dict:
        entry = {'primitive': primitive, 'events': events, 'quantities': {}, 'flags': [],
                 'seconds': 0.0, 'blind': True}
        self.harness.calls.append({'call': dict(primitive=primitive, **call), 'return': entry})
        return {'action': primitive, **entry}

    def _require_assembly(self) -> None:
        if WING not in self.sim._fastening.component(BASE):
            raise HttpError(409, 'the wing is not fastened yet; assemble and fasten it first')

    def _seat_target(self, part: str) -> list[float]:
        if part == WING:
            base = self.sim._entity_pose(BASE)
            return (np.asarray(base['p'], float) + [0.02, 0.0, 0.041]).tolist()
        lower = self._feature('screw-hole', BASE, 'gear_1')
        gear = next(f for f in self.sim._fastening.inventory['screw-hole']
                    if f.entity == GEAR and f.spec['id'] == 'mount_0')
        rotation = matrix_from_quat(self.upright_q)
        return (lower['entry'] + lower['axis'] * gear.spec['depth']
                - rotation @ np.asarray(gear.spec['entry'])).tolist()

    def _screw_state(self, screw: str) -> dict:
        engaged = STATE_KEY in self.sim.template.entity(screw).state_vars
        current = self.sim._entity_pose(screw)
        return {'engaged': engaged, 'position': [round(float(v), 4) for v in current['p']]}

    def _pose_dict(self, eid: str) -> dict:
        current = self.sim._entity_pose(eid)
        return {'entity': eid, 'position': [round(float(v), 4) for v in current['p']]}

    def _bounds(self, eid: str) -> tuple[float, float]:
        low, high = [], []
        for gid in range(self.sim.model.ngeom):
            if self.sim._body_entity.get(int(self.sim.model.geom_bodyid[gid])) != eid:
                continue
            size, kind = self.sim.model.geom_size[gid], self.sim.model.geom_type[gid]
            z = self.sim.data.geom_xmat[gid].reshape(3, 3)[2]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                half = float(np.abs(z) @ size)
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                half = float(size[0] * np.linalg.norm(z[:2]) + size[1] * abs(z[2]))
            else:
                raise ValueError(f'unexpected kit geometry {kind}')
            centre = float(self.sim.data.geom_xpos[gid, 2])
            low.append(centre - half)
            high.append(centre + half)
        return min(low), max(high)

    def _feature(self, kind: str, eid: str, hole: str | None = None) -> dict:
        feature = next(f for f in self.sim._fastening.inventory[kind]
                       if f.entity == eid and (hole is None or f.spec['id'] == hole))
        return feature.at(self.sim._fastening.pose(feature))

    def _set_pose(self, eid: str, target: dict) -> None:
        self.sim._set_root_pose(self.sim.template.entity(eid), target)

    def _settle(self, seconds: float) -> None:
        for _ in range(math.ceil(seconds / self.sim.timestep)):
            self.sim.step()

    def _place_component(self, target: dict) -> None:
        for eid, at in self.sim._fastening.targets(BASE, target).items():
            self._set_pose(eid, at)
        mujoco.mj_forward(self.sim.model, self.sim.data)

    def _transport(self, target: dict, clear: float = 0.001) -> None:
        members = self.sim._fastening.component(BASE)
        self._place_component(target)
        bottom = min(self._bounds(eid)[0] for eid in members)
        self._place_component(dict(target, p=[target['p'][0], target['p'][1],
                                              target['p'][2] + self._bounds(TABLE)[1] + clear - bottom]))

    def _hold_tool_at(self, screw: str) -> None:
        rs = self.sim.robots[FIXTURE]
        grip = rs.grippers['grip']
        if grip.attached != TOOL:
            self.sim._release(rs, grip)
            grip.attached, grip.rel, grip.closed = TOOL, pose(), True
            self.sim._suspend_contacts(rs, grip)
        self._set_pose(FIXTURE, self._tool_pose(screw))
        self.sim._follow_attached()
        mujoco.mj_forward(self.sim.model, self.sim.data)

    def _tool_pose(self, screw: str) -> dict:
        sample = self._feature('screw', screw)
        q = pose_compose(pose(q=sample['pose']['q']), pose(q=quat_from_axis_angle([0, 1, 0], math.pi / 2)))['q']
        bit = next(f.spec['tip'] for f in self.sim._fastening.inventory['powered-driver'] if f.entity == TOOL)
        return pose(sample['head'] - matrix_from_quat(q) @ np.asarray(bit), q)

    def _park_tool(self) -> None:
        """Release the driver and put it far from the assembly: a tool resting on the parts would be weighed."""
        rs = self.sim.robots[FIXTURE]
        self.sim._release(rs, rs.grippers['grip'])
        rs.grippers['grip'].closed = False
        self._set_pose(TOOL, {'p': [0.0, 0.0, 2.0], 'q': [1.0, 0.0, 0.0, 0.0]})
        mujoco.mj_forward(self.sim.model, self.sim.data)


def _force(value) -> float:
    force = float(value if value is not None else 1.0)
    if not math.isfinite(force) or force <= 0:
        raise HttpError(409, f'force must be a positive number of newtons, got {value!r}')
    return force


def serve(workshop: ForceWorkshop, port: int = 0) -> JsonServer:
    """Serve a workshop over the Ego API force routes; returns the bound server."""
    lock = workshop._lock

    def guarded(fn):
        def wrapped(query, body):
            try:
                with lock:
                    return fn(query, body or {})
            except HttpError:
                raise
            except KeyError as exc:
                raise HttpError(404, str(exc).strip("'")) from None
            except (RuntimeError, ValueError) as exc:
                raise HttpError(409, str(exc)) from None
        return wrapped

    def force(query, body):
        action = body.get('action')
        if action == 'press':
            return workshop.press(str(body.get('entity')), body.get('forceN'))
        if action == 'drive':
            return workshop.drive(str(body.get('entity')), body.get('forceN'))
        if action == 'weigh':
            return workshop.weigh(body.get('entities'))
        raise HttpError(409, f"force: unknown action {action!r}; use press, drive or weigh")

    def fixture(query, body):
        action = body.get('action')
        if action == 'state':
            return workshop.state()
        if action == 'seat':
            return workshop.seat(str(body.get('part')))
        if action == 'flip':
            return workshop.flip()
        if action == 'upright':
            return workshop.upright()
        raise HttpError(409, f"workshop: unknown action {action!r}; use state, seat, flip or upright")

    handlers = {("GET", "/ego/state"): guarded(lambda q, b: workshop.state()),
                ("GET", "/ego/summary"): guarded(lambda q, b: workshop.state()),
                ("POST", "/ego/force"): guarded(force),
                ("POST", "/ego/workshop"): guarded(fixture)}
    return JsonServer(handlers, port=port, name="force-workshop")
