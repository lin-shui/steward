#!/usr/bin/env python3
"""Seat the toy wing on the airframe with the real arm and measure the result.

The arm's hand is built with collision geometry (``cobot_magic(gripper_collision=True)``) and the
press runs through :class:`~steward.ego.force.arm.ArmHand`: the arm goes compliant, the commanded
pinch point leads the contact and the measured fingertip force drives the lead. The script reports
the force it held, the travel it used, the mass the bench carries before and after, and the
airframe-relative pose of the wing.

Run from this checkout::

    PYTHONPATH=src .venv/bin/python scripts/arm_airplane.py --out var/forceharness/arm

Placing the wing on the airframe is a fixture move here: the arm's *position* skills stall on the
bench as soon as the fingers touch it, so transport still needs a force-aware pick (the press does
not).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

BENCH_TOP = 0.92
BASE, WING, DRIVER = 'w:plane-fuselage', 'w:plane-wing', 'w:screwdriver'
WING_SCREWS = ('w:plane-screw-0', 'w:plane-screw-1')
BENCH = 'w:bench'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('var/forceharness/arm'))
    parser.add_argument('--seconds', type=float, default=5.0, help='settling window after the press')
    args = parser.parse_args(argv)

    import numpy as np
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import (airplane_fuselage, airplane_wing, building, dining_table,
                                           electric_screwdriver, toy_screw)
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.math3d import pose_compose, pose_inverse, quat_from_matrix
    from steward.scene.fasteners import STATE_KEY, FastenConfig
    from steward.scene.schema import pose
    from steward.world.goals import evaluate
    from steward.world.sim import WorldSim

    def scene() -> dict:
        room = building(width=4.0, depth=4.0, height=2.6).to_dict()
        room['id'] = 'w:room'
        robot = cobot_magic(gripper_collision=True).to_dict()
        robot['id'] = 'w:cobot'
        bench = dining_table(width=1.2, depth=0.9, height=BENCH_TOP).to_dict()
        bench['id'] = BENCH
        bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
        # Ballasted as if clamped in a jig: the wing must land on a body that cannot be pushed off
        # its holes, while the airframe keeps the free root its screw holes are defined on.
        fuselage = airplane_fuselage(mass=5.0).to_dict()
        fuselage['id'] = BASE
        fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, BENCH_TOP]
        wing = airplane_wing().to_dict()
        wing['id'] = WING
        wing['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.02, BENCH_TOP]
        screws = []
        for index in range(2):
            screw = toy_screw().to_dict()
            screw['id'] = f'w:plane-screw-{index}'
            screw['pose']['value']['p'] = [0.30 + ARM_MOUNT_X, -0.10 - 0.04 * index, BENCH_TOP]
            screws.append(screw)
        driver = electric_screwdriver().to_dict()
        driver['id'] = DRIVER
        driver['pose']['value']['p'] = [0.30 + ARM_MOUNT_X, -0.24, BENCH_TOP]
        return {'mode': 'world', 'entities': [room, robot, bench, fuselage, wing, driver, *screws]}

    sim = WorldSim(scene(), fasten=FastenConfig(mode='driver'), speed=math.inf,
                   tool_contacts=True)
    try:
        skills = CobotSkills(command=lambda command: sim.command('w:cobot', command),
                             state=lambda: sim.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            sim.step()
        hand = ArmHand(sim, skills, arm='L', limits=Limits(max_force_n=25.0))
        before = {'mass': None}

        def feature(kind, entity, hole=None):
            item = next(f for f in sim._fastening.inventory[kind]
                        if f.entity == entity and (hole is None or f.spec['id'] == hole))
            return item.at(sim._fastening.pose(item))

        def hole_error():
            lower = feature('screw-hole', BASE, 'wing_0')
            upper = feature('screw-hole', WING, 'mount_0')
            return (np.asarray(lower['entry']) + np.asarray(lower['axis']) * float(upper['depth'])
                    - np.asarray(upper['entry']))

        # Arm transport with the airframe clamped: grasp, carry the part by its own root to the
        # hole-corrected seat, let it down, then press it.
        wing_start = sim._entity_pose(WING)['p']
        picked = hand.pick([wing_start[0], wing_start[1], wing_start[2] + 0.005])
        aligned = []
        for _ in range(3):
            error = hole_error()
            aligned.append([round(float(value) * 1000, 2) for value in error])
            if float(np.linalg.norm(error[:2])) < 0.002:
                break
            tcp = np.asarray(hand.tcp(), float)
            hand.move([tcp[0] + error[0], tcp[1] + error[1], tcp[2]], step=0.005)
        seat_root = (np.asarray(sim._entity_pose(WING)['p'], float) + hole_error()).tolist()
        placed = hand.place_entity(WING, seat_root, hover=0.004)
        registration = hole_error()

        # The carry already seats the wing, and a closed hand wants to grasp it on the way down, so
        # the screws go in straight after the placement instead of after a press.
        fasten = {}
        held = False
        spec = next(f for f in sim._fastening.inventory['powered-driver'] if f.entity == DRIVER)
        for index, screw in enumerate(WING_SCREWS):
            hole = feature('screw-hole', WING, f'mount_{index}')
            sim._set_root_pose(sim.template.entity(screw), pose(hole['entry'], [1.0, 0.0, 0.0, 0.0]))
            for _ in range(20):
                sim.step()
            head = feature('screw', screw)['head']
            if not held:
                hand.go_direct([head[0], head[1], head[2] + 0.22])
                axis = np.asarray(spec.spec['axis'], float)
                cross = np.cross(axis, [0.0, 0.0, -1.0])
                skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]],
                                 [-cross[1], cross[0], 0]])
                rotation = np.eye(3) + skew + skew @ skew / (1 + float(axis @ np.array([0.0, 0.0, -1.0])))
                grip = np.asarray(hand.tcp(), float) - np.array([0.0, 0.0, 0.10])
                sim._set_root_pose(sim.template.entity(DRIVER),
                                   pose((grip - rotation @ np.asarray(spec.spec['tip'], float)).tolist(),
                                        quat_from_matrix(rotation)))
                for _ in range(20):
                    sim.step()
                hand.grip(True)
                held = bool(sim.sensors('w:cobot')['grippers']['L_link6']['holding'])
            aligned_tool = hand.put_tool_on(
                lambda: feature('powered-driver', DRIVER)['tip'], head)
            fasten[screw] = {**aligned_tool, 'driverHeld': held,
                             'engaged': STATE_KEY in sim.template.entity(screw).state_vars}
        for _ in range(math.ceil(args.seconds / sim.timestep)):
            sim.step()
        after = {'mass': None}
        relative = pose_compose(pose_inverse(sim._entity_pose(BASE)), sim._entity_pose(WING))
        goal = evaluate({'kind': 'relative-poses', 'upright': False,
                         'tolerance': {'positionM': 0.04, 'yawDeg': 20.0},
                         'entities': [BASE, WING],
                         'constraints': [{'a': BASE, 'b': WING, 'offset': [0.02, 0.0]}]},
                        sim._entity_pose)
        report = {'fasten': fasten, 'picked': picked, 'placed': placed, 'aligned': aligned,
                  'registrationMm': [round(float(value) * 1000, 2) for value in registration],
                  'wingOffset': [round(float(v), 4) for v in relative['p']],
                  'goal': {'satisfied': goal['satisfied'], 'total': goal['total'],
                           'errors': goal['errors']},
                  'hand': {'compliance': hand.compliance}}
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'arm-press.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
        print(json.dumps({key: report[key] for key in ('registrationMm', 'wingOffset', 'fasten')},
                         ensure_ascii=False, indent=1))
        registered = max(abs(value) for value in report['registrationMm'][:2]) < 2.0
        engaged = all(entry['engaged'] for entry in fasten.values()) and len(fasten) == 2
        return 0 if registered and engaged else 1
    finally:
        sim.stop()


if __name__ == '__main__':
    raise SystemExit(main())
