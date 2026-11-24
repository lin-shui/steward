#!/usr/bin/env python3
"""Assemble the airplane with the arm feeding the fasteners by hand (experimental).

Each stage runs as a checked step sequence: a step declares the hand state it needs and the end
state it promises, so a run stops at the first violation and names it. Today it reports: both wing
screws insert, the driver is taken, and the first drive does not engage — after which the sequence
catches the real consequence, that the driver is still in the hand when the next insert starts.

Unlike ``arm_airplane.py``, nothing here is teleported into place: the arm picks each screw off
the bench, stands it along its hole, lowers the tip into the bore and lets go; it picks the driver,
turns it bit-down and drives it to each head. The wing stage runs end to end (both wing screws
engage). The gear stage stops at the first insertion: a screw pushed into a free part slides it,
so the gear needs a second hand or a clamp while its first screw goes in — which is why
``arm_airplane.py`` still feeds that stage through the fixture.

The arm carries each part by its own root to the seat the airframe's screw holes define, lets it
down, then puts the held driver's bit on each screw head. The twin has no torque sensing and this
world's fastener gate is geometric, so fastening is an alignment task. The airframe is ballasted as
if clamped, and the flip between the wing and the gear is a fixture move because the arms cannot
roll an 18 cm body.

Run from this checkout::

    PYTHONPATH=src .venv/bin/python scripts/arm_airplane.py --out var/forceharness/arm
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

BENCH_TOP = 0.92
BASE, WING, GEAR, DRIVER = 'w:plane-fuselage', 'w:plane-wing', 'w:plane-gear', 'w:screwdriver'
WING_SCREWS = ('w:plane-screw-0', 'w:plane-screw-1')
GEAR_SCREWS = ('w:plane-screw-2', 'w:plane-screw-3')
SCREWS = WING_SCREWS + GEAR_SCREWS
BENCH = 'w:bench'
SPOTS = {WING: (0.42, 0.02), GEAR: (0.42, 0.30), 'w:plane-screw-0': (0.34, 0.42),
         'w:plane-screw-1': (0.38, 0.42), 'w:plane-screw-2': (0.42, 0.42),
         'w:plane-screw-3': (0.46, 0.42), DRIVER: (0.34, 0.36)}


def encode(out: Path, frames: Path, fps: int) -> None:
    """Turn the recorded frames into an MP4 (and a smaller GIF) beside the report."""
    import subprocess
    from PIL import Image

    files = sorted(frames.glob('frame-*.jpg'))
    if not files:
        return
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps),
                    '-i', str(frames / 'frame-%05d.jpg'), '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-crf', '20', str(out / 'assembly.mp4')], check=False)
    picked = files[::2]
    images = [Image.open(path).convert('RGB').resize((480, 360)) for path in picked]
    if images:
        images[0].save(out / 'assembly.gif', save_all=True, append_images=images[1:],
                       duration=int(2000 / fps), loop=0, optimize=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('var/forceharness/arm'))
    parser.add_argument('--seconds', type=float, default=3.0, help='settling window before the goal check')
    parser.add_argument('--trust', action='store_true', help='skip the gate diagnostics')
    parser.add_argument('--video', action='store_true', help='record the run to MP4 and GIF')
    parser.add_argument('--video-fps', type=int, default=12, help='playback rate of the recording')
    parser.add_argument('--frame-every', type=float, default=0.10,
                        help='simulated seconds between recorded frames')
    args = parser.parse_args(argv)

    import numpy as np
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import (airplane_fuselage, airplane_landing_gear, airplane_wing,
                                           building, dining_table, electric_screwdriver, toy_screw)
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits, clearance, perceive_sam, sensing
    from steward.ego.force.guard import Guard
    from steward.ego.force.sequence import Sequence, Step
    from steward.ego.force.arm import ArmHand
    from steward.math3d import pose_compose, pose_inverse, quat_from_matrix
    from steward.scene.fasteners import STATE_KEY, FastenConfig, driving, mating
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
        fuselage = airplane_fuselage(mass=5.0).to_dict()
        fuselage['id'] = BASE
        fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, BENCH_TOP]
        entities = [room, robot, bench, fuselage]
        for entity, factory in ((WING, airplane_wing), (GEAR, airplane_landing_gear)):
            part = factory().to_dict()
            part['id'] = entity
            part['pose']['value']['p'] = [ARM_MOUNT_X + SPOTS[entity][0], SPOTS[entity][1], BENCH_TOP]
            entities.append(part)
        for screw in SCREWS:
            body = toy_screw().to_dict()
            body['id'] = screw
            body['pose']['value']['p'] = [ARM_MOUNT_X + SPOTS[screw][0], SPOTS[screw][1], BENCH_TOP]
            entities.append(body)
        driver = electric_screwdriver().to_dict()
        driver['id'] = DRIVER
        driver['pose']['value']['p'] = [ARM_MOUNT_X + SPOTS[DRIVER][0], SPOTS[DRIVER][1], BENCH_TOP]
        entities.append(driver)
        return {'mode': 'world', 'entities': entities}

    sim = WorldSim(scene(), fasten=FastenConfig(mode='driver'), speed=math.inf, tool_contacts=True)
    frames = None
    if args.video:
        frames = args.out / 'frames'
        frames.mkdir(parents=True, exist_ok=True)
        for stale in frames.glob('frame-*.jpg'):
            stale.unlink()
        camera = {'lookat': [0.80, 0.16, 1.02], 'distance': 0.90, 'azimuth': 200, 'elevation': -28}
        every = max(1, int(round(args.frame_every / sim.timestep)))
        counter = {'steps': 0, 'frames': 0}

        def record() -> None:
            counter['steps'] += 1
            if counter['steps'] % every:
                return
            counter['frames'] += 1
            (frames / f"frame-{counter['frames']:05d}.jpg").write_bytes(
                sim.render(camera, width=800, height=600, fmt='jpeg'))

        sim.subscribe_steps(record)
    frames = None
    if args.video:
        frames = args.out / 'frames'
        frames.mkdir(parents=True, exist_ok=True)
        for stale in frames.glob('frame-*.jpg'):
            stale.unlink()
        camera = {'lookat': [0.80, 0.16, 1.02], 'distance': 0.90, 'azimuth': 200, 'elevation': -28}
        every = max(1, int(round(args.frame_every / sim.timestep)))
        counter = {'steps': 0, 'frames': 0}

        def record() -> None:
            counter['steps'] += 1
            if counter['steps'] % every:
                return
            counter['frames'] += 1
            (frames / f"frame-{counter['frames']:05d}.jpg").write_bytes(
                sim.render(camera, width=800, height=600, fmt='jpeg'))

        sim.subscribe_steps(record)
    try:
        skills = CobotSkills(command=lambda command: sim.command('w:cobot', command),
                             state=lambda: sim.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            sim.step()
        hand = ArmHand(sim, skills, arm='L', limits=Limits(max_force_n=25.0),
                       force=sensing.JointWrenchSource(sim, 'w:cobot', 'L', mode='constraint'))
        upright = sim._entity_pose(BASE)['q']
        held = {'driver': False}

        def feature(kind, entity, hole=None):
            item = next(f for f in sim._fastening.inventory[kind]
                        if f.entity == entity and (hole is None or f.spec['id'] == hole))
            return item.at(sim._fastening.pose(item))

        def hole_error(part, upper_hole, lower_hole):
            lower = feature('screw-hole', BASE, lower_hole)
            upper = feature('screw-hole', part, upper_hole)
            return (np.asarray(lower['entry']) + np.asarray(lower['axis']) * float(upper['depth'])
                    - np.asarray(upper['entry']))

        def gate(part, screw, index):
            """Why the fastener gate would or would not engage this screw, in numbers."""
            cfg = sim.fasten
            upper = feature('screw-hole', part, f'mount_{index}')
            sample = feature('screw', screw)
            driver = feature('powered-driver', DRIVER)
            best = None
            for lower_id in ('wing_0', 'wing_1', 'gear_0', 'gear_1'):
                lower = feature('screw-hole', BASE, lower_id)
                offset = np.asarray(upper['entry']) - np.asarray(lower['entry'])
                axis = np.asarray(upper['axis'])
                axial = float(offset @ axis)
                radial = float(np.linalg.norm(offset - axial * axis))
                engages = bool(mating(upper, lower, sample, cfg))
                if best is None or engages or abs(axial - float(upper['depth'])) < best['axialGap']:
                    best = {'lower': lower_id, 'engages': engages, 'axialM': round(axial, 5),
                            'axialGap': round(abs(axial - float(upper['depth'])), 5),
                            'radialM': round(radial, 5)}
            tip = np.asarray(sample['tip'])
            head = np.asarray(sample['head'])
            return {'upper': f'mount_{index}', 'upperDepth': float(upper['depth']), **best,
                    'tipToEntryMm': round(float(np.linalg.norm(tip - np.asarray(upper['entry']))) * 1000, 2),
                    'axisDot': round(float(np.asarray(sample['axis']) @ np.asarray(upper['axis'])), 4),
                    'driverTipToHeadMm': round(float(np.linalg.norm(np.asarray(driver['tip']) - head)) * 1000, 2),
                    'driverGate': bool(driving(driver, sample, cfg)),
                    'engaged': STATE_KEY in sim.template.entity(screw).state_vars}

        def along(axis) -> list[float]:
            """Quaternion that turns the screw's +z onto the hole's axis."""
            target = np.asarray(axis, float)
            target = target / float(np.linalg.norm(target))
            source = np.array([0.0, 0.0, 1.0])
            cross = np.cross(source, target)
            cosine = float(source @ target)
            if cosine < -0.999:
                return [0.0, 1.0, 0.0, 0.0]
            skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]],
                             [-cross[1], cross[0], 0]])
            return quat_from_matrix(np.eye(3) + skew + skew @ skew / (1 + cosine))

        def yaw_error(part, upper_a, upper_b, lower_a, lower_b) -> float:
            """Heading error between the part's two holes and the airframe's two holes."""
            upper = np.asarray(feature('screw-hole', part, upper_b)['entry'], float) - \
                np.asarray(feature('screw-hole', part, upper_a)['entry'], float)
            lower = np.asarray(feature('screw-hole', BASE, lower_b)['entry'], float) - \
                np.asarray(feature('screw-hole', BASE, lower_a)['entry'], float)
            cross = upper[0] * lower[1] - upper[1] * lower[0]
            return math.atan2(float(cross), float(upper[:2] @ lower[:2]))

        PROMPTS = {BASE: 'yellow object', WING: 'red object', GEAR: 'metal object'}
        def sight(part: str):
            """Segment the part in a fresh camera frame; None when SAM finds nothing."""
            return perceive_sam.sight(sim, 'w:cobot', PROMPTS[part])

        def carry_to(part, upper_hole, lower_hole, *, hover=0.004, pair=None):
            seen = sight(part)
            where = seen.world['p'] if seen is not None else sim._entity_pose(part)['p']
            picked = hand.pick_entity(part, where=where)
            for _ in range(2):
                if picked['holding']:
                    break
                spot = sim._entity_pose(part)['p']
                hand.go_direct([spot[0], spot[1], spot[2] + 0.18])
                picked = hand.pick_entity(part)
            if not picked['holding']:
                raise RuntimeError(f'could not grasp {part}: {picked}')
            errors = []
            for _ in range(3):
                error = hole_error(part, upper_hole, lower_hole)
                errors.append([round(float(value) * 1000, 2) for value in error])
                if float(np.linalg.norm(error[:2])) < 0.002:
                    break
                tcp = np.asarray(hand.tcp(), float)
                hand.move([tcp[0] + error[0], tcp[1] + error[1], tcp[2]], step=0.005)
            turns = []
            if pair is not None:
                for _ in range(2):
                    error = yaw_error(part, 'mount_0', 'mount_1', pair[0], pair[1])
                    turns.append(round(math.degrees(error), 2))
                    if abs(error) < math.radians(2.0):
                        break
                    hand.turn_in_hand(part, error)
            seat = (np.asarray(sim._entity_pose(part)['p'], float)
                    + hole_error(part, upper_hole, lower_hole)).tolist()
            placed = hand.place_entity(part, seat, hover=hover)
            check = sight(part)
            if check is not None:
                error = float(np.linalg.norm(np.asarray(check.world['p'], float)
                                             - np.asarray(seat, float)))
                placed['verify'] = {'errorMm': round(error * 1000, 1),
                                    'sigmaMm': round(check.sigma_m * 1000, 1),
                                    'within2Sigma': bool(error <= 2 * check.sigma_m),
                                    'pixels': check.pixels, 'score': round(check.score, 3)}
            return {'picked': picked, 'sightedAt': None if seen is None else seen.to_dict(),
                    'placed': placed, 'aligned': errors, 'turnsDeg': turns,
                    'registrationMm': [round(float(value) * 1000, 2)
                                       for value in hole_error(part, upper_hole, lower_hole)]}

        def park_driver() -> None:
            hand.grip(False)
            sim._set_root_pose(sim.template.entity(DRIVER),
                               pose([0.30 + ARM_MOUNT_X, 0.36, BENCH_TOP]))
            for _ in range(20):
                sim.step()
            held['driver'] = False

        def stand_at(point, *, reach: float = 0.42, reset: bool = False) -> None:
            hand.base_to(float(point[0]) - reach, float(point[1]))
            if reset:
                hand.home()

        def carry_high() -> None:
            """Lift the held tool as high as the arm can actually solve here."""
            tcp = np.asarray(hand.tcp(), float)
            for z in (1.24, 1.20, 1.16, 1.12, 1.08):
                try:
                    hand.go_direct([float(tcp[0]), float(tcp[1]), z])
                    return
                except Exception:
                    continue
            hand.go_direct([float(tcp[0]), float(tcp[1]), 1.04])

        def hand_attached():
            return sim.robots['w:cobot'].grippers['L_link6'].attached

        def take_driver(head) -> dict:
            """Pick the driver, turn it bit-down, re-grip it nearer its bit and drive to the work."""
            stand_at(sim._entity_pose(DRIVER)['p'], reset=True)
            picked = hand.pick_entity(DRIVER, lift=0.10)
            if not picked['holding']:
                return {'driver': False}
            hand.align_axis(DRIVER, feature('powered-driver', DRIVER)['axis'], [0.0, 0.0, -1.0])
            hand.slide_in_hand(DRIVER, [0.0, 0.0, 0.12])
            # Picking happens at the driver's own spot; the drive step needs the work area under
            # the arm, so the chassis moves there while the bit is still clear.
            stand_at(head)
            held['driver'] = hand_attached() == DRIVER
            return {'driver': held['driver']}

        def insert_screw(screw, hole) -> dict:
            """Pick a screw, stand it along the hole's axis, carry it over the hole and drop it in."""
            stand_at(sim._entity_pose(screw)['p'], reset=True)
            picked = hand.pick_entity(screw, lift=0.08, height=0.02)
            if not picked['holding']:
                return {'seated': False}
            entry = np.asarray(hole['entry'], float)
            axis = np.asarray(hole['axis'], float)
            hand.align_axis(screw, feature('screw', screw)['axis'], axis.tolist())
            carry_high()
            stand_at(entry)
            hand.go_direct([float(entry[0]), float(entry[1]), float(entry[2]) + 0.10])
            tip = np.asarray(feature('screw', screw)['tip'], float)
            above = entry + np.array([0.0, 0.0, 0.05])
            hand.move((np.asarray(hand.tcp(), float) + (above - tip)).tolist(), step=0.01)
            target = entry - axis * 0.002
            for _ in range(20):
                tip = np.asarray(feature('screw', screw)['tip'], float)
                remaining = target - tip
                if float(np.linalg.norm(remaining)) < 0.001:
                    break
                hand.move((np.asarray(hand.tcp(), float) + np.clip(remaining, -0.004, 0.004)).tolist(),
                          step=0.004)
            hand.grip(False)
            for _ in range(60):
                sim.step()
            settled = np.asarray(feature('screw', screw)['tip'], float)
            return {'seated': float(np.linalg.norm(settled - entry)) < 0.004}

        def fasten(part, screws):
            steps = []
            for index, screw in enumerate(screws):
                hole = feature('screw-hole', part, f'mount_{index}')
                steps.append(Step(name=f'insert {screw}',
                                  run=lambda s=screw, h=hole: insert_screw(s, h),
                                  ready=lambda: hand_attached() is None,
                                  done=lambda facts: bool(facts.get('seated'))))
            first_index = 0
            first_hole = feature('screw-hole', part, f'mount_{first_index}')
            first_head = (np.asarray(first_hole['entry'], float)
                          + np.asarray(first_hole['axis'], float) * 0.022).tolist()
            steps.append(Step(name='take driver', run=lambda: take_driver(first_head),
                              ready=lambda: hand_attached() is None,
                              done=lambda facts: bool(facts.get('driver'))))
            for index, screw in enumerate(screws):
                hole = feature('screw-hole', part, f'mount_{index}')
                axis = np.asarray(hole['axis'], float)
                head = np.asarray(hole['entry'], float) + axis * 0.022

                def drive(s=screw, h=head):
                    """Place the bit over the head, search for it if the place missed, then press and hold."""
                    placed = hand.put_bit_on(
                        lambda: feature('powered-driver', DRIVER)['tip'], h,
                        clear=(clearance.hand_geoms(sim, hand._robot, 'L', tool=DRIVER),
                               clearance.part_geoms(sim, [BASE, WING, GEAR, s])))
                    guard = Guard(hand=hand, f_contact=0.30, f_cap=45.0, speed_near=0.015)
                    # Find the surface once, then spiral *on* it: a search is judged against the
                    # surface it has already touched, so it must not start in the air.
                    approach = guard.move_until_contact([0.0, 0.0, -1.0], max_distance=0.06,
                                                        f_threshold=0.30)
                    searched = guard.search([0.0, 0.0, -1.0], radius_max=0.05, pitch=0.006,
                                            drop=0.008, hop=0.010).to_dict()
                    dwell = guard.hold(1.0)
                    return {'placed': placed, 'searched': searched,
                            'approach': approach.to_dict(), 'dwell': dwell.to_dict(),
                            'attachedAfter': hand_attached(),
                            'gate': None if args.trust else gate(part, s, index),
                            'engaged': STATE_KEY in sim.template.entity(s).state_vars}

                steps.append(Step(name=f'drive {screw}', run=drive,
                                  ready=lambda: hand_attached() == DRIVER,
                                  done=lambda facts: bool(facts.get('engaged'))))
            outcome = Sequence(name=f'fasten {part}', steps=steps).run()
            out = {screw: {'engaged': STATE_KEY in sim.template.entity(screw).state_vars}
                   for screw in screws}
            out['sequence'] = outcome
            for entry in outcome['record']:
                print('STEP', entry['step'], 'ok' if entry['ok'] else f"stopped {entry.get('stopped')}",
                      flush=True)
            return out

        def bounds(entity: str) -> tuple[float, float]:
            low, high = [], []
            for gid in range(sim.model.ngeom):
                if sim._body_entity.get(int(sim.model.geom_bodyid[gid])) != entity:
                    continue
                size, kind = sim.model.geom_size[gid], sim.model.geom_type[gid]
                z = sim.data.geom_xmat[gid].reshape(3, 3)[2]
                if kind == 1:
                    half = float(size[0])
                elif kind in (3, 5):
                    half = float(size[0] * np.linalg.norm(z[:2]) + size[1] * abs(z[2]))
                else:
                    half = float(np.abs(z) @ size)
                centre = float(sim.data.geom_xpos[gid, 2])
                low.append(centre - half)
                high.append(centre + half)
            return min(low), max(high)

        def flip() -> dict:
            base = sim._entity_pose(BASE)
            lifted = {'p': [base['p'][0], base['p'][1], base['p'][2] + 0.20], 'q': upright}
            for eid, at in sim._fastening.targets(BASE, lifted).items():
                sim._set_root_pose(sim.template.entity(eid), at)
            for _ in range(30):
                sim.step()
            rolled = {'p': lifted['p'], 'q': pose_compose(pose(q=upright), pose(q=[0, 1, 0, 0]))['q']}
            for eid, at in sim._fastening.targets(BASE, rolled).items():
                sim._set_root_pose(sim.template.entity(eid), at)
            members = sim._fastening.component(BASE)
            for _ in range(30):
                sim.step()
            bottom = min(bounds(eid)[0] for eid in members)
            grounded = dict(rolled, p=[rolled['p'][0], rolled['p'][1],
                                       rolled['p'][2] + BENCH_TOP + 0.001 - bottom])
            for eid, at in sim._fastening.targets(BASE, grounded).items():
                sim._set_root_pose(sim.template.entity(eid), at)
            for _ in range(60):
                sim.step()
            return {'base': [round(float(v), 4) for v in sim._entity_pose(BASE)['p']]}

        facts = {'wing': carry_to(WING, 'mount_0', 'wing_0', pair=('wing_0', 'wing_1'))}
        facts['wingFasten'] = fasten(WING, WING_SCREWS)
        park_driver()
        facts['flipBellyUp'] = flip()
        facts['gear'] = carry_to(GEAR, 'mount_0', 'gear_1', pair=('gear_1', 'gear_0'))
        facts['gearFasten'] = fasten(GEAR, GEAR_SCREWS)
        park_driver()
        facts['upright'] = flip()

        for _ in range(math.ceil(args.seconds / sim.timestep)):
            sim.step()
        goal = evaluate({'kind': 'relative-poses', 'upright': False,
                         'tolerance': {'positionM': 0.04, 'yawDeg': 20.0},
                         'entities': [BASE, WING, GEAR],
                         'constraints': [{'a': BASE, 'b': WING, 'offset': [0.02, 0.0]},
                                         {'a': BASE, 'b': GEAR, 'offset': [0.0, 0.0]}]},
                        sim._entity_pose)
        engaged = {screw: STATE_KEY in sim.template.entity(screw).state_vars for screw in SCREWS}
        facts['screws'] = engaged
        facts['goal'] = {'satisfied': goal['satisfied'], 'total': goal['total'],
                         'errors': goal['errors']}
        facts['offsets'] = {eid: [round(float(value), 4) for value in
                                  pose_compose(pose_inverse(sim._entity_pose(BASE)),
                                               sim._entity_pose(eid))['p']]
                            for eid in (WING, GEAR)}
        args.out.mkdir(parents=True, exist_ok=True)
        if frames is not None:
            encode(args.out, frames, args.video_fps)
        (args.out / 'arm-assembly.json').write_text(json.dumps(facts, ensure_ascii=False, indent=1) + '\n')
        if frames is not None:
            encode(args.out, frames, args.video_fps)
        print(json.dumps({key: facts[key] for key in ('screws', 'goal', 'offsets')},
                         ensure_ascii=False, indent=1))
        return 0 if all(engaged.values()) and facts['goal']['satisfied'] else 1
    finally:
        sim.stop()


if __name__ == '__main__':
    raise SystemExit(main())
