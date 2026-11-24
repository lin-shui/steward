"""Force primitives: contact sensing, translation, guards and the airplane assembly episode."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from steward.ego.force import GuardTrip, Harness, Limits, contact_wrench, steady, summarize
from steward.ego.force.workshop import BASE, GEAR, WING
from steward.net import HttpError, call
from steward.scene.fasteners import FastenConfig
from steward.scene.schema import pose
from steward.world.sim import WorldSim

SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCREW = 'w:plane-screw-2'
TABLE = 'w:table-plane'


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


demo = _load('fasten_demo')
episode = _load('fasten_forceharness')


@pytest.fixture()
def sim():
    world = WorldSim(demo.toy_scene(), fasten=FastenConfig(mode='driver'), appearance='textured',
                     speed=math.inf)
    try:
        for _ in range(200):
            world.step()
        yield world
    finally:
        world.stop()


def _freestanding(world, entity, at, steps=60):
    world._set_root_pose(world.template.entity(entity), pose(at))
    for _ in range(steps):
        world.step()


def test_a_part_at_rest_reports_the_weight_the_surface_carries(sim):
    sample = contact_wrench(sim, SCREW)
    assert sample.contacts >= 1
    assert sample.magnitude == pytest.approx(0.008 * 9.81, rel=0.25)
    assert sample.force[2] > 0.0, 'the table pushes the screw up'


def test_press_stops_on_contact_and_reports_what_it_commanded(sim):
    _freestanding(sim, SCREW, [-1.6, -0.7, 0.7505])
    harness = Harness(sim, Limits(max_force_n=10.0))
    result = harness.press(SCREW, [0, 0, -1], 0.4, seconds=3.0, hold_s=0.25)
    assert 'contact' in result.events
    assert abs(result.quantity('travel').mean) < 0.02
    assert result.quantity('commanded_force').mean == pytest.approx(0.4, abs=0.2)
    assert result.quantity('contact_force').mean > 0.3
    assert harness.calls and harness.calls[0]['return']['primitive'] == 'press'


def test_a_guard_stops_a_press_that_would_exceed_the_limit(sim):
    _freestanding(sim, SCREW, [-1.6, -0.7, 0.7505])
    harness = Harness(sim, Limits(max_force_n=0.05))
    with pytest.raises(GuardTrip):
        harness.press(SCREW, [0, 0, -1], 3.0, seconds=3.0, hold_s=0.25)


def test_translation_reports_mean_spread_and_the_steady_tail():
    quantity = summarize([1.0, 2.0, 3.0], 'N')
    assert (quantity.mean, quantity.samples, quantity.unit) == (2.0, 3, 'N')
    assert quantity.sigma == pytest.approx(1.0)
    samples = [5.0, 4.0] + [1.0] * 10
    assert steady(samples, 0.1) == [1.0] * 10
    assert steady([0.0, 5.0] * 6, 0.1) == []


def test_the_workshop_assembles_and_the_force_pass_reports_what_it_measured(tmp_path):
    code = episode.main(['--no-render', '--out', str(tmp_path)])
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert code == 0
    for case in ('force', 'open-loop'):
        assert summary[case]['screwsEngaged'] == 4
        assert summary[case]['goalSatisfied'] == summary[case]['goalTotal'] == 2
    assert summary['force']['masses']['mass_after_wing'] == pytest.approx(0.136, abs=0.003)
    assert summary['force']['masses']['mass_after_gear'] == pytest.approx(0.182, abs=0.003)
    entries = [json.loads(line) for line in (tmp_path / 'transcript-force.jsonl').read_text().splitlines()]
    primitives = [entry['return']['primitive'] for entry in entries]
    assert primitives == ['press', 'drive', 'drive', 'weigh', 'press', 'drive', 'drive', 'weigh']
    presses = [entry['return'] for entry in entries if entry['return']['primitive'] == 'press']
    assert all('contact' in press['events'] for press in presses)
    assert all(press['quantities']['contact_force']['mean'] > 0.3 for press in presses)
    drives = [entry['return'] for entry in entries if entry['return']['primitive'] == 'drive']
    assert all('engaged' in drive['events'] for drive in drives)
    assert all(drive['quantities']['insertion']['mean'] > 0.01 for drive in drives)
    assert sorted(path.name for path in tmp_path.glob('transcript-*.jsonl')) == [
        'transcript-force.jsonl', 'transcript-open-loop.jsonl']
    assert (tmp_path / 'traces-force.json').stat().st_size > 0


def test_the_workshop_service_serves_the_force_routes():
    from steward.ego.force.workshop import ForceWorkshop, serve

    workshop = ForceWorkshop(demo.toy_scene())
    server = serve(workshop).start()
    try:
        state = call('GET', f'{server.url}/ego/state')
        assert state['parts'][BASE]['position'][2] > 0.7
        with pytest.raises(HttpError):
            call('POST', f'{server.url}/ego/force', {'action': 'press', 'entity': WING})
        seated = call('POST', f'{server.url}/ego/workshop', {'action': 'seat', 'part': WING})
        assert seated['action'] == 'seat' and seated['above'][2] > state['parts'][WING]['position'][2]
        pressed = call('POST', f'{server.url}/ego/force',
                       {'action': 'press', 'entity': WING, 'forceN': 0.8})
        assert 'contact' in pressed['events']
        weighed = call('POST', f'{server.url}/ego/force', {'action': 'weigh', 'entities': [BASE, WING]})
        assert weighed['quantities']['supported_mass']['mean'] == pytest.approx(0.12, abs=0.01)
        with pytest.raises(HttpError):
            call('POST', f'{server.url}/ego/workshop', {'action': 'flip'})
        with pytest.raises(HttpError):
            call('POST', f'{server.url}/ego/force', {'action': 'press', 'entity': GEAR})
    finally:
        server.stop()
        workshop.close()


def test_a_held_tool_keeps_its_contacts_only_when_the_world_allows_it():
    """A tool that cannot touch a fastener cannot press it, so the flag has to be explicit."""
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    for flag, colliding in ((False, False), (True, True)):
        world = WorldSim(demo.toy_scene(), fasten=FastenConfig(mode='driver'), speed=math.inf,
                         tool_contacts=flag)
        try:
            demo.hold(world, demo.TOOL, world._entity_pose(demo.TOOL))
            geoms = [gid for gid in range(world.model.ngeom)
                     if world._body_entity.get(int(world.model.geom_bodyid[gid])) == demo.TOOL]
            assert geoms
            assert all(world.model.geom_contype[gid] != 0 for gid in geoms) is colliding
        finally:
            world.stop()


def test_the_arm_holds_a_requested_force_on_a_bench():
    """The real arm closes the force loop only because the gripper now has collision geometry."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(300):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        hand.approach([0.42 + ARM_MOUNT_X, 0.18, bench_top + 0.02], height=0.10)
        result = hand.press(1.5, seconds=14.0, travel_m=0.20, hold_s=0.8)
        assert 'contact' in result['events'], result['events']
        force = result['quantities']['contact_force']['mean']
        assert 0.8 < force < 2.6, f'held {force:.2f} N for a 1.5 N request'
        assert result['quantities']['travel']['mean'] > 0.02
        assert hand.last['trace']['load']
    finally:
        world.stop()


def test_the_arm_carries_a_part_and_puts_it_where_it_was_asked():
    """A kinematic grasp means the carry is positional: the *part* is placed, not the hand."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_wing, building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    wing = airplane_wing().to_dict()
    wing['id'] = 'w:plane-wing'
    wing['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, wing]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        picked = hand.pick([0.42 + ARM_MOUNT_X, 0.18, bench_top + 0.005])
        assert picked['holding'], picked['events']
        target = [0.42 + ARM_MOUNT_X, 0.02, bench_top + 0.005]
        placed = hand.place_entity('w:plane-wing', target)
        root = placed['roots']
        assert abs(root[0] - target[0]) < 0.02 and abs(root[1] - target[1]) < 0.02, placed
        assert abs(root[2] - target[2]) < 0.02, placed
    finally:
        world.stop()


def test_the_arm_puts_a_held_tool_on_a_screw_head():
    """Option without torque sensing: driving is alignment, and the gate is what engages."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import (building, dining_table, electric_screwdriver,
                                           airplane_fuselage, airplane_wing, toy_screw)
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.math3d import pose_compose, quat_from_matrix
    from steward.scene.fasteners import FastenConfig
    from steward.scene.schema import pose
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    fuselage = airplane_fuselage().to_dict()
    fuselage['id'] = 'w:plane-fuselage'
    fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    wing = airplane_wing().to_dict()
    wing['id'] = 'w:plane-wing'
    wing['pose']['value'] = pose_compose({'p': [0.42 + ARM_MOUNT_X, 0.18, bench_top], 'q': [1, 0, 0, 0]},
                                         pose([0.02, 0.0, 0.041]))
    screw = toy_screw().to_dict()
    screw['id'] = 'w:plane-screw-0'
    screw['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top + 0.2]
    driver = electric_screwdriver().to_dict()
    driver['id'] = 'w:screwdriver'
    driver['pose']['value']['p'] = [0.30 + ARM_MOUNT_X, -0.20, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, fuselage, wing, screw, driver]},
                     fasten=FastenConfig(mode='driver'), speed=math.inf, tool_contacts=True)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            world.step()

        def feature(kind, entity, hole=None):
            item = next(f for f in world._fastening.inventory[kind]
                        if f.entity == entity and (hole is None or f.spec['id'] == hole))
            return item.at(world._fastening.pose(item))

        hole = feature('screw-hole', 'w:plane-wing', 'mount_0')
        world._set_root_pose(world.template.entity('w:plane-screw-0'),
                             pose(hole['entry'], [1.0, 0.0, 0.0, 0.0]))
        for _ in range(30):
            world.step()
        spec = next(f for f in world._fastening.inventory['powered-driver']
                    if f.entity == 'w:screwdriver')
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        axis = np.asarray(spec.spec['axis'], float)
        cross = np.cross(axis, [0.0, 0.0, -1.0])
        skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]], [-cross[1], cross[0], 0]])
        rotation = np.eye(3) + skew + skew @ skew / (1 + float(axis @ np.array([0.0, 0.0, -1.0])))
        hand.move([0.42 + ARM_MOUNT_X, 0.10, bench_top + 0.18], step=0.03)
        grip = np.asarray(hand.tcp(), float) - np.array([0.0, 0.0, 0.10])
        world._set_root_pose(world.template.entity('w:screwdriver'),
                             pose((grip - rotation @ np.asarray(spec.spec['tip'], float)).tolist(),
                                  quat_from_matrix(rotation)))
        for _ in range(20):
            world.step()
        hand.grip(True)
        assert world.sensors('w:cobot')['grippers']['L_link6']['holding']
        head = feature('screw', 'w:plane-screw-0')['head']
        result = hand.put_tool_on(lambda: feature('powered-driver', 'w:screwdriver')['tip'], head)
        assert result['events'] == ['aligned'], result
        assert result['tip_error_mm'] < 10.0, result
        from steward.scene.fasteners import STATE_KEY
        assert STATE_KEY in world.template.entity('w:plane-screw-0').state_vars, 'the gate engages'
    finally:
        world.stop()


def test_the_hand_releases_a_part_without_dragging_it_sideways():
    """Opening the pads is clean on an open bench, so a sideways miss comes from what it lands on."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_wing, building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    wing = airplane_wing().to_dict()
    wing['id'] = 'w:plane-wing'
    wing['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, wing]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        picked = hand.pick([0.42 + ARM_MOUNT_X, 0.18, bench_top + 0.005])
        assert picked['holding']
        hand.move([0.42 + ARM_MOUNT_X, 0.02, bench_top + 0.06], step=0.02)
        before = np.asarray(world._entity_pose('w:plane-wing')['p'], float)
        hand.grip(False)
        for _ in range(60):
            world.step()
        after = np.asarray(world._entity_pose('w:plane-wing')['p'], float)
        sideways = float(np.linalg.norm((after - before)[:2]))
        assert sideways < 0.005, f'release dragged the part {sideways * 1000:.1f} mm sideways'
        assert abs(float(after[2]) - bench_top) < 0.003
    finally:
        world.stop()


def test_the_hand_grasps_the_named_part_and_says_what_it_took():
    """A closing gripper takes the nearest object; the verified pick refuses the wrong one."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_wing, building, dining_table, toy_screw
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    wing = airplane_wing().to_dict()
    wing['id'] = 'w:plane-wing'
    wing['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    screw = toy_screw().to_dict()
    screw['id'] = 'w:plane-screw-0'
    screw['pose']['value']['p'] = [0.28 + ARM_MOUNT_X, 0.10, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, wing, screw]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        result = hand.pick_entity('w:plane-wing')
        assert result['holding'] and result['attached'] == 'w:plane-wing', result
        assert world._entity_pose('w:plane-wing')['p'][2] > bench_top + 0.05
    finally:
        world.stop()


def test_the_base_drives_so_the_arm_works_ahead_of_the_torso():
    """Navigation is the cheap fix for reach: move the base, not the arm's posture."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=0.92).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(100):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        before = np.asarray(hand.tcp(), float)
        from steward.assets.cobot import HOME
        hand.home()
        joints = world.sensors('w:cobot')['joints']
        assert max(abs(joints[name] - home) for name, home in
                   zip(skills.ik.joint_names('L'), HOME, strict=True)) < 0.12
        odometry = hand.base_to(0.20, 0.25)
        assert abs(odometry['x'] - 0.20) < 0.02 and abs(odometry['y'] - 0.25) < 0.02, odometry
        after = np.asarray(hand.tcp(), float)
        assert float(np.linalg.norm(after[:2] - before[:2])) > 0.15, 'the arm moved with the base'
    finally:
        world.stop()


def test_the_robot_locates_a_part_from_its_cameras_not_world_state():
    """The perception channel: a noisy camera reading with a spread, never the true pose."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_wing, building, dining_table
    from steward.ego.force.perceive import holes_world as perceive_holes
    from steward.ego.force.perceive import locate
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    wing = airplane_wing().to_dict()
    wing['id'] = 'w:plane-wing'
    wing['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, wing]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        for _ in range(200):
            world.step()
        sighting = locate(world, 'w:cobot', 'airplane_wing')
        assert sighting is not None, 'the head camera sees the wing'
        assert sighting.holes and sighting.holes[0]['id'] == 'mount_0'
        assert 0.005 < sighting.sigma_m < 0.05, sighting.sigma_m
        truth = np.asarray(world._entity_pose('w:plane-wing')['p'], float)
        error = float(np.linalg.norm(np.asarray(sighting.world['p'], float) - truth))
        assert error < 0.04, f'perceived the wing {error * 1000:.1f} mm from its true pose'
        holes = {hole['id']: hole for hole in perceive_holes(sighting, depth=0.0105)}
        assert set(holes) == {'mount_0', 'mount_1'}
        truth_hole = np.asarray(world._entity_pose('w:plane-wing')['p'], float)
        assert abs(holes['mount_0']['entry'][2] - truth_hole[2]) < 0.05
    finally:
        world.stop()


def _sam_ready() -> bool:
    """Whether the configured SAM 3.1 service answers; the test self-skips when it does not."""
    import urllib.error
    import urllib.request

    from steward.perception_services import load
    try:
        service = load()['sam3']
    except Exception:  # noqa: BLE001 - a missing catalogue is a skip, not a failure
        return False
    for base in service.urls:
        try:
            with urllib.request.urlopen(base.rstrip('/') + service.health, timeout=6) as reply:
                return b'"ready"' in reply.read()
        except (urllib.error.URLError, OSError):
            continue
    return False


@pytest.mark.skipif(not _sam_ready(), reason='SAM 3.1 service is not reachable')
def test_sam_locates_the_wing_from_one_rgbd_frame():
    """Real perception: the mask comes from SAM over the network, the position from masked depth."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_wing, building, dining_table
    from steward.ego.force.perceive_sam import sight
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    wing = airplane_wing().to_dict()
    wing['id'] = 'w:plane-wing'
    wing['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, wing]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        for _ in range(100):
            world.step()
        sighting = sight(world, 'w:cobot', 'red object')
        assert sighting is not None, 'SAM found nothing for the wing'
        assert sighting.pixels > 500 and sighting.score > 0.3, sighting.to_dict()
        assert sighting.sigma_m >= 0.01
        truth = np.asarray(world._entity_pose('w:plane-wing')['p'], float)
        error = float(np.linalg.norm(np.asarray(sighting.world['p'], float) - truth))
        assert error < 0.04, f'SAM placed the wing {error * 1000:.1f} mm from its true pose'
    finally:
        world.stop()


def test_the_planner_finds_a_posture_that_lands_near_the_target():
    """One solve leaves the hand 6 cm off a part; searching seeds and offsets does not."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=0.92).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        for _ in range(100):
            world.step()
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        hand = ArmHand(world, skills, arm='R', limits=Limits(max_force_n=25.0))
        hand.base_to(0.42, 0.46)
        plan = hand.plan_tool([0.79, 0.30, 1.01], tolerance=0.01)
        assert plan['joints'] is not None, 'no posture was found'
        assert plan['errorM'] < 0.02, f'planned pinch lands {plan["errorM"] * 1000:.0f} mm off'
    finally:
        world.stop()


def test_a_searching_press_finds_contact_it_was_not_aimed_at():
    """Force sensing replaces pinpoint alignment: sweep a ring, stop where the fingers feel it."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_fuselage, building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    fuselage = airplane_fuselage(mass=5.0).to_dict()
    fuselage['id'] = 'w:plane-fuselage'
    fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, fuselage]},
                     fasten=FastenConfig(mode='off'), speed=math.inf, tool_contacts=True)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        hand.grip(True)
        # aim beside the fuselage's top: the ring around it has to find the part
        result = hand.press_search([0.42 + ARM_MOUNT_X + 0.02, 0.18 + 0.03, bench_top + 0.04],
                                   force_n=0.8, radius=0.03, levels=8, step_m=0.012)
        assert result['contact'], result
        assert result['heldN'] > 0.0
    finally:
        world.stop()


def test_a_press_without_force_sensing_stops_on_a_positional_stall():
    """The Piper has no torque sensing: a descent that stops following its command is the contact."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_fuselage, building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits, sensing
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    fuselage = airplane_fuselage(mass=5.0).to_dict()
    fuselage['id'] = 'w:plane-fuselage'
    fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, fuselage]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(300):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0),
                       force=sensing.StallSource(window_s=0.3))
        hand.approach([0.42 + ARM_MOUNT_X, 0.18, bench_top + 0.02], height=0.10)
        result = hand.press(1.5, seconds=20.0, travel_m=0.25, hold_s=0.2)
        assert result['force_source'] == 'stall'
        assert 'contact_stall' in result['events'], result['events']
        assert 'no force available' in result['notes'][0]
    finally:
        world.stop()


def test_a_guided_screw_insertion_does_not_push_a_free_part():
    """Lowering the tip into the bore seats a screw in a free part; dropping it from above shoves it."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import (airplane_fuselage, airplane_landing_gear, building,
                                           dining_table, toy_screw)
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    fuselage = airplane_fuselage(mass=5.0).to_dict()
    fuselage['id'] = 'w:plane-fuselage'
    fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    gear = airplane_landing_gear().to_dict()
    gear['id'] = 'w:plane-gear'
    gear['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.30, bench_top]
    screw = toy_screw().to_dict()
    screw['id'] = 'w:plane-screw-2'
    screw['pose']['value']['p'] = [0.34 + ARM_MOUNT_X, 0.42, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, fuselage, gear, screw]},
                     fasten=FastenConfig(mode='driver'), speed=math.inf, tool_contacts=True)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        hole = next(item for item in world._fastening.inventory['screw-hole']
                    if item.entity == 'w:plane-gear' and item.spec['id'] == 'mount_0')
        hole = hole.at(world._fastening.pose(hole))
        entry = np.asarray(hole['entry'], float)
        axis = np.asarray(hole['axis'], float)
        before = np.asarray(world._entity_pose('w:plane-gear')['p'], float)
        hand.base_to(0.34 + ARM_MOUNT_X - 0.42, 0.42)
        hand.pick_entity('w:plane-screw-2', lift=0.08, height=0.02)
        probe = next(item for item in world._fastening.inventory['screw']
                     if item.entity == 'w:plane-screw-2')
        hand.align_axis('w:plane-screw-2', probe.at(world._fastening.pose(probe))['axis'], axis.tolist())
        hand.base_to(float(entry[0]) - 0.42, float(entry[1]))
        tip = np.asarray(probe.at(world._fastening.pose(probe))['tip'], float)
        hand.move((np.asarray(hand.tcp(), float) + (entry + np.array([0.0, 0.0, 0.03]) - tip)).tolist(),
                  step=0.01)
        for _ in range(15):
            tip = np.asarray(probe.at(world._fastening.pose(probe))['tip'], float)
            remaining = (entry - axis * 0.002) - tip
            if float(np.linalg.norm(remaining)) < 0.001:
                break
            hand.move((np.asarray(hand.tcp(), float) + np.clip(remaining, -0.004, 0.004)).tolist(),
                      step=0.004)
        hand.grip(False)
        for _ in range(60):
            world.step()
        after = np.asarray(world._entity_pose('w:plane-gear')['p'], float)
        assert float(np.linalg.norm(after - before)) < 0.003, 'the free gear was pushed by the screw'
        tip = np.asarray(probe.at(world._fastening.pose(probe))['tip'], float)
        assert float(np.linalg.norm(tip - entry)) < 0.004
    finally:
        world.stop()


def test_one_base_pose_serves_both_arms_at_their_own_work_points():
    """Two hands share a chassis: the base has to keep both work points inside their arm's band."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_fuselage, airplane_landing_gear, building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force.dual import Task, plan_dual
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    fuselage = airplane_fuselage(mass=5.0).to_dict()
    fuselage['id'] = 'w:plane-fuselage'
    fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    gear = airplane_landing_gear().to_dict()
    gear['id'] = 'w:plane-gear'
    gear['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.30, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, fuselage, gear]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(100):
            world.step()
        plan = plan_dual(skills, [Task('R', [0.79, 0.30, 0.99], 'hold the gear'),
                                  Task('L', [0.80, 0.302, 1.02], 'the screw head')],
                         tolerance=0.03, xs=(-0.50, -0.45, -0.40, -0.35),
                         ys=(0.0, 0.06, 0.12, 0.18, 0.24))
        assert plan is not None and plan.feasible, None if plan is None else plan.to_dict()
        assert plan.worst_m < 0.02, f'worst arm plans {plan.worst_m * 1000:.0f} mm off'
        assert {entry['arm'] for entry in plan.postures} == {'L', 'R'}
    finally:
        world.stop()


def test_a_dual_plan_is_verified_by_holding_it_not_by_its_ik():
    """The cheap sweep ranks base poses; only driving each one says whether both hands can hold."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_fuselage, airplane_landing_gear, building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.ego.force.dual import Task, candidates, verify_dual
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    fuselage = airplane_fuselage(mass=5.0).to_dict()
    fuselage['id'] = 'w:plane-fuselage'
    fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    gear = airplane_landing_gear().to_dict()
    gear['id'] = 'w:plane-gear'
    gear['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.30, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, fuselage, gear]},
                     fasten=FastenConfig(mode='off'), speed=math.inf, tool_contacts=True)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            world.step()
        hand_l = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        hand_r = ArmHand(world, skills, arm='R', limits=Limits(max_force_n=25.0))
        tasks = [Task('R', [0.79, 0.30, 0.99], 'hold the gear'),
                 Task('L', [0.80, 0.302, 1.02], 'the screw head')]
        ranked = candidates(skills, tasks, keep=3, xs=(-0.50, -0.40), ys=(0.06, 0.18))
        assert len(ranked) == 3 and ranked[0].worst_m <= ranked[-1].worst_m
        result = verify_dual(skills, {'L': hand_l, 'R': hand_r}, tasks, keep=1, settle_s=1.5,
                             xs=(-0.50,), ys=(0.06,))
        assert result['tried'] and 'R' in result['tried'][0]['landingM']
        # On this robot every tested pose leaves a hand unable to hold its command; the verdict
        # has to say so rather than report the IK's optimistic millimetres.
        assert result['ok'] is False
        assert result['tried'][0]['holding'] is False
    finally:
        world.stop()


def test_a_sequence_stops_at_the_first_step_whose_condition_fails():
    """Steps name what they need and what they promise, so a run stops where it went wrong."""
    from steward.ego.force.sequence import Sequence, Step

    ran = []

    def make(name, ready=True, done=True):
        def run():
            ran.append(name)
            return {'name': name}
        return Step(name=name, run=run, ready=lambda: ready, done=lambda facts: done)

    def blows_up():
        raise RuntimeError('the arm cannot reach that pose')

    out = Sequence(name='fasten', steps=[Step(name='lift', run=blows_up)]).run()
    assert out['ok'] is False and out['stopped_at']['stopped'] == 'error'
    assert 'cannot reach' in out['stopped_at']['error']

    out = Sequence(name='fasten', steps=[make('insert'), make('drive', done=False),
                                         make('second')]).run()
    assert out['ok'] is False and out['stopped_at']['step'] == 'drive'
    assert ran == ['insert', 'drive'], ran

    out = Sequence(name='fasten', steps=[make('insert'), make('drive')]).run()
    assert out['ok'] is True and len(out['record']) == 2
    assert all(entry['ok'] for entry in out['record'])


def test_a_low_path_passes_closer_to_the_parts_than_a_high_one():
    """Clearance is measurable before the move: the hand's height decides how close it sweeps."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_wing, building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import clearance
    from steward.ego.force import Limits
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    wing = airplane_wing().to_dict()
    wing['id'] = 'w:plane-wing'
    wing['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, wing]},
                     fasten=FastenConfig(mode='off'), speed=math.inf)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(100):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        robot_id = hand._robot
        names = hand._joints
        fingers = clearance.hand_geoms(world, robot_id, 'L')
        parts = clearance.part_geoms(world, ['w:plane-wing'])
        assert fingers and parts

        def joints_for(height):
            planned = hand.plan_tool([0.79, 0.19, height], tolerance=0.02)
            assert planned['joints'] is not None, height
            return planned['joints']

        low = joints_for(1.06)
        high = joints_for(1.20)
        low_gap = clearance.at_pose(world, robot_id, names, low, fingers, parts)
        high_gap = clearance.at_pose(world, robot_id, names, high, fingers, parts)
        assert high_gap > low_gap, (low_gap, high_gap)

        start = clearance.at_pose(world, robot_id, names, hand.skills.ik.current('L'), fingers, parts)
        sweep = clearance.clear_hand(world, robot_id, names, hand.skills.ik.current('L'), low,
                                     fingers, parts, samples=6)
        assert sweep.clearance_m <= start + 1e-9
        assert 0.0 <= sweep.at <= 1.0
    finally:
        world.stop()


def test_joint_torques_give_the_flange_wrench_without_a_wrist_sensor():
    """w = (J^T)+ tau_ext: the arm reports force from its own joints, validated against the truth."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_fuselage, building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits, sensing
    from steward.ego.force.arm import ArmHand
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    fuselage = airplane_fuselage(mass=5.0).to_dict()
    fuselage['id'] = 'w:plane-fuselage'
    fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, fuselage]},
                     fasten=FastenConfig(mode='off'), speed=math.inf, tool_contacts=True)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0))
        source = sensing.JointWrenchSource(world, hand._robot, 'L', mode='constraint')
        hand.approach([0.42 + ARM_MOUNT_X, 0.18, bench_top + 0.02], height=0.08)
        hand.grip(True)
        assert source.measure().force_n < 0.05, 'no contact at rest'
        hand.press(1.2, travel_m=0.12, seconds=12.0, retreat=False)
        estimated = source.measure().force_n
        truth = hand.tip_force()
        assert truth > 0.5, truth
        assert abs(estimated - truth) < 0.5 * truth, (estimated, truth)
    finally:
        world.stop()


def test_a_guarded_approach_ends_on_contact_not_on_a_distance():
    """The ported ForceHarness primitive: compliant descent, lead-clamped, ends on the contact event."""
    from steward.assets.cobot import ARM_MOUNT_X, cobot_magic
    from steward.assets.generators import airplane_fuselage, building, dining_table
    from steward.ego.cobot_skills import CobotSkills, MotionConfig
    from steward.ego.force import Limits, sensing
    from steward.ego.force.arm import ArmHand
    from steward.ego.force.guard import Guard
    from steward.scene.fasteners import FastenConfig
    from steward.world.sim import WorldSim

    bench_top = 0.92
    room = building(width=4.0, depth=4.0, height=2.6).to_dict()
    room['id'] = 'w:room'
    robot = cobot_magic(gripper_collision=True).to_dict()
    robot['id'] = 'w:cobot'
    bench = dining_table(width=1.2, depth=0.9, height=bench_top).to_dict()
    bench['id'] = 'w:bench'
    bench['pose']['value']['p'] = [0.92 + ARM_MOUNT_X, 0.0, 0.0]
    fuselage = airplane_fuselage(mass=5.0).to_dict()
    fuselage['id'] = 'w:plane-fuselage'
    fuselage['pose']['value']['p'] = [0.42 + ARM_MOUNT_X, 0.18, bench_top]
    world = WorldSim({'mode': 'world', 'entities': [room, robot, bench, fuselage]},
                     fasten=FastenConfig(mode='off'), speed=math.inf, tool_contacts=True)
    try:
        skills = CobotSkills(command=lambda command: world.command('w:cobot', command),
                             state=lambda: world.sensors('w:cobot'), config=MotionConfig(tick_s=0.01))
        for _ in range(200):
            world.step()
        hand = ArmHand(world, skills, arm='L', limits=Limits(max_force_n=25.0),
                       force=sensing.JointWrenchSource(world, 'w:cobot', 'L', mode='constraint'))
        hand.grip(True)
        hand.approach([0.42 + ARM_MOUNT_X, 0.18, bench_top + 0.12], height=0.03)
        start = float(np.asarray(hand.tcp(), float)[2])
        guard = Guard(hand=hand, f_contact=0.4, f_cap=20.0)
        report = guard.move_until_contact([0.0, 0.0, -1.0], max_distance=0.20, f_threshold=0.4)
        assert report.termination == 'contact', report.to_dict()
        assert 0.0 < report.travel_m < 0.20
        assert float(np.asarray(hand.tcp(), float)[2]) < start
        assert report.peak_force_n < 20.0
    finally:
        world.stop()
