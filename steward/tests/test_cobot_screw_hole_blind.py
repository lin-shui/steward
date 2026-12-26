"""The small cobot screw's 18 mm tip-to-seat span can engage a 16 mm blind hole."""
from __future__ import annotations

import numpy as np

from steward.assets.generators import building, dining_table, electric_screwdriver, screw_board, toy_screw
from steward.scene.fasteners import FastenConfig, features, records
from steward.scene.mjcf import build_mjcf
from steward.scene.schema import Entity, Link, RigidTree, SceneState, exact, pose
from steward.world.sim import WorldSim

import test_screw_hole_blind as blind

BOARD = 'w:board'
SCREW = blind.SCREW
demo = blind.demo


def cobot_board_scene() -> dict:
    scene = SceneState(mode='world')
    for factory, eid, at in [
        (building, 'w:room', [0, 0, 0]), (dining_table, 'w:table', [0, 0, 0]),
        (screw_board, BOARD, [0, 0, .751]),
        (electric_screwdriver, demo.TOOL, [-.4, 0, .751]),
        (toy_screw, SCREW, [-.2, .2, .751]),
    ]:
        ent = factory(); ent.id = eid; ent.pose = exact(pose(at))
        scene.entities.append(ent)
    scene.entities.append(Entity(demo.FIXTURE, 'robot', exact('fixture'), exact(pose()),
        RigidTree(exact('fixed'), [Link('grip', 'grip', affordances=[exact('grasp-point')])])))
    return scene.to_dict()


def test_cobot_flag_off_no_board_holes(monkeypatch):
    monkeypatch.delenv('STEWARD_SCREW_HOLE_BLIND_FIX', raising=False)
    scene = SceneState.from_dict(cobot_board_scene())
    assert not [f for f in features(scene)['screw-hole'] if f.entity == BOARD]
    assert not build_mjcf(scene, fasteners=True).fastener_welds


def test_cobot_flag_on_four_holes_and_weld_pair(monkeypatch):
    monkeypatch.setenv('STEWARD_SCREW_HOLE_BLIND_FIX', '1')
    scene = SceneState.from_dict(cobot_board_scene())
    holes = [f for f in features(scene)['screw-hole'] if f.entity == BOARD]
    assert sorted(f.spec['id'] for f in holes) == [f'hole_{i}' for i in range(4)]
    assert set(build_mjcf(scene, fasteners=True).fastener_welds) == {tuple(sorted((BOARD, SCREW)))}


def test_cobot_small_screw_resting_in_hole_welds_when_driven(monkeypatch):
    monkeypatch.setenv('STEWARD_SCREW_HOLE_BLIND_FIX', '1')
    world = WorldSim(cobot_board_scene(), fasten=FastenConfig())
    try:
        world.step_seconds(.5)
        hole = demo.feature_world(world, 'screw-hole', BOARD, 'hole_1')
        demo.set_pose(world, SCREW, pose(hole['entry'] + np.array([0, 0, .005]), world._entity_pose(BOARD)['q']))
        world.step_seconds(1.0)
        rest = demo.feature_world(world, 'screw', SCREW)['tip'] - hole['entry']
        assert abs(rest[2]) < .003
        assert demo.tighten(world, SCREW)
        record = records(world.template)[SCREW]
        assert [h['hole'] for h in record['holes']] == ['hole_1']
        assert [(w['a'], w['b']) for w in record['welds']] == [tuple(sorted((BOARD, SCREW)))]
        assert sum(world.data.eq_active) == 1
    finally:
        world.stop()
