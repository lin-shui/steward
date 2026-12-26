"""Single blind-hole fastening without a second part."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from steward.assets.generators import building, dining_table, electric_screwdriver, screw_board, toy_screw
from steward.scene.fasteners import STATE_KEY, FastenConfig, blind_enabled, features, records
from steward.scene.mjcf import build_mjcf
from steward.scene.schema import Entity, Link, RigidTree, SceneState, exact, pose
from steward.world.sim import WorldSim

_spec = importlib.util.spec_from_file_location('fasten_demo', Path(__file__).parents[1] / 'scripts' / 'fasten_demo.py')
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

BOARD = 'w:screw-board'
SCREW = demo.SCREWS[0]


def board_scene() -> dict:
    scene = SceneState(mode='world')
    for factory, eid, at in [
        (building, 'w:room', [0, 0, 0]), (dining_table, 'w:table', [0, 0, 0]),
        (screw_board, BOARD, [0, 0, .751]),
        (electric_screwdriver, demo.TOOL, [-.4, 0, .751]),
        (lambda: toy_screw(0.066, 0.012, 0.024, 0.04), SCREW, [-.2, .2, .751]),
    ]:
        ent = factory(); ent.id = eid; ent.pose = exact(pose(at))
        scene.entities.append(ent)
    scene.entities.append(Entity(demo.FIXTURE, 'robot', exact('fixture'), exact(pose()),
        RigidTree(exact('fixed'), [Link('grip', 'grip', affordances=[exact('grasp-point')])])))
    return scene.to_dict()


def drive_into_hole(world: WorldSim, hole_id: str) -> bool:
    world.step_seconds(.5)
    hole = demo.feature_world(world, 'screw-hole', BOARD, hole_id)
    demo.set_pose(world, SCREW, pose(hole['entry'], world._entity_pose(BOARD)['q']))
    return demo.tighten(world, SCREW)


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv('STEWARD_SCREW_HOLE_BLIND_FIX', raising=False)
    assert not blind_enabled()
    assert blind_enabled({'STEWARD_SCREW_HOLE_BLIND_FIX': '1'})


def test_flag_off_board_holes_have_no_depth_and_no_weld(monkeypatch):
    monkeypatch.delenv('STEWARD_SCREW_HOLE_BLIND_FIX', raising=False)
    scene = SceneState.from_dict(board_scene())
    assert not [f for f in features(scene)['screw-hole'] if f.entity == BOARD]
    assert not build_mjcf(scene, fasteners=True).fastener_welds
    world = WorldSim(board_scene(), fasten=FastenConfig())
    try:
        world.step_seconds(.5)
        assert not world._fastening.inventory['screw-hole']
        assert not records(world.template)
        assert sum(world.data.eq_active) == 0
    finally:
        world.stop()


def test_flag_on_driven_screw_welds_into_one_board_hole(monkeypatch):
    monkeypatch.setenv('STEWARD_SCREW_HOLE_BLIND_FIX', '1')
    scene = SceneState.from_dict(board_scene())
    holes = [f for f in features(scene)['screw-hole'] if f.entity == BOARD]
    assert sorted(f.spec['id'] for f in holes) == [f'hole_{i}' for i in range(4)]
    assert all(f.spec['depth'] == pytest.approx(0.016) for f in holes)
    assert set(build_mjcf(scene, fasteners=True).fastener_welds) == {tuple(sorted((BOARD, SCREW)))}
    world = WorldSim(board_scene(), fasten=FastenConfig())
    try:
        assert drive_into_hole(world, 'hole_1')
        record = records(world.template)[SCREW]
        assert [h['hole'] for h in record['holes']] == ['hole_1']
        assert [(w['a'], w['b']) for w in record['welds']] == [tuple(sorted((BOARD, SCREW)))]
        assert sum(world.data.eq_active) == 1
        seat = demo.feature_world(world, 'screw', SCREW)['seat']
        entry = demo.feature_world(world, 'screw-hole', BOARD, 'hole_1')['entry']
        assert np.linalg.norm(seat - entry) < .001
        assert STATE_KEY in world.template.entity(SCREW).state_vars
    finally:
        world.stop()


def test_flag_on_undriven_screw_does_not_weld(monkeypatch):
    monkeypatch.setenv('STEWARD_SCREW_HOLE_BLIND_FIX', '1')
    world = WorldSim(board_scene(), fasten=FastenConfig())
    try:
        world.step_seconds(.5)
        hole = demo.feature_world(world, 'screw-hole', BOARD, 'hole_0')
        demo.set_pose(world, SCREW, pose(hole['entry'], world._entity_pose(BOARD)['q']))
        world.step_seconds(.7)
        assert not records(world.template)
        assert sum(world.data.eq_active) == 0
    finally:
        world.stop()


def test_flag_on_screw_resting_in_hole_welds_when_driven(monkeypatch):
    """A tip-down screw dropped onto a hole stops on the marker top, which is the blind entry."""
    monkeypatch.setenv('STEWARD_SCREW_HOLE_BLIND_FIX', '1')
    world = WorldSim(board_scene(), fasten=FastenConfig())
    try:
        world.step_seconds(.5)
        hole = demo.feature_world(world, 'screw-hole', BOARD, 'hole_2')
        demo.set_pose(world, SCREW, pose(hole['entry'] + np.array([0, 0, .008]), world._entity_pose(BOARD)['q']))
        world.step_seconds(1.0)
        rest = demo.feature_world(world, 'screw', SCREW)['tip'] - hole['entry']
        assert abs(rest[2]) < .003
        assert demo.tighten(world, SCREW)
        assert [h['hole'] for h in records(world.template)[SCREW]['holes']] == ['hole_2']
    finally:
        world.stop()
