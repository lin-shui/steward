from __future__ import annotations

import copy

import mujoco
import pytest

from steward.assets.generators import GENERATORS, steward_bot
from steward.scene.extent import entity_obb
from steward.scene.mjcf import build_mjcf
from steward.scene.schema import Entity, Link, RigidTree, SceneState, exact, pose, primitive
from steward.scene.validate import validate_ego, validate_world


def test_world_scene_round_trips_and_validates(kitchen_scene):
    assert validate_world(kitchen_scene) == []
    assert SceneState.from_dict(kitchen_scene).to_dict() == kitchen_scene


def test_world_state_rejects_estimate_metadata(kitchen_scene):
    scene = copy.deepcopy(kitchen_scene)
    scene["entities"][1]["pose"]["unc"] = {"kind": "gaussian", "cov": [0.01] * 36}
    assert any("must not carry 'unc'" in e for e in validate_world(scene))


def test_ego_state_reports_world_identifier_as_leak():
    robot = steward_bot().to_dict()
    robot["id"] = "e:self"
    ego = {"mode": "ego", "frame": "map", "self": "e:self", "entities": [robot],
           "relations": [{"type": "supported-by", "a": {"entity": "e:self"}, "b": {"entity": "w:table-1"},
                          "derived": True}]}
    errors = validate_ego(ego)
    assert any("leaked into ego state" in e for e in errors)


def test_rigid_tree_rejects_unconnected_link_and_bad_geometry():
    ent = GENERATORS["cabinet_with_drawer"]().to_dict()
    ent["id"] = "w:cab"
    ent["body"]["joints"] = []
    ent["body"]["links"][0]["geometry"]["collision"][0]["size"] = [1.0, 1.0]
    errors = validate_world({"mode": "world", "entities": [ent]})
    assert any("not connected by a joint" in e for e in errors)
    assert any("needs 3 positive size values" in e for e in errors)


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_every_generator_compiles_to_mjcf(name):
    kwargs = {"stains": [[0.1, -0.1]]} if name == "stained_table" else {}
    ent = GENERATORS[name](**kwargs)
    ent.id = "w:x"
    model = build_mjcf(SceneState(mode="world", entities=[ent])).compile()
    assert model.nbody >= 2


def test_textured_drawer_front_rides_the_slide():
    ent = GENERATORS["sideboard"](drawer_width=0.6)
    ent.id = "w:s"
    rich_build = build_mjcf(SceneState(mode="world", entities=[ent]), appearance="textured")
    flat = build_mjcf(SceneState(mode="world", entities=[ent])).xml
    drawer = rich_build.xml.split('name="w:s/drawer"', 1)[1].split("</body>", 1)[0]
    flat_drawer = flat.split('name="w:s/drawer"', 1)[1].split("</body>", 1)[0]
    assert 'type="mesh"' in drawer and 'type="box"' in drawer
    assert 'type="mesh"' not in flat_drawer
    rich_build.compile()
    cabinet = GENERATORS["cabinet_with_drawer"]()
    cabinet.id = "w:c"
    compiled = build_mjcf(SceneState(mode="world", entities=[cabinet]), appearance="textured")
    assert 'type="mesh"' in compiled.xml.split('name="w:c/drawer"', 1)[1].split("</body>", 1)[0]
    compiled.compile()


def _marble(at_z: float) -> Entity:
    link = Link(id="body", name="marble", geometry={"collision": [primitive("sphere", [0.008], pose())]},
                inertial=exact({"mass": 0.01}))
    return Entity(id="w:marble", role="object", category=exact("marble"), pose=exact(pose([0, 0, at_z])),
                  body=RigidTree(root=exact("free"), links=[link], joints=[]))


def test_textured_contact_keeps_the_fitted_primitive():
    """Textured mode draws the scan but keeps fitted collision; SDF made the kitchen ~25× slower."""
    bowl = GENERATORS["bowl"]()
    bowl.id = "w:bowl"
    scene = SceneState(mode="world", entities=[bowl, _marble(0.03)])
    flat = build_mjcf(scene)
    rich = build_mjcf(scene, appearance="textured")
    flat_body = flat.xml.split('name="w:bowl/body"', 1)[1].split("</body>", 1)[0]
    rich_body = rich.xml.split('name="w:bowl/body"', 1)[1].split("</body>", 1)[0]
    assert 'type="sdf"' not in flat.xml and 'type="cylinder"' in flat_body
    assert 'type="sdf"' not in rich_body and 'type="cylinder"' in rich_body and 'type="mesh"' in rich_body
    glass = GENERATORS["cup"]()
    glass.id = "w:g"
    glass_xml = build_mjcf(SceneState(mode="world", entities=[glass]), appearance="textured").xml
    assert 'type="sdf"' not in glass_xml and "<material " not in glass_xml

    def settled(build: object) -> tuple[int, int, int]:
        model = build.compile()
        data = mujoco.MjData(model)
        model.opt.gravity[:] = 0
        build.apply_initial(model, data)
        assert all(size > 0 for size in entity_obb(model, data, build.names["w:bowl"]).size)
        kinds = model.geom_type
        cylinder = next(i for i in range(model.ngeom) if kinds[i] == mujoco.mjtGeom.mjGEOM_CYLINDER)
        sdf = [i for i in range(model.ngeom) if kinds[i] == mujoco.mjtGeom.mjGEOM_SDF]
        return int(data.ncon), int(model.geom_contype[cylinder]), len(sdf)

    flat_contacts, flat_cylinder, flat_sdfs = settled(flat)
    rich_contacts, rich_cylinder, rich_sdfs = settled(rich)
    assert flat_contacts >= 1 and flat_cylinder == 1 and flat_sdfs == 0
    assert rich_contacts >= 1 and rich_cylinder == 1 and rich_sdfs == 0

    bowl.pose.value["p"] = [0.0, 0.0, 0.2]
    room = GENERATORS["building"](width=2.0, depth=2.0, height=1.0)
    room.id = "w:room"
    rested = build_mjcf(SceneState(mode="world", entities=[room, bowl]), appearance="textured")
    model = rested.compile()
    data = mujoco.MjData(model)
    rested.apply_initial(model, data)
    for _ in range(800):
        mujoco.mj_step(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "w:bowl/body")
    assert data.xpos[bid][2] == pytest.approx(0.0, abs=0.01)
    assert data.ncon > 0
    scissors = GENERATORS["scissors"]()
    scissors.id = "w:cut"
    assert 'type="sdf"' not in build_mjcf(SceneState(mode="world", entities=[scissors]), appearance="textured").xml
    sideboard = GENERATORS["sideboard"](drawer_width=0.6)
    sideboard.id = "w:s"
    held = build_mjcf(SceneState(mode="world", entities=[sideboard]), appearance="textured")
    model = held.compile()
    carcass = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "w:s/body")
    boxes = [g for g in range(model.ngeom)
             if model.geom_bodyid[g] == carcass and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    assert boxes and all(model.geom_contype[g] == 1 for g in boxes)


def test_textured_table_keeps_its_legs_and_holds_a_bowl():
    """Furniture and tableware keep fitted contact under textured mode."""
    table = GENERATORS["dining_table"]()
    table.id = "w:table"
    bowl = GENERATORS["bowl"]()
    bowl.id = "w:bowl"
    bowl.pose.value["p"] = [0.1, 0.0, 0.75]
    room = GENERATORS["building"](width=3.0, depth=3.0, height=1.0)
    room.id = "w:room"
    build = build_mjcf(SceneState(mode="world", entities=[room, table, bowl]), appearance="textured")
    table_body = build.xml.split('name="w:table/body"', 1)[1].split("</body>", 1)[0]
    bowl_body = build.xml.split('name="w:bowl/body"', 1)[1].split("</body>", 1)[0]
    assert 'type="sdf"' not in table_body and 'type="box"' in table_body
    assert 'type="sdf"' not in bowl_body and 'type="cylinder"' in bowl_body
    model = build.compile()
    data = mujoco.MjData(model)
    build.apply_initial(model, data)
    for _ in range(800):
        mujoco.mj_step(model, data)
    table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "w:table/body")
    bowl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "w:bowl/body")
    assert data.xpos[table_id][2] == pytest.approx(0.0, abs=0.02)
    assert data.xpos[bowl_id][2] == pytest.approx(0.75, abs=0.05)


def test_textured_appearance_dresses_furniture_and_casts_a_key_light():
    ent = GENERATORS["counter"]()
    ent.id = "w:x"
    scene = SceneState(mode="world", entities=[ent])
    flat = build_mjcf(scene)
    rich = build_mjcf(scene, appearance="textured")
    assert "castshadow" not in flat.xml and not flat.shadows
    assert 'castshadow="true"' in rich.xml and rich.shadows
    assert "<material " in rich.xml
    assert rich.compile().nmat >= 1
    glass = GENERATORS["cup"]()
    glass.id = "w:g"
    glass_build = build_mjcf(SceneState(mode="world", entities=[glass]), appearance="textured")
    assert "<material " not in glass_build.xml


def test_planar_root_starts_at_entity_pose(kitchen_scene):
    scene = SceneState.from_dict(kitchen_scene)
    build = build_mjcf(scene)
    model = build.compile()
    data = mujoco.MjData(model)
    build.apply_initial(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, build.names["w:robot-1"].bodies["base"])
    assert data.xpos[bid][:2] == pytest.approx([-1.8, -1.2], abs=1e-6)
