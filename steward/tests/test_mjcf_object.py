"""MJCF object imports keep source visuals and collisions, stand on the floor and fail before publishing."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import pytest
from PIL import Image

from steward.assets.mjcf_object import MjcfImportError, import_mjcf_object
from steward.authoring.service import AuthoringService
from steward.cli import main
from steward.scene.extent import entity_obb
from steward.scene.mjcf import build_mjcf
from steward.scene.schema import Entity, SceneState, exact, pose


def _obj(path: Path, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> None:
    """Axis-aligned box mesh spanning ``lo``..``hi``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    faces = [(1, 3, 2), (2, 3, 4), (5, 6, 7), (6, 8, 7), (1, 2, 5), (2, 6, 5),
             (3, 7, 4), (4, 7, 8), (1, 5, 3), (3, 5, 7), (2, 4, 6), (4, 8, 6)]
    path.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in v) + "".join(f"f {a} {b} {c}\n" for a, b, c in faces))


def _libero(tmp: Path) -> Path:
    """LIBERO layout: one textured visual mesh at half scale and a box decomposition."""
    _obj(tmp / "visual" / "model.obj", (-0.1, -0.1, -0.04), (0.1, 0.1, 0.04))
    Image.new("RGB", (8, 8), (200, 100, 50)).save(tmp / "texture.png")
    (tmp / "bowl.xml").write_text("""<mujoco model="model">
  <asset>
    <texture file="texture.png" name="tex" type="2d"/>
    <material name="model" texture="tex"/>
    <mesh file="visual/model.obj" name="model_vis" scale="0.5 0.5 0.5"/>
  </asset>
  <worldbody><body><body name="object">
    <geom type="mesh" mesh="model_vis" conaffinity="0" contype="0" group="1" material="model"/>
    <geom type="box" pos="0 0 -0.015" size="0.05 0.05 0.005"/>
    <geom type="box" pos="0.045 0 0.0" quat="1 0 0 0" size="0.005 0.05 0.02"/>
  </body></body></worldbody>
</mujoco>
""")
    return tmp / "bowl.xml"


def _robocasa(tmp: Path) -> Path:
    """RoboCasa layout: default classes, two visual meshes with their own materials, mesh collisions."""
    _obj(tmp / "visual" / "body.obj", (-0.05, -0.05, 0.0), (0.05, 0.05, 0.12))
    _obj(tmp / "visual" / "lid.obj", (-0.03, -0.03, 0.12), (0.03, 0.03, 0.14))
    _obj(tmp / "collision" / "c0.obj", (-0.05, -0.05, 0.0), (0.05, 0.05, 0.12))
    _obj(tmp / "collision" / "c1.obj", (-0.03, -0.03, 0.12), (0.03, 0.03, 0.14))
    Image.new("RGB", (8, 8), (20, 40, 60)).save(tmp / "visual" / "T_body_BC.png")
    (tmp / "model.xml").write_text("""<mujoco model="model">
  <compiler angle="radian"/>
  <asset>
    <mesh file="visual/body.obj" name="body_vis"/>
    <mesh file="visual/lid.obj" name="lid_vis"/>
    <texture file="visual/T_body_BC.png" name="body_tex" type="2d"/>
    <material name="body_mat" texture="body_tex"/>
    <material name="lid_mat" rgba="0.1 0.2 0.3 1"/>
    <mesh file="collision/c0.obj" name="c0"/>
    <mesh file="collision/c1.obj" name="c1"/>
  </asset>
  <default>
    <default class="visual"><geom conaffinity="0" contype="0" group="1" type="mesh"/></default>
    <default class="collision"><geom group="0" rgba="1 1 1 0.25"/></default>
  </default>
  <worldbody><body pos="0.3 0 0.5"><body name="object">
    <geom class="visual" mesh="body_vis" material="body_mat"/>
    <geom class="visual" mesh="lid_vis" material="lid_mat"/>
    <geom class="collision" type="mesh" mesh="c0"/>
    <geom class="collision" type="mesh" mesh="c1"/>
  </body></body></worldbody>
</mujoco>
""")
    return tmp / "model.xml"


def _bounds(template: dict) -> tuple[list[float], list[float]]:
    ent = Entity.from_dict(template)
    ent.id, ent.pose = "w:x", exact(pose())
    build = build_mjcf(SceneState(mode="world", entities=[ent]))
    model = build.compile()
    data = mujoco.MjData(model)
    build.apply_initial(model, data)
    obb = entity_obb(model, data, build.names["w:x"])
    return list(obb.size), list(obb.center)


def test_libero_layout_keeps_texture_and_box_decomposition(tmp_path):
    out = tmp_path / "out" / "bowl"
    report = import_mjcf_object(_libero(tmp_path / "src"), out, category="bowl", mass=0.25,
                                affordances=["graspable", "container"], attribution="LIBERO, CC BY 4.0",
                                license="CC-BY-4.0")
    template = json.loads((out / "template.json").read_text())
    link = template["body"]["links"][0]
    assert report["visuals"] == 1 and report["textures"] == 1
    assert report["collisions"] == 2 and report["collisionKinds"] == ["box"]
    assert report["validation"]["ok"] and report["attribution"] == "LIBERO, CC BY 4.0"
    sizes = [s for g in link["geometry"]["collision"] for s in g["size"]]
    assert sizes == pytest.approx([0.1, 0.1, 0.01, 0.01, 0.1, 0.04])
    assert link["geometry"]["visual"][0]["scale"] == [0.5, 0.5, 0.5]
    assert link["geometry"]["visual"][0]["rgba"] == pytest.approx([200 / 255, 100 / 255, 50 / 255, 1], abs=1e-3)
    assert link["inertial"]["value"]["mass"] == 0.25
    for geom in link["geometry"]["visual"] + link["geometry"]["collision"]:
        for key in ("ref", "textureFile"):
            if key in geom:
                assert Path(geom[key]).is_file() and Path(geom[key]).is_relative_to(out)
    size, center = _bounds(template)
    assert size == pytest.approx([0.1, 0.1, 0.04], abs=1e-6)
    assert center == pytest.approx([0, 0, 0.02], abs=1e-6)
    assert json.loads((out / "report.json").read_text())["sha256"] == report["sha256"]


def test_mesh_bounds_are_exact_when_inertia_axes_are_skewed(tmp_path):
    wedge = tmp_path / "wedge.obj"
    wedge.write_text("v 0 0 0\nv 0.2 0 0\nv 0 0 0.1\nv 0 0.05 0\nv 0.2 0.05 0\nv 0 0.05 0.1\n"
                     "f 1 3 2\nf 4 5 6\nf 1 2 5\nf 1 5 4\nf 1 4 6\nf 1 6 3\nf 2 3 6\nf 2 6 5\n")
    template = {"id": "w:x", "role": "object", "category": {"value": "wedge"},
                "pose": {"value": pose()},
                "body": {"kind": "rigid", "root": {"value": "fixed"}, "joints": [], "links": [
                    {"id": "body", "name": "body", "geometry": {"visual": [
                        {"kind": "mesh", "ref": str(wedge), "pose": pose()}]}}]}}
    size, center = _bounds(template)
    assert size == pytest.approx([0.2, 0.05, 0.1], abs=1e-6)
    assert center == pytest.approx([0.1, 0.025, 0.05], abs=1e-6)


def test_origin_rests_on_the_lowest_collision_point(tmp_path):
    source = _libero(tmp_path / "src")
    source.write_text(source.read_text().replace('pos="0 0 -0.015"', 'pos="0 0 -0.010"')
                      .replace('pos="0.045 0 0.0"', 'pos="0.045 0 0.005"'))
    out = tmp_path / "out" / "bowl"
    import_mjcf_object(source, out, category="bowl", mass=0.25, affordances=[])
    template = json.loads((out / "template.json").read_text())
    boxes = template["body"]["links"][0]["geometry"]["collision"]
    assert min(b["pose"]["p"][2] - b["size"][2] / 2 for b in boxes) == pytest.approx(0, abs=1e-6)
    size, center = _bounds(template)
    assert center[2] - size[2] / 2 == pytest.approx(-0.005, abs=1e-6)


def test_robocasa_layout_resolves_classes_offsets_and_every_visual(tmp_path):
    out = tmp_path / "out" / "kettle"
    report = import_mjcf_object(_robocasa(tmp_path / "src"), out, category="kettle", mass=0.8,
                                affordances=["graspable"])
    template = json.loads((out / "template.json").read_text())
    visual = template["body"]["links"][0]["geometry"]["visual"]
    assert report["visuals"] == 2 and report["textures"] == 1
    assert report["collisionKinds"] == ["mesh"] and report["collisions"] == 2
    assert visual[1]["rgba"] == [0.1, 0.2, 0.3, 1.0] and "textureFile" not in visual[1]
    size, center = _bounds(template)
    assert size == pytest.approx([0.1, 0.1, 0.14], abs=1e-6)
    assert center == pytest.approx([0, 0, 0.07], abs=1e-6)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda x: x.replace('<body name="object">', '<body name="object"><joint type="hinge"/>'), "free joint"),
    (lambda x: x.replace('mesh="c0"/>', 'mesh="c0" euler="0 0 1"/>'), "quat orientations"),
    (lambda x: x.replace('<body pos="0.3 0 0.5">', '<body pos="0.3 0 0.5" quat="0 0 0 1">'), "rotated bodies"),
    (lambda x: x.replace('type="mesh" mesh="c1"', 'type="cylinder" size="0.02 0.01"'), "collision cylinder"),
    (lambda x: x.replace('class="collision" type="mesh" mesh="c0"/>', 'class="nope" type="mesh" mesh="c0"/>'),
     "unknown default class"),
    (lambda x: x.replace("collision/c1.obj", "collision/missing.obj"), "missing file"),
])
def test_unsupported_sources_fail_without_output(tmp_path, edit, message):
    source = _robocasa(tmp_path / "src")
    source.write_text(edit(source.read_text()))
    out = tmp_path / "out" / "x"
    with pytest.raises(MjcfImportError, match=message):
        import_mjcf_object(source, out, category="kettle", mass=0.8, affordances=[])
    assert not out.exists()
    assert list((tmp_path / "out").glob(".mjcf-import-*")) == []


def test_existing_output_and_invalid_mass_are_refused(tmp_path):
    source = _libero(tmp_path / "src")
    with pytest.raises(MjcfImportError, match="mass"):
        import_mjcf_object(source, tmp_path / "a", category="bowl", mass=0.0, affordances=[])
    (tmp_path / "b").mkdir()
    with pytest.raises(MjcfImportError, match="already exists"):
        import_mjcf_object(source, tmp_path / "b", category="bowl", mass=0.2, affordances=[])


def test_cli_publishes_to_library_and_composes_a_scene(tmp_path, capsys):
    root = tmp_path / "root"
    source = _libero(tmp_path / "src")
    args = ["--root", str(root), "import-mjcf", str(source), "--name", "test-bowl", "--category", "bowl",
            "--mass", "0.25", "--affordance", "graspable", "--license", "CC-BY-4.0"]
    assert main(args) == 0
    printed = json.loads(capsys.readouterr().out)
    record = json.loads((root / "assets" / "objects" / f"{printed['version']}.json").read_text())
    assert record["category"] == "bowl" and record["meta"]["license"] == "CC-BY-4.0"
    with pytest.raises(SystemExit, match="already exists"):
        main(args)
    service = AuthoringService(root)
    room = service.create_asset(generator="building", params={"width": 2.0, "depth": 2.0})
    service.library.publish("room", room["template"], validation=room["validation"])
    spec = tmp_path / "scene.json"
    spec.write_text(json.dumps({"name": "bowl-scene", "entities": [
        {"id": "w:room", "asset": "room", "at": {"x": 0.0, "y": 0.0}},
        {"id": "w:bowl-1", "asset": "test-bowl", "at": {"x": 0.0, "y": 0.0}}]}))
    assert main(["--root", str(root), "compose-scene", str(spec)]) == 0
    scene = json.loads((root / "scenes" / "bowl-scene.json").read_text())
    assert scene["entities"][1]["asset"]["id"] == "test-bowl"
