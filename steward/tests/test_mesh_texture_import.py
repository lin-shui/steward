"""Mesh UV textures (``textureFile``) and mesh scale compile, validate and stay off primitives."""

from __future__ import annotations

import struct
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from steward.scene.mjcf import build_mjcf
from steward.scene.schema import Entity, Link, RigidTree, SceneState, exact, pose
from steward.scene.validate import validate_world


def _box_msh(path: Path) -> None:
    vertices = np.array([[x, y, z] for x in (0, 0.2) for y in (0, 0.3) for z in (0, 0.4)], dtype="<f4")
    faces = np.array(
        [[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7], [0, 4, 1], [1, 4, 5],
         [2, 3, 6], [3, 7, 6], [0, 2, 4], [2, 6, 4], [1, 5, 3], [3, 5, 7]],
        dtype="<i4",
    )
    path.write_bytes(struct.pack("<4i", 8, 0, 0, 12) + vertices.tobytes() + faces.tobytes())


def test_mesh_texture_file_compiles_and_validates(tmp_path: Path):
    mesh = tmp_path / "box.msh"
    tex = tmp_path / "albedo.png"
    _box_msh(mesh)
    Image.new("RGB", (16, 16), (200, 40, 40)).save(tex)

    visual = {
        "kind": "mesh",
        "ref": str(mesh),
        "scale": [1.0, 1.0, 1.0],
        "textureFile": str(tex),
        "pose": pose(),
    }
    collision = {
        "kind": "primitive",
        "shape": "box",
        "size": [0.2, 0.3, 0.4],
        "pose": pose([0.1, 0.15, 0.2]),
        "rgba": [0.5, 0.5, 0.5, 0.0],
    }
    link = Link(
        id="body",
        name="body",
        geometry={"visual": [visual], "collision": [collision]},
        inertial=exact({"mass": 0.4}),
    )
    ent = Entity(
        id="w:template",
        role="object",
        category=exact("bowl"),
        pose=exact(pose()),
        body=RigidTree(root=exact("free"), links=[link]),
    )
    scene = SceneState(mode="world", entities=[ent])
    assert validate_world(scene.to_dict()) == []
    build = build_mjcf(scene)
    model = build.compile()
    assert model.nmesh == 1
    assert model.ntex >= 1
    assert model.nmat >= 1
    assert any(name.endswith(".png") for name in build.assets)


def test_mesh_texture_file_rejected_on_primitive():
    bad = {
        "mode": "world",
        "entities": [{
            "id": "w:template",
            "role": "object",
            "category": {"value": "bowl"},
            "pose": {"value": {"p": [0, 0, 0], "q": [1, 0, 0, 0]}},
            "body": {
                "kind": "rigid",
                "root": {"value": "free"},
                "links": [{
                    "id": "body",
                    "name": "body",
                    "geometry": {
                        "collision": [{
                            "kind": "primitive",
                            "shape": "box",
                            "size": [0.1, 0.1, 0.1],
                            "pose": {"p": [0, 0, 0], "q": [1, 0, 0, 0]},
                            "textureFile": "/tmp/x.png",
                        }],
                    },
                    "inertial": {"value": {"mass": 0.2}},
                }],
                "joints": [],
            },
        }],
    }
    errors = validate_world(bad)
    assert any("textureFile" in e for e in errors)
