"""Steward templates for the supplied MuJoCo photography rack and stock."""

from __future__ import annotations

from functools import lru_cache
from math import pi
from pathlib import Path

import mujoco

from steward.math3d import pose_compose, pose_inverse, quat_from_axis_angle
from steward.scene.schema import Entity, Link, RigidTree, exact, pose, primitive

_MODELS = Path(__file__).with_name("lab_rack")
_STOCK = ("packed_part_", "cable_bundle_", "black_tray_", "bagged_cable_", "top_tray_", "cardboard_tube")


@lru_cache(maxsize=1)
def _source() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(str(_MODELS / "rack.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _parts(model, body: int, at: dict | None = None):
    """Yield source geometry and whether it participates in contacts."""
    for gid in range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body]):
        geom = model.geom(gid)
        kind = mujoco.mjtGeom(int(geom.type[0])).name.removeprefix("mjGEOM_").lower()
        size = geom.size.tolist()
        if kind == "box":
            size = [2 * s for s in size]
        else:
            size = [size[0], 2 * size[1]]
        placement = pose(geom.pos.tolist(), geom.quat.tolist())
        if at is not None:
            placement = pose_compose(at, placement)
        rgba = model.mat_rgba[int(geom.matid[0])] if geom.matid[0] >= 0 else geom.rgba
        yield geom.name, primitive(kind, size, placement, rgba.tolist()), bool(geom.contype[0] or geom.conaffinity[0])


def lab_rack_part(part: str = "frame", layout: str = "picking") -> Entity:
    """Build the named fixture or movable item from the bundled MuJoCo model."""
    model, data = _source()
    affordances = []
    material = {"friction": 0.85}
    category, role, mass = "cabinet", "object", None
    if part == "frame":
        geoms = [row for row in _parts(model, 0) if row[0] != "back_wall"]
        for tier in range(3):
            shelf = model.body(f"shelf_{tier}").id
            geoms.extend(_parts(model, shelf, pose(data.xpos[shelf].tolist(), data.xquat[shelf].tolist())))
    elif part == "back-wall":
        geoms = [row for row in _parts(model, 0) if row[0] == "back_wall"]
        category, role = "wall", "environment"
    elif part.startswith("bin_"):
        category, affordances = "box", ["container"]
        _, tier, column = part.split("_")
        bin_id = model.body(part).id
        anchor = pose_inverse(pose(data.xpos[bin_id].tolist()))
        bin_pose = pose(data.xpos[bin_id].tolist(), data.xquat[bin_id].tolist())
        geoms = list(_parts(model, bin_id, pose_compose(anchor, bin_pose)))
        for i in range(1, model.nbody):
            name = model.body(i).name
            if not name.startswith(_STOCK) and name not in ("pick_target", "circuit_board"):
                continue
            if name in ("pick_target", "circuit_board") and layout == "picking":
                continue
            if name == "pick_target" and layout == "slide":
                continue
            if (layout == "packet" and name.startswith("bagged_cable_0_")) or (
                    layout == "slide" and name.startswith("packed_part_")):
                continue
            x, _, z = data.xpos[i]
            row = 0 if z < .65 else 1 if z < 1.3 else 2
            col = 0 if x < -.3 else 1 if x < .3 else 2
            if row == int(tier) and col == int(column):
                stock_pose = pose(data.xpos[i].tolist(), data.xquat[i].tolist())
                geoms.extend(_parts(model, i, pose_compose(anchor, stock_pose)))
    elif part == "packet":
        category, mass = "package", 0.13
        affordances = ["graspable", "flat"]
        shell = {"kind": "mesh", "ref": str(_MODELS / "packet.obj"), "pose": pose(),
                 "rgba": [0.75, 0.87, 0.94, 0.38]}
        insert_pose = pose([0., 0.035, 0.042], quat_from_axis_angle([1., 0., 0.], pi / 2))
        insert = [row for row in _parts(model, model.body("loaded_box").id, insert_pose)]
        seal = primitive("box", [.2112, .008, .005], pose([0, .158, .045]), [.68, .72, .83, 1])
        collision = primitive("box", [.2112, .324, .0792], pose([0, 0, .0396]), [0, 0, 0, 0])
        geoms = [("envelope", collision, True), ("film", shell, False), ("seal", seal, False),
                 *((name, geom, False) for name, geom, _ in insert)]
    elif part == "transfer_carton":
        category, mass = "box", .12
        material.update(friction=.65, contactTime=.004)
        affordances = ["graspable", "container", "pourable"]
        geoms = list(_parts(model, model.body(part).id, pose([0, 0, .110])))
        for name, geom, _ in geoms:
            if name == "transfer_loaded_box_panel_1_1":
                geom["rgba"][3] = .35
        tab = primitive("box", [.12, .008, .026], pose([0, .026, .200]), [.92, .33, .07, 1])
        geoms.append(("marked-end", tab, False))
    else:
        category, mass, lift = {
            "pick_target": ("block", .06, .035),
            "circuit_board": ("board", .07, .008),
            "receiving_tray": ("box", None, .024),
            "transfer_payload": ("metal insert", .8, .0225),
        }[part]
        if part == "transfer_payload":
            material.update(friction=.25, contactTime=.004)
        affordances = ["graspable"] if mass is not None else ["container"]
        geoms = list(_parts(model, model.body(part).id, pose([0., 0., lift])))

    visible = [geom for _, geom, _ in geoms if geom["rgba"][3] > 0]
    physical = [geom for _, geom, enabled in geoms if enabled]
    link = Link(id="body", name=part, geometry={"visual": visible, "collision": physical},
                affordances=[exact(item) for item in affordances], material=exact(material),
                inertial=exact({"mass": mass}) if mass is not None else None)
    return Entity(id="w:template", role=role, category=exact(category), pose=exact(pose()),
                  body=RigidTree(root=exact("free" if mass is not None else "fixed"), links=[link]))
