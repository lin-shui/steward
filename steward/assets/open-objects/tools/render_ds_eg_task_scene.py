#!/usr/bin/env python3
"""Compose a kitchen vignette from DISCOVERSE + EmbodiedGen open-objects and render it.

Arena: LIBERO kitchen tabletop under ``steward/assets/open-objects/libero/scenes`` (no scene
XML ships with discoverse/embodiedgen). Props: normalised ``object.xml`` from
``discoverse/objects`` and ``embodiedgen/objects``.
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]  # assets/open-objects
LIBERO = HERE / "libero"
DISCO = HERE / "discoverse" / "objects"
EG = HERE / "embodiedgen" / "objects"
DEFAULT_OUT = HERE.parents[1] / "var" / "open-objects-ds-eg-task"

# name, object root, (x, y, z), yaw_deg — on the LIBERO table (z ≈ 0.82)
OBJECTS = [
    ("ds_plate", DISCO / "ds_plate", (0.00, 0.18, 0.805), 10.0),
    ("ds_bowl", DISCO / "ds_bowl", (0.18, 0.08, 0.82), -15.0),
    ("ds_coffeecup", DISCO / "ds_coffeecup", (-0.16, 0.10, 0.82), 25.0),
    ("ds_kiwi", DISCO / "ds_kiwi", (0.06, -0.02, 0.82), 0.0),
    ("ds_wood", DISCO / "ds_wood", (0.22, -0.16, 0.805), 40.0),
    ("ds_spoon", DISCO / "ds_spoon", (-0.02, -0.12, 0.82), 70.0),
    ("eg_pot", EG / "eg_pot", (-0.22, -0.14, 0.82), -30.0),
    ("eg_pawn", EG / "eg_pawn", (0.12, 0.20, 0.82), 0.0),
]


def _yaw_quat(yaw_deg: float) -> str:
    h = np.deg2rad(yaw_deg) * 0.5
    return f"{np.cos(h):.6f} 0 0 {np.sin(h):.6f}"


def _prefix_assets(obj_root: ET.Element, prefix: str, obj_dir: Path) -> tuple[list[ET.Element], list[ET.Element]]:
    """Unique-name assets and visual geoms (contype=0 mesh, or first textured mesh)."""
    assets: list[ET.Element] = []
    asset = obj_root.find("asset")
    if asset is not None:
        for child in list(asset):
            el = ET.Element(child.tag, child.attrib)
            if "name" in el.attrib:
                el.set("name", f"{prefix}/{el.attrib['name']}")
            if "file" in el.attrib:
                el.set("file", str((obj_dir / el.attrib["file"]).resolve()))
            if "texture" in el.attrib:
                el.set("texture", f"{prefix}/{el.attrib['texture']}")
            if "mesh" in el.attrib:
                el.set("mesh", f"{prefix}/{el.attrib['mesh']}")
            if "material" in el.attrib:
                el.set("material", f"{prefix}/{el.attrib['material']}")
            assets.append(el)

    body = obj_root.find("worldbody/body")
    geoms_src = list(body.findall("geom")) if body is not None else list(obj_root.findall(".//geom"))
    visual = [g for g in geoms_src
              if g.get("type") == "mesh" and g.get("contype") == "0" and g.get("conaffinity") == "0"]
    if not visual:
        visual = [g for g in geoms_src if g.get("type") == "mesh" and g.get("material")]
    if not visual:
        visual = [g for g in geoms_src if g.get("type") == "mesh"][:1]

    geoms: list[ET.Element] = []
    for geom in visual:
        g = ET.Element("geom", {k: v for k, v in geom.attrib.items()
                                if k in ("type", "mesh", "material", "rgba", "pos", "quat", "size")})
        if "mesh" in g.attrib:
            g.set("mesh", f"{prefix}/{g.attrib['mesh']}")
        if "material" in g.attrib:
            g.set("material", f"{prefix}/{g.attrib['material']}")
        g.set("conaffinity", "0")
        g.set("contype", "0")
        g.set("group", "1")
        geoms.append(g)
    return assets, geoms


def compose_mjcf(arena_path: Path) -> tuple[str, list[dict]]:
    arena = ET.parse(arena_path).getroot()
    arena_dir = arena_path.parent
    for el in arena.findall("./asset/*"):
        if "file" in el.attrib and not Path(el.attrib["file"]).is_absolute():
            el.set("file", str((arena_dir / el.attrib["file"]).resolve()))

    asset = arena.find("asset")
    world = arena.find("worldbody")
    assert asset is not None and world is not None

    visual = arena.find("visual")
    if visual is None:
        visual = ET.Element("visual")
        arena.insert(0, visual)
    global_el = visual.find("global")
    if global_el is None:
        global_el = ET.SubElement(visual, "global")
    global_el.set("offwidth", "1920")
    global_el.set("offheight", "1080")

    ET.SubElement(
        world, "camera",
        name="taskview",
        mode="fixed",
        pos="0.75 -0.55 1.25",
        quat="0.60 0.35 0.35 0.60",
    )

    placements = []
    for name, obj_dir, pos, yaw in OBJECTS:
        xml_path = obj_dir / "object.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(xml_path)
        obj_root = ET.parse(xml_path).getroot()
        assets, geoms = _prefix_assets(obj_root, name, obj_dir)
        if not geoms:
            raise SystemExit(f"{name}: no visual mesh geom in {xml_path}")
        for a in assets:
            asset.append(a)
        body = ET.SubElement(
            world, "body",
            name=f"obj/{name}",
            pos=f"{pos[0]} {pos[1]} {pos[2]}",
            quat=_yaw_quat(yaw),
        )
        for g in geoms:
            body.append(g)
        placements.append({
            "id": name,
            "source": str(xml_path.relative_to(HERE)),
            "pos": list(pos),
            "yaw_deg": yaw,
            "has_gaussians": (obj_dir / "gaussians.ply").is_file(),
        })

    arena.set("model", "open-objects-ds-eg-task")
    return ET.tostring(arena, encoding="unicode"), placements


def _render(model: mujoco.MjModel, data: mujoco.MjData, camera: str,
            width: int, height: int) -> np.ndarray:
    renderer = mujoco.Renderer(model, height, width)
    try:
        renderer.update_scene(data, camera=camera)
        return renderer.render().copy()
    finally:
        renderer.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arena", type=Path,
                    default=LIBERO / "scenes/libero_kitchen_tabletop_base_style.xml")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    missing = [n for n, d, *_ in OBJECTS if not (d / "object.xml").is_file()]
    if missing:
        raise SystemExit(f"missing object.xml for: {missing}")

    args.out.mkdir(parents=True, exist_ok=True)
    mjcf, placements = compose_mjcf(args.arena)
    mjcf_path = args.out / "task_scene.xml"
    mjcf_path.write_text(mjcf)

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    views = {}
    for cam in ("taskview", "agentview", "frontview", "sideview"):
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        if cid < 0:
            continue
        rgb = _render(model, data, cam, args.width, args.height)
        path = args.out / f"render_{cam}.png"
        Image.fromarray(rgb).save(path)
        views[cam] = str(path)
        print(f"[render] {cam} -> {path}", flush=True)

    imgs = []
    for cam in ("agentview", "taskview"):
        p = args.out / f"render_{cam}.png"
        if p.is_file():
            imgs.append((cam, Image.open(p)))
    if imgs:
        w, h = imgs[0][1].size
        sheet = Image.new("RGB", (w * len(imgs), h + 36), (18, 18, 18))
        draw = ImageDraw.Draw(sheet)
        for i, (cam, im) in enumerate(imgs):
            sheet.paste(im, (i * w, 36))
            draw.text((i * w + 8, 10),
                      f"DISCOVERSE+EmbodiedGen props · {cam}", fill=(255, 255, 255))
        sheet_path = args.out / "task_compare.png"
        sheet.save(sheet_path)
        print(f"[render] compare -> {sheet_path}", flush=True)

    meta = {
        "task": "DISCOVERSE + EmbodiedGen open-objects kitchen vignette",
        "arena": str(args.arena.relative_to(HERE)),
        "source_root": str(HERE),
        "props": {
            "discoverse": [p["id"] for p in placements if p["id"].startswith("ds_")],
            "embodiedgen": [p["id"] for p in placements if p["id"].startswith("eg_")],
        },
        "placements": placements,
        "views": views,
        "note": ("Arena from libero/scenes; props from discoverse/objects and "
                 "embodiedgen/objects under steward/assets/open-objects."),
    }
    (args.out / "task.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(args.out), "n_objects": len(placements),
                      "views": list(views)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
