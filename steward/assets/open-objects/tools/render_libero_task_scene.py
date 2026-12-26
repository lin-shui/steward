#!/usr/bin/env python3
"""Compose a LIBERO kitchen arena + open-objects props and render a task vignette.

Scene and objects all come from ``steward/assets/open-objects`` (no Steward kitchen
assets). Task: place the porcelain mug onto the wooden tray.
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]  # assets/open-objects
LIBERO = HERE / "libero"
DEFAULT_OUT = HERE.parents[1] / "var" / "open-objects-libero-task"

# Table top is at z ≈ 0.8 in libero_kitchen_tabletop_base_style.xml.
OBJECTS = [
    # name, xml path, (x, y, z), yaw_deg — props on the table
    ("wooden_tray", LIBERO / "turbosquid_objects/wooden_tray/wooden_tray.xml",
     (0.05, -0.12, 0.82), 15.0),
    ("porcelain_mug", LIBERO / "turbosquid_objects/porcelain_mug/porcelain_mug.xml",
     (-0.12, 0.10, 0.82), -25.0),
    ("white_bowl", LIBERO / "stable_scanned_objects/white_bowl/white_bowl.xml",
     (0.18, 0.14, 0.82), 0.0),
    ("plate", LIBERO / "stable_scanned_objects/plate/plate.xml",
     (-0.05, 0.22, 0.805), 40.0),
    ("akita_black_bowl", LIBERO / "stable_scanned_objects/akita_black_bowl/akita_black_bowl.xml",
     (0.22, -0.08, 0.82), 10.0),
]


def _yaw_quat(yaw_deg: float) -> str:
    h = np.deg2rad(yaw_deg) * 0.5
    return f"{np.cos(h):.6f} 0 0 {np.sin(h):.6f}"


def _prefix_assets(obj_root: ET.Element, prefix: str, obj_dir: Path) -> tuple[list[ET.Element], list[ET.Element]]:
    """Return (asset children, visual geoms) with unique names and absolute paths."""
    assets: list[ET.Element] = []
    asset = obj_root.find("asset")
    if asset is not None:
        for child in list(asset):
            tag = child.tag
            el = ET.Element(tag, child.attrib)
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

    geoms: list[ET.Element] = []
    for geom in obj_root.findall(".//geom"):
        # Visual meshes only (group 1) for a clean task vignette.
        group = geom.attrib.get("group", "0")
        if group != "1" and geom.attrib.get("type") != "mesh":
            continue
        if geom.attrib.get("type") != "mesh":
            continue
        g = ET.Element("geom", geom.attrib)
        if "mesh" in g.attrib:
            g.set("mesh", f"{prefix}/{g.attrib['mesh']}")
        if "material" in g.attrib:
            g.set("material", f"{prefix}/{g.attrib['material']}")
        g.set("conaffinity", "0")
        g.set("contype", "0")
        g.set("group", "1")
        geoms.append(g)
    return assets, geoms


def compose_mjcf(arena_path: Path) -> str:
    arena = ET.parse(arena_path).getroot()
    # Rewrite relative arena asset paths to absolute (cwd-independent).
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

    # Closer task camera looking at the tabletop (quat ≈ look from front-right down).
    ET.SubElement(
        world, "camera",
        name="taskview",
        mode="fixed",
        pos="0.70 -0.55 1.20",
        quat="0.60 0.35 0.35 0.60",
    )

    placements = []
    for name, xml_path, pos, yaw in OBJECTS:
        obj_root = ET.parse(xml_path).getroot()
        assets, geoms = _prefix_assets(obj_root, name, xml_path.parent)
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
        })

    arena.set("model", "open-objects-libero-task")
    return ET.tostring(arena, encoding="unicode"), placements


def _render(model: mujoco.MjModel, data: mujoco.MjData, camera: str | int,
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

    args.out.mkdir(parents=True, exist_ok=True)
    mjcf, placements = compose_mjcf(args.arena)
    mjcf_path = args.out / "task_scene.xml"
    mjcf_path.write_text(mjcf)

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    views = {}
    for cam in ("taskview", "agentview", "frontview", "sideview"):
        try:
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        except Exception:
            continue
        if cid < 0:
            continue
        rgb = _render(model, data, cam, args.width, args.height)
        path = args.out / f"render_{cam}.png"
        Image.fromarray(rgb).save(path)
        views[cam] = str(path)
        print(f"[render] {cam} -> {path}", flush=True)

    # Compare strip: agent + task close-up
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
            draw.text((i * w + 8, 10), f"LIBERO kitchen + props · {cam}", fill=(255, 255, 255))
        sheet_path = args.out / "task_compare.png"
        sheet.save(sheet_path)
        print(f"[render] compare -> {sheet_path}", flush=True)

    meta = {
        "task": "把瓷杯放到木质托盘上。",
        "task_en": "Put the porcelain mug onto the wooden tray.",
        "arena": str(args.arena.relative_to(HERE)),
        "source_root": str(HERE),
        "placements": placements,
        "views": views,
        "note": "Scene arena and all props are from steward/assets/open-objects only.",
    }
    (args.out / "task.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps({"out": str(args.out), "n_objects": len(placements)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
