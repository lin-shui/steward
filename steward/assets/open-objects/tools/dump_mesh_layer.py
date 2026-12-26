#!/usr/bin/env python3
"""Dump the mesh appearance layer for hybrid compositing.

Hides scene entities that have a resolvable ``gaussians.ply`` so the mesh layer keeps room /
furniture / robot only. Depth uses the MuJoCo metre convention.

Example::

    PYTHONPATH=src MUJOCO_GL=egl python assets/open-objects/tools/dump_mesh_layer.py \\
        --root var/steward-oo --scene oo-libero-ego \\
        --pose var/steward-oo/runs/hybrid/pose.json \\
        --out var/steward-oo/runs/hybrid
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

_TOOLS = Path(__file__).resolve().parent
_STEWARD_SRC = Path(__file__).resolve().parents[3] / "src"
for p in (_TOOLS, _STEWARD_SRC):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gs_compose import resolve_object_dir  # noqa: E402
from steward.glrender import free_camera  # noqa: E402
from steward.scene.extent import entity_body_ids  # noqa: E402
from steward.world.sim import HIDDEN_GROUP, WorldSim  # noqa: E402


def _hide_entities(sim: WorldSim, entity_ids: list[str]) -> list[tuple[int, int]]:
    saved: list[tuple[int, int]] = []
    body_ids: set[int] = set()
    for eid in entity_ids:
        names = sim.build.names.get(eid) if hasattr(sim.build.names, "get") else None
        if names is None:
            try:
                names = sim.build.names[eid]
            except KeyError:
                continue
        body_ids.update(entity_body_ids(sim.model, names))
    for gid in range(sim.model.ngeom):
        if int(sim.model.geom_bodyid[gid]) in body_ids:
            saved.append((gid, int(sim.model.geom_group[gid])))
            sim.model.geom_group[gid] = HIDDEN_GROUP
    return saved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("var/steward-oo"))
    ap.add_argument("--scene", default="oo-libero-ego")
    ap.add_argument("--pose", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hide-gs-props", action="store_true", default=True)
    ap.add_argument("--no-hide-gs-props", action="store_false", dest="hide_gs_props")
    args = ap.parse_args()

    pose_meta = json.loads(args.pose.read_text(encoding="utf-8"))
    width = int(pose_meta["render"]["width"])
    height = int(pose_meta["render"]["height"])
    scene_path = args.root / "scenes" / f"{args.scene}.json"
    scene = json.loads(scene_path.read_text(encoding="utf-8"))

    hide: list[str] = []
    if args.hide_gs_props:
        for e in scene["entities"]:
            asset = e.get("asset")
            aid = asset.get("id") if isinstance(asset, dict) else asset
            if aid and resolve_object_dir(str(aid)) is not None:
                hide.append(e["id"])

    sim = WorldSim(scene, speed=0.0, seed=0)
    mujoco.mj_forward(sim.model, sim.data)
    default_fovy = getattr(sim, "free_camera_fovy", None)
    if callable(default_fovy):
        default_fovy = default_fovy()
    elif default_fovy is None:
        default_fovy = float(sim.model.vis.global_.fovy)
    fovy = float(pose_meta.get("render", {}).get("fovy_deg", default_fovy))
    sim.model.vis.global_.fovy = fovy
    saved = _hide_entities(sim, hide) if hide else []
    free_spec = pose_meta.get("free_camera")
    if free_spec is None and {"lookat", "distance", "azimuth", "elevation"} <= set(pose_meta):
        free_spec = {k: pose_meta[k] for k in ("lookat", "distance", "azimuth", "elevation")}
    try:
        key = (width, height)
        if key not in sim._renderers:
            sim._renderers[key] = mujoco.Renderer(sim.model, height, width)
        renderer = sim._renderers[key]
        if free_spec is not None:
            cam = free_camera(free_spec)
            cam_label = (
                f"free lookat={list(free_spec['lookat'])} d={float(free_spec['distance']):.2f}"
            )
        else:
            cam = sim.robot_camera_name(
                pose_meta.get("robot", "w:robot-1"),
                pose_meta.get("sensor", "head_camera"),
            )
            cam_label = str(cam)
        renderer.update_scene(sim.data, camera=cam)
        if hasattr(sim, "_shade"):
            sim._shade(renderer)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render().copy().astype(np.float32)
        finally:
            renderer.disable_depth_rendering()
    finally:
        for gid, group in saved:
            sim.model.geom_group[gid] = group

    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(args.out / "mesh_layer_rgb.png")
    np.save(args.out / "mesh_layer_rgb.npy", rgb)
    np.save(args.out / "mesh_layer_depth.npy", depth)
    finite = np.isfinite(depth) & (depth > 0) & (depth < 20)
    vis = np.zeros((*depth.shape, 3), np.uint8)
    if finite.any():
        lo, hi = np.percentile(depth[finite], [5, 95])
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        vis[..., 0] = (norm * 255).astype(np.uint8)
        vis[..., 1] = (norm * 160).astype(np.uint8)
    Image.fromarray(vis).save(args.out / "mesh_layer_depth.png")
    meta = {
        "backend": "mujoco.Renderer",
        "camera": cam_label,
        "width": width,
        "height": height,
        "hidden_entities": hide,
        "depth_mean": float(depth[finite].mean()) if finite.any() else None,
    }
    (args.out / "mesh_layer.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    # Legacy filenames consumed by npu_hybrid_render.py
    Image.fromarray(rgb).save(args.out / "mesh_head_camera.png")
    np.save(args.out / "mesh_head_camera_rgb.npy", rgb)
    np.save(args.out / "mesh_head_camera_depth.npy", depth)
    print(f"wrote mesh layer hide={len(hide)} depth_mean={meta['depth_mean']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
