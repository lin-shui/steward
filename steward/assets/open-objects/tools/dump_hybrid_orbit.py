#!/usr/bin/env python3
"""Dump a short free-camera orbit hybrid_dump/ for a composed task scene (no Ego).

Useful when an Ego run is unavailable: still produces frames for ``npu_hybrid_video.py``.

Example::

    PYTHONPATH=src MUJOCO_GL=egl python assets/open-objects/tools/dump_hybrid_orbit.py \\
        --root var/steward-oo --scene oo-libero-ego \\
        --out var/steward-oo/runs/hybrid-orbit-oo-libero-ego
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from mujoco import MjvCamera
from PIL import Image

_TOOLS = Path(__file__).resolve().parent
_STEWARD_SRC = Path(__file__).resolve().parents[3] / "src"
for _p in (_TOOLS, _STEWARD_SRC):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gs_compose import free_camera_intrinsics, resolve_object_dir  # noqa: E402
from steward.scene.extent import entity_body_ids  # noqa: E402
from steward.world.sim import HIDDEN_GROUP, WorldSim  # noqa: E402

WIDTH, HEIGHT = 640, 360


def _c2w_from_mjv_camera(cam) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build gauss_splat c2w from MuJoCo ``mjvScene.camera`` (pos / forward / up)."""
    eye = np.asarray(cam.pos, np.float64)
    forward = np.asarray(cam.forward, np.float64)
    up = np.asarray(cam.up, np.float64)
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    up /= max(float(np.linalg.norm(up)), 1e-8)
    right = np.cross(up, forward)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(forward, right)
    up /= max(float(np.linalg.norm(up)), 1e-8)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, up, forward, eye
    return c2w, eye, forward, up, right


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("var/steward-oo"))
    ap.add_argument("--scene", default="oo-libero-ego")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--lookat", type=float, nargs=3, default=[0.2, 0.3, 0.9])
    ap.add_argument("--distance", type=float, default=6.8)
    ap.add_argument("--elevation", type=float, default=-38.0)
    ap.add_argument("--azimuth0", type=float, default=120.0)
    ap.add_argument("--azimuth1", type=float, default=160.0)
    args = ap.parse_args()

    scene_path = args.root / "scenes" / f"{args.scene}.json"
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    gs_ids = []
    asset_by = {}
    for e in scene.get("entities") or []:
        eid = e.get("id")
        asset = e.get("asset")
        aid = asset.get("id") if isinstance(asset, dict) else asset
        if not eid or not aid:
            continue
        asset_by[str(eid)] = str(aid)
        if resolve_object_dir(str(aid)) is not None:
            gs_ids.append(str(eid))

    sim = WorldSim(scene, speed=0.0, seed=0, appearance="textured")
    mujoco.mj_forward(sim.model, sim.data)
    fovy = float(getattr(sim, "free_camera_fovy", None) or sim.model.vis.global_.fovy)
    if callable(fovy):
        fovy = float(fovy())
    sim.model.vis.global_.fovy = fovy

    body_ids: set[int] = set()
    for eid in gs_ids:
        try:
            names = sim.build.names[eid]
        except KeyError:
            continue
        body_ids.update(entity_body_ids(sim.model, names))

    dump = args.out / "hybrid_dump"
    dump.mkdir(parents=True, exist_ok=True)
    az_list = np.linspace(args.azimuth0, args.azimuth1, args.frames)

    for i, az in enumerate(az_list):
        cam = MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = args.lookat
        cam.distance = args.distance
        cam.azimuth = float(az)
        cam.elevation = args.elevation

        saved = []
        for gid in range(sim.model.ngeom):
            if int(sim.model.geom_bodyid[gid]) in body_ids:
                saved.append((gid, int(sim.model.geom_group[gid])))
                sim.model.geom_group[gid] = HIDDEN_GROUP
        r = mujoco.Renderer(sim.model, HEIGHT, WIDTH)
        try:
            r.update_scene(sim.data, camera=cam)
            # Read the exact free-camera pose MuJoCo used for this frame.
            c2w, eye, forward, up, right = _c2w_from_mjv_camera(r.scene.camera[0])
            mesh_rgb = r.render().copy()
            r.enable_depth_rendering()
            try:
                mesh_depth = r.render().copy().astype(np.float32)
            finally:
                r.disable_depth_rendering()
        finally:
            r.close()
            for gid, group in saved:
                sim.model.geom_group[gid] = group

        entity_poses = []
        for eid, asset in asset_by.items():
            try:
                pose = sim._entity_pose(eid)
            except Exception:
                continue
            entity_poses.append(
                {"entity": eid, "asset": asset, "p": pose["p"], "q": pose["q"]}
            )
        frame_dir = dump / f"frame_{i:05d}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        pose_payload = {
            "free_camera": {
                "lookat": list(args.lookat),
                "distance": args.distance,
                "azimuth": float(az),
                "elevation": args.elevation,
            },
            "render": free_camera_intrinsics(fovy, WIDTH, HEIGHT),
            "c2w": c2w.tolist(),
            "eye": eye.astype(float).tolist(),
            "forward": np.asarray(forward, float).tolist(),
            "up": np.asarray(up, float).tolist(),
            "right": np.asarray(right, float).tolist(),
            "label": f"orbit az={az:.0f}",
            "t": float(i),
        }
        (frame_dir / "pose.json").write_text(json.dumps(pose_payload, indent=2) + "\n")
        (frame_dir / "entity_poses.json").write_text(
            json.dumps(entity_poses, indent=2) + "\n"
        )
        np.save(frame_dir / "mesh_head_camera_rgb.npy", mesh_rgb)
        np.save(frame_dir / "mesh_head_camera_depth.npy", mesh_depth)
        Image.fromarray(mesh_rgb).save(frame_dir / "mesh_layer_rgb.png")
        print(f"[orbit] {frame_dir.name} az={az:.1f} gs={len(gs_ids)}", flush=True)

    print(json.dumps({"out": str(dump), "frames": args.frames, "gs": gs_ids}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
