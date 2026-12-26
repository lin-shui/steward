#!/usr/bin/env python3
"""Dump a Steward camera pose (robot head_camera or free-camera) for offline NPU GS / hybrid.

Example::

    PYTHONPATH=src MUJOCO_GL=egl python assets/open-objects/tools/dump_camera_pose.py \\
        --root var/steward-oo --scene oo-libero-ego --out var/steward-oo/runs/hybrid/pose.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

_STEWARD_SRC = Path(__file__).resolve().parents[3] / "src"
if _STEWARD_SRC.is_dir() and str(_STEWARD_SRC) not in sys.path:
    sys.path.insert(0, str(_STEWARD_SRC))

from steward.world.sim import WorldSim  # noqa: E402


def _intrinsics(fovy_deg: float, width: int, height: int) -> dict:
    fy = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return {
        "width": width,
        "height": height,
        "fx": float(fy),
        "fy": float(fy),
        "cx": width * 0.5,
        "cy": height * 0.5,
        "fovy_deg": float(fovy_deg),
    }


def _c2w_from_mujoco(xpos: np.ndarray, xmat: np.ndarray) -> np.ndarray:
    # MuJoCo camera: +X right, +Y up, looks along -Z.
    right, up, back = xmat[:, 0], xmat[:, 1], xmat[:, 2]
    forward = -back
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, up, forward, xpos
    return c2w, forward, up, right


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("var/steward-oo"))
    ap.add_argument("--scene", default="oo-libero-ego", help="scene name under root/scenes/")
    ap.add_argument("--robot", default="w:robot-1")
    ap.add_argument("--sensor", default="head_camera")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument(
        "--free-camera",
        type=Path,
        default=None,
        help="optional JSON with lookat/distance/azimuth/elevation (overrides robot camera)",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    scene_path = args.root / "scenes" / f"{args.scene}.json"
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    sim = WorldSim(scene, speed=0.0, seed=0)
    mujoco.mj_forward(sim.model, sim.data)

    payload: dict
    if args.free_camera is not None:
        free = json.loads(args.free_camera.read_text(encoding="utf-8"))
        free_spec = free.get("free_camera", free)
        fovy = float(free.get("render", {}).get("fovy_deg", getattr(sim, "free_camera_fovy", 45.0) or 45.0))
        if callable(fovy):
            fovy = float(fovy())
        # Prefer an already-baked c2w when the free-camera JSON includes one.
        if "c2w" in free:
            c2w = np.asarray(free["c2w"], np.float32)
            xpos = c2w[:3, 3]
            forward, up, right = c2w[:3, 2], c2w[:3, 1], c2w[:3, 0]
        else:
            from steward.glrender import free_camera

            cam = free_camera(free_spec)
            # Approximate c2w from free-camera lookat parameters for GS.
            lookat = np.asarray(free_spec["lookat"], np.float64)
            dist = float(free_spec["distance"])
            az = np.deg2rad(float(free_spec["azimuth"]))
            el = np.deg2rad(float(free_spec["elevation"]))
            forward = np.array(
                [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], np.float64
            )
            xpos = lookat - forward * dist
            world_up = np.array([0.0, 0.0, 1.0], np.float64)
            right = np.cross(forward, world_up)
            right /= max(float(np.linalg.norm(right)), 1e-8)
            up = np.cross(right, forward)
            up /= max(float(np.linalg.norm(up)), 1e-8)
            c2w = np.eye(4, dtype=np.float32)
            c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, up, forward, xpos
            del cam
        rend = free.get("render") or _intrinsics(fovy, args.width, args.height)
        payload = {
            "scene": args.scene,
            "free_camera": free_spec,
            "render": rend,
            "c2w": c2w.tolist(),
            "eye": xpos.astype(float).tolist(),
            "forward": np.asarray(forward, float).tolist(),
            "up": np.asarray(up, float).tolist(),
            "right": np.asarray(right, float).tolist(),
        }
    else:
        pose, sensor = sim.camera_pose(args.robot, args.sensor)
        cam_name = sim.robot_camera_name(args.robot, args.sensor)
        cid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        xpos = np.asarray(sim.data.cam_xpos[cid], dtype=np.float64)
        xmat = np.asarray(sim.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
        c2w, forward, up, right = _c2w_from_mujoco(xpos, xmat)
        fovy = float(sensor["intrinsics"]["fovy"])
        payload = {
            "scene": args.scene,
            "robot": args.robot,
            "sensor": args.sensor,
            "mujoco_camera": cam_name,
            "mount_pose": pose,
            "intrinsics_native": sensor["intrinsics"],
            "render": _intrinsics(fovy, args.width, args.height),
            "c2w": c2w.tolist(),
            "eye": xpos.tolist(),
            "forward": forward.tolist(),
            "up": up.tolist(),
            "right": right.tolist(),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
