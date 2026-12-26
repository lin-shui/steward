#!/usr/bin/env python3
"""Render every resolvable open-objects ``gaussians.ply`` in a Steward scene on NPU (GS-only).

Useful to verify splat placement before hybrid compositing. Needs the veld / Ascend env::

    export PYTHONPATH="${VELD_ROOT:-/home/l00580360/veld-system-gitcode}/ora_infer:$PYTHONPATH"
    python assets/open-objects/tools/npu_scene_render.py \\
        --root var/steward-oo --scene oo-libero-ego --out var/steward-oo/runs/gs-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from gs_compose import (  # noqa: E402
    compose_placements,
    gs_placements,
    look_at_c2w,
    pack_splats,
    sanitize_npu_import_path,
    sh_degree_from_bands,
)


def _fit_cluster_eye(
    pts: np.ndarray,
    direction: np.ndarray,
    *,
    fx: float,
    fy: float,
    width: int,
    height: int,
    pad_xy: float = 0.08,
    pad_z: float = 0.14,
    margin: float = 1.02,
    look_z: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(pts, np.float32)
    target = pts.mean(axis=0).astype(np.float32)
    target[2] = float(pts[:, 2].mean()) + look_z
    lo = pts.min(axis=0) - np.array([pad_xy, pad_xy, 0.02], np.float32)
    hi = pts.max(axis=0) + np.array([pad_xy, pad_xy, pad_z], np.float32)
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        np.float32,
    )
    direction = np.asarray(direction, np.float32)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-8)
    forward = -direction
    world_up = np.array([0.0, 0.0, 1.0], np.float32)
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.cross(forward, np.array([1.0, 0.0, 0.0], np.float32))
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    cam_up = np.cross(right, forward)
    cam_up = cam_up / max(float(np.linalg.norm(cam_up)), 1e-8)
    half_w = 0.5 * float(width) / margin
    half_h = 0.5 * float(height) / margin
    dist = 0.35
    for corner in corners:
        rel = corner - target
        depth_off = float(rel @ forward)
        rx = abs(float(rel @ right))
        ry = abs(float(rel @ cam_up))
        dist = max(dist, (rx * fx) / half_w - depth_off, (ry * fy) / half_h - depth_off)
    eye = (target + direction * dist).astype(np.float32)
    return eye, target


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("var/steward-oo"))
    ap.add_argument("--scene", default="oo-libero-ego")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--max-per-object", type=int, default=0)
    ap.add_argument("--workspace-factor", type=int, default=64)
    ap.add_argument("--skip-mismatched", action="store_true")
    ap.add_argument("--focal-scale", type=float, default=0.72)
    args = ap.parse_args()

    scene_path = args.root / "scenes" / f"{args.scene}.json"
    placements = gs_placements(
        scene_path, root=args.root.resolve(), skip_mismatched=args.skip_mismatched
    )
    if not placements:
        raise SystemExit(f"no gaussians.ply props in scene {args.scene!r}")
    points = compose_placements(placements, max_per_object=args.max_per_object)
    bands = points.pop("sh_bands")
    sh_degree = sh_degree_from_bands(bands)
    xyz = points["xyz"]
    print(
        f"[scene] gaussians={xyz.shape[0]} objects={len(placements)} "
        f"bbox={xyz.min(0).round(3).tolist()} .. {xyz.max(0).round(3).tolist()}",
        flush=True,
    )

    sanitize_npu_import_path()
    import torch21_compat  # noqa: F401
    import torch
    import torch_npu  # noqa: F401
    import gauss_splat
    from PIL import Image, ImageDraw

    torch.npu.set_device(int(args.device.split(":")[-1]) if ":" in args.device else 0)
    splats = pack_splats(points, args.device)
    rasterizer = gauss_splat.Rasterizer(build_mask_workspace_factor=args.workspace_factor)
    fx = fy = args.focal_scale * args.width
    K = torch.tensor(
        [[fx, 0.0, args.width * 0.5], [0.0, fy, args.height * 0.5], [0.0, 0.0, 1.0]],
        device=args.device,
        dtype=torch.float32,
    ).unsqueeze(0)
    up = np.array([0.0, 0.0, 1.0], np.float32)
    all_pts = np.stack([p["p"] for p in placements], axis=0)
    views = [
        ("overview", *_fit_cluster_eye(
            all_pts, np.array([-0.55, -0.85, 0.70], np.float32),
            fx=fx, fy=fy, width=args.width, height=args.height,
            pad_xy=0.12, pad_z=0.22,
        )),
        ("side", *_fit_cluster_eye(
            all_pts, np.array([0.85, -0.35, 0.55], np.float32),
            fx=fx, fy=fy, width=args.width, height=args.height,
        )),
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    written, timings = [], {}
    for name, eye, target in views:
        c2w = look_at_c2w(eye, target, up)
        cam = torch.from_numpy(c2w).to(device=args.device, dtype=torch.float32).unsqueeze(0)
        t0 = time.time()
        colors, alphas, _ = rasterizer.rasterization(
            cam=(cam, K, "RGB"),
            size=(args.width, args.height),
            tile_size=32,
            active_sh_degree=sh_degree,
            splats=splats,
            camera_model="pinhole",
        )
        torch.npu.synchronize()
        dt = time.time() - t0
        rgb = np.clip(colors[0].detach().float().cpu().numpy(), 0.0, 1.0)
        alpha = alphas[0].detach().float().cpu().numpy()
        if alpha.ndim == 3:
            alpha = alpha[..., 0]
        bg = np.full_like(rgb, 0.10)
        comp = np.flipud(rgb * alpha[..., None] + bg * (1.0 - alpha[..., None]))
        im = Image.fromarray((comp * 255.0).astype(np.uint8), "RGB")
        draw = ImageDraw.Draw(im)
        draw.text(
            (12, 10),
            f"{args.scene}  {name}  n={xyz.shape[0]}  {dt * 1000:.0f}ms",
            fill=(255, 255, 255),
        )
        path = args.out / f"scene_{name}.png"
        im.save(path)
        written.append(str(path))
        timings[name] = round(dt * 1000, 1)
        print(f"[render] {name}: {dt * 1000:.1f}ms -> {path}", flush=True)

    (args.out / "scene_summary.json").write_text(
        json.dumps(
            {
                "scene": args.scene,
                "n_gaussians": int(xyz.shape[0]),
                "objects": len(placements),
                "placements": [
                    {"entity": p["entity"], "asset": p["asset"], "p": p["p"].tolist()}
                    for p in placements
                ],
                "sh_degree": sh_degree,
                "render_ms": timings,
                "renders": written,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
