#!/usr/bin/env python3
"""Hybrid image: mesh RGB-D layer + NPU 3DGS props, depth-calibrated composite.

Run after ``dump_camera_pose.py`` and ``dump_mesh_layer.py`` (mesh hides GS props). Needs the
veld / Ascend NPU env (``gauss_splat``)::

    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES=0
    export PYTHONPATH="${VELD_ROOT:-/home/l00580360/veld-system-gitcode}/ora_infer:$PYTHONPATH"
    python assets/open-objects/tools/npu_hybrid_render.py \\
        --root var/steward-oo --scene oo-libero-ego \\
        --pose var/steward-oo/runs/hybrid/pose.json \\
        --mesh-dir var/steward-oo/runs/hybrid \\
        --out var/steward-oo/runs/hybrid/hybrid.png --skip-mismatched
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from gs_compose import (  # noqa: E402
    compose_placements,
    gs_placements,
    pack_splats,
    sanitize_npu_import_path,
    sh_degree_from_bands,
)


def _depth_from_means(
    xyz: np.ndarray,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    alpha: np.ndarray,
) -> np.ndarray:
    """Nearest gaussian-mean depth (m), vertically flipped like the RGB buffer."""
    w2c = np.linalg.inv(c2w.astype(np.float64))
    pts = np.concatenate([xyz.astype(np.float64), np.ones((len(xyz), 1))], 1)
    cam = (w2c @ pts.T).T
    z = cam[:, 2]
    keep = z > 1e-3
    cam, z = cam[keep], z[keep]
    u = (fx * (cam[:, 0] / z) + cx).astype(np.int32)
    v = height - 1 - (fy * (cam[:, 1] / z) + cy).astype(np.int32)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z = u[inside], v[inside], z[inside]
    depth = np.full((height, width), np.inf, np.float32)
    order = np.argsort(-z)
    depth[v[order], u[order]] = z[order].astype(np.float32)
    opaque = alpha > 0.05
    filled = np.where(np.isfinite(depth), depth, 0.0)
    mask_fin = np.isfinite(depth)
    missing = opaque & ~mask_fin
    for _ in range(6):
        if not missing.any():
            break
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            src = np.roll(np.roll(filled, dy, 0), dx, 1)
            src_m = np.roll(np.roll(mask_fin, dy, 0), dx, 1)
            take = missing & src_m & (src > 0)
            filled = np.where(take, src, filled)
            mask_fin = mask_fin | take
            missing = opaque & ~mask_fin
    return np.where(filled > 0, filled, 0.0).astype(np.float32)


def _calibrate_depth(mesh_d: np.ndarray, gs_d: np.ndarray, alpha: np.ndarray, thr: float) -> dict:
    """Fit mesh = scale * gs + bias on co-visible opaque pixels."""
    a = alpha[..., 0] if alpha.ndim == 3 else alpha
    sel = (
        (a > thr)
        & (gs_d > 0.2)
        & (gs_d < 20)
        & np.isfinite(mesh_d)
        & (mesh_d > 0.2)
        & (mesh_d < 20)
    )
    report = {"n": int(sel.sum()), "scale": 1.0, "bias": 0.0, "rmse_before": None, "rmse_after": None}
    if report["n"] < 32:
        return report
    g, m = gs_d[sel].astype(np.float64), mesh_d[sel].astype(np.float64)
    report["rmse_before"] = float(np.sqrt(np.mean((g - m) ** 2)))
    scale, bias = np.linalg.lstsq(np.stack([g, np.ones_like(g)], 1), m, rcond=None)[0]
    if not (0.5 < scale < 2.0) or abs(bias) > 2.0:
        scale, bias = 1.0, 0.0
    aligned = scale * g + bias
    report.update(
        scale=float(scale),
        bias=float(bias),
        rmse_after=float(np.sqrt(np.mean((aligned - m) ** 2))),
        mesh_mean=float(m.mean()),
        gs_mean=float(g.mean()),
    )
    return report


def _composite(mesh_rgb, mesh_depth, gs_rgb, gs_alpha, gs_depth, *, alpha_thr, depth_eps):
    """Alpha-over GS onto mesh; drop GS only when mesh is clearly in front."""
    mesh = mesh_rgb.astype(np.float32) / 255.0
    a = np.clip(gs_alpha.astype(np.float32), 0, 1)
    if a.ndim == 3:
        a = a[..., 0]
    use = a > alpha_thr
    if gs_depth is not None:
        md, gd = mesh_depth.astype(np.float32), gs_depth.astype(np.float32)
        mesh_ok = np.isfinite(md) & (md > 1e-4) & (md < 50)
        gs_ok = np.isfinite(gd) & (gd > 1e-4) & (gd < 50)
        occluded = mesh_ok & gs_ok & (md + depth_eps < gd)
        use = use & ~occluded
    w = np.where(use, np.clip(a * 1.2, 0, 1), 0.0)[..., None]
    out = mesh * (1.0 - w) + gs_rgb * w
    return (np.clip(out, 0, 1) * 255).astype(np.uint8), use.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("var/steward-oo"))
    ap.add_argument("--scene", default="oo-libero-ego")
    ap.add_argument("--pose", type=Path, required=True)
    ap.add_argument("--mesh-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--workspace-factor", type=int, default=64)
    ap.add_argument("--skip-mismatched", action="store_true")
    ap.add_argument("--alpha-thr", type=float, default=0.08)
    ap.add_argument(
        "--depth-eps",
        type=float,
        default=0.35,
        help="Metres: mesh is in front of GS only if md + eps < gd",
    )
    args = ap.parse_args()

    pose = json.loads(args.pose.read_text(encoding="utf-8"))
    rend = pose["render"]
    width, height = int(rend["width"]), int(rend["height"])
    fx, fy, cx, cy = rend["fx"], rend["fy"], rend["cx"], rend["cy"]
    c2w = np.asarray(pose["c2w"], np.float32)

    mesh_rgb = np.load(args.mesh_dir / "mesh_head_camera_rgb.npy")
    mesh_depth = np.load(args.mesh_dir / "mesh_head_camera_depth.npy")

    scene_path = args.root / "scenes" / f"{args.scene}.json"
    placements = gs_placements(
        scene_path, root=args.root.resolve(), skip_mismatched=args.skip_mismatched
    )
    if not placements:
        raise SystemExit(f"no gaussians.ply props in scene {args.scene!r}")
    points = compose_placements(placements)
    bands = points.pop("sh_bands")
    sh_degree = sh_degree_from_bands(bands)
    print(f"[gs] props={len(placements)} gaussians={points['xyz'].shape[0]}", flush=True)

    sanitize_npu_import_path()
    import torch21_compat  # noqa: F401
    import torch
    import torch_npu  # noqa: F401
    import gauss_splat

    torch.npu.set_device(int(args.device.split(":")[-1]) if ":" in args.device else 0)
    splats = pack_splats(points, args.device)
    rasterizer = gauss_splat.Rasterizer(build_mask_workspace_factor=args.workspace_factor)
    K = torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        device=args.device,
        dtype=torch.float32,
    ).unsqueeze(0)
    cam = torch.from_numpy(c2w).to(device=args.device, dtype=torch.float32).unsqueeze(0)

    t0 = time.time()
    colors, alphas, _info = rasterizer.rasterization(
        cam=(cam, K, "RGB"),
        size=(width, height),
        tile_size=32,
        active_sh_degree=sh_degree,
        splats=splats,
        camera_model="pinhole",
    )
    torch.npu.synchronize()
    dt = time.time() - t0
    col = np.flipud(colors[0].detach().float().cpu().numpy())
    alpha = np.flipud(alphas[0].detach().float().cpu().numpy())
    alpha_m = alpha[..., 0] if alpha.ndim == 3 else alpha
    gs_rgb = np.clip(col[..., :3], 0, 1)
    gs_depth = _depth_from_means(points["xyz"], c2w, fx, fy, cx, cy, width, height, alpha_m)
    calib = _calibrate_depth(mesh_depth, gs_depth, alpha_m, args.alpha_thr)
    gs_depth_aligned = (calib["scale"] * gs_depth + calib["bias"]).astype(np.float32)
    gs_depth_aligned[gs_depth <= 0] = 0
    print(
        f"[calib] n={calib['n']} scale={calib['scale']:.4f} bias={calib['bias']:.4f} "
        f"rmse {calib['rmse_before']} -> {calib['rmse_after']}",
        flush=True,
    )

    hybrid, mask = _composite(
        mesh_rgb,
        mesh_depth,
        gs_rgb,
        alpha_m,
        gs_depth_aligned,
        alpha_thr=args.alpha_thr,
        depth_eps=args.depth_eps,
    )
    a = np.clip(alpha_m, 0, 1)
    w = np.where(a > args.alpha_thr, np.clip(a * 1.2, 0, 1), 0.0)[..., None]
    alpha_over = ((mesh_rgb.astype(np.float32) / 255) * (1 - w) + gs_rgb * w)
    alpha_over = (np.clip(alpha_over, 0, 1) * 255).astype(np.uint8)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    gs_vis = gs_rgb * alpha_m[..., None] + 0.08 * (1 - alpha_m[..., None])
    Image.fromarray((np.clip(gs_vis, 0, 1) * 255).astype(np.uint8)).save(
        args.out.parent / "gs_layer.png"
    )
    Image.fromarray(hybrid).save(args.out)
    Image.fromarray(alpha_over).save(args.out.parent / "hybrid_alpha_over.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(args.out.parent / "hybrid_gs_mask.png")

    sheet = Image.new("RGB", (width * 3, height + 32), (18, 18, 18))
    sheet.paste(Image.fromarray(mesh_rgb), (0, 32))
    sheet.paste(Image.open(args.out.parent / "gs_layer.png"), (width, 32))
    sheet.paste(Image.fromarray(hybrid), (width * 2, 32))
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), "mesh (props hidden)", fill=(255, 255, 255))
    d.text((width + 8, 8), "3DGS props", fill=(255, 255, 255))
    d.text(
        (width * 2 + 8, 8),
        f"hybrid depth-calib cover={mask.mean():.3f}",
        fill=(255, 255, 255),
    )
    sheet_path = args.out.parent / "hybrid_compare.png"
    sheet.save(sheet_path)

    meta = {
        "strategy": "mesh_without_gs_props + npu_gs_props + depth_calibrated_ztest",
        "scene": args.scene,
        "props": [{"entity": p["entity"], "asset": p["asset"]} for p in placements],
        "render_ms": round(dt * 1000, 1),
        "calibration": calib,
        "alpha_thr": args.alpha_thr,
        "depth_eps": args.depth_eps,
        "gs_cover": float(mask.mean()),
        "out": str(args.out),
        "compare": str(sheet_path),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[hybrid] cover={mask.mean():.3f} -> {args.out}", flush=True)
    print(f"[hybrid] compare -> {sheet_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
