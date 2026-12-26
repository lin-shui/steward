#!/usr/bin/env python3
"""Batch-composite ``hybrid_dump/`` frames from ``run_ego_task_video.py --hybrid-dump`` into an MP4.

Expects each ``hybrid_dump/frame_XXXXX/`` to contain ``pose.json``, ``entity_poses.json``,
``mesh_head_camera_rgb.npy`` and ``mesh_head_camera_depth.npy``. Needs the veld / Ascend NPU env.

Example::

    export PYTHONPATH="${VELD_ROOT:-$HOME/veld-system-gitcode}/ora_infer:assets/open-objects/tools:$PYTHONPATH"
    python assets/open-objects/tools/npu_hybrid_video.py \\
        --dump var/steward-oo/runs/oo-libero-ego-latest/hybrid_dump \\
        --root var/steward-oo \\
        --out var/steward-oo/runs/oo-libero-ego-latest/oo-libero-ego_hybrid_operation.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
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
    pack_splats,
    placements_from_pose_dump,
    sanitize_npu_import_path,
    sh_degree_from_bands,
)
from npu_hybrid_render import _calibrate_depth, _composite, _depth_from_means  # noqa: E402


def encode_mp4(frames_dir: Path, mp4: Path, fps: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%05d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        str(mp4),
    ]
    print("[ffmpeg]", " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    (mp4.parent / "hybrid_ffmpeg.log").write_text(proc.stdout, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", type=Path, required=True, help="hybrid_dump directory")
    ap.add_argument("--root", type=Path, default=Path("var/steward-oo"))
    ap.add_argument("--out", type=Path, required=True, help="output MP4 path")
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--workspace-factor", type=int, default=64)
    ap.add_argument("--skip-mismatched", action="store_true")
    ap.add_argument("--alpha-thr", type=float, default=0.08)
    ap.add_argument("--depth-eps", type=float, default=0.35)
    ap.add_argument(
        "--alpha-over",
        action="store_true",
        help="skip depth z-test (useful when free-camera GS depth is misaligned)",
    )
    args = ap.parse_args()

    frames = sorted(args.dump.glob("frame_*"))
    frames = [d for d in frames if d.is_dir() and (d / "pose.json").is_file()]
    if not frames:
        raise SystemExit(f"no hybrid frames under {args.dump}")

    sanitize_npu_import_path()
    import torch21_compat  # noqa: F401
    import torch
    import torch_npu  # noqa: F401
    import gauss_splat

    torch.npu.set_device(int(args.device.split(":")[-1]) if ":" in args.device else 0)
    rasterizer = gauss_splat.Rasterizer(build_mask_workspace_factor=args.workspace_factor)

    out_frames = args.out.parent / f"{args.out.stem}_frames"
    out_frames.mkdir(parents=True, exist_ok=True)
    written = 0
    timings = []

    for frame_dir in frames:
        pose = json.loads((frame_dir / "pose.json").read_text(encoding="utf-8"))
        pose_rows = json.loads((frame_dir / "entity_poses.json").read_text(encoding="utf-8"))
        mesh_rgb = np.load(frame_dir / "mesh_head_camera_rgb.npy")
        mesh_depth = np.load(frame_dir / "mesh_head_camera_depth.npy")
        rend = pose["render"]
        width, height = int(rend["width"]), int(rend["height"])
        fx, fy, cx, cy = rend["fx"], rend["fy"], rend["cx"], rend["cy"]
        c2w = np.asarray(pose["c2w"], np.float32)
        label = pose.get("label") or frame_dir.name
        stamp = pose.get("t")

        placements = placements_from_pose_dump(
            pose_rows,
            root=args.root.resolve(),
            skip_mismatched=args.skip_mismatched,
        )
        if not placements:
            # No GS props this frame — keep mesh RGB with overlay.
            hybrid = mesh_rgb
            cover = 0.0
            dt = 0.0
        else:
            points = compose_placements(placements)
            bands = points.pop("sh_bands")
            sh_degree = sh_degree_from_bands(bands)
            splats = pack_splats(points, args.device)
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
            gs_depth = _depth_from_means(
                points["xyz"], c2w, fx, fy, cx, cy, width, height, alpha_m
            )
            if args.alpha_over:
                a = np.clip(alpha_m, 0, 1)
                w = np.where(a > args.alpha_thr, np.clip(a * 1.2, 0, 1), 0.0)[..., None]
                hybrid = (
                    (mesh_rgb.astype(np.float32) / 255) * (1 - w) + gs_rgb * w
                )
                hybrid = (np.clip(hybrid, 0, 1) * 255).astype(np.uint8)
                mask = (a > args.alpha_thr).astype(np.float32)
            else:
                calib = _calibrate_depth(mesh_depth, gs_depth, alpha_m, args.alpha_thr)
                gs_depth_aligned = (calib["scale"] * gs_depth + calib["bias"]).astype(
                    np.float32
                )
                gs_depth_aligned[gs_depth <= 0] = 0
                hybrid, mask = _composite(
                    mesh_rgb,
                    mesh_depth,
                    gs_rgb,
                    alpha_m,
                    gs_depth_aligned,
                    alpha_thr=args.alpha_thr,
                    depth_eps=args.depth_eps,
                )
            cover = float(mask.mean())

        img = Image.fromarray(hybrid)
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, width, 26), fill=(18, 18, 18))
        t_txt = f" t={stamp:.1f}s" if isinstance(stamp, (int, float)) else ""
        draw.text(
            (8, 5),
            f"hybrid · {label}{t_txt}  cover={cover:.3f}"[:110],
            fill=(255, 255, 255),
        )
        out_path = out_frames / f"frame_{written:05d}.png"
        img.save(out_path)
        timings.append({"frame": frame_dir.name, "ms": round(dt * 1000, 1), "cover": cover})
        print(
            f"[hybrid-video] {frame_dir.name} props={len(placements)} "
            f"{dt * 1000:.0f}ms cover={cover:.3f} -> {out_path.name}",
            flush=True,
        )
        written += 1

    encode_mp4(out_frames, args.out, args.fps)
    meta = {
        "dump": str(args.dump),
        "frames": written,
        "fps": args.fps,
        "out": str(args.out),
        "timings": timings,
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "frames": written}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
