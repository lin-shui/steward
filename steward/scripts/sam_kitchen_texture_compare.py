#!/usr/bin/env python3
"""Replace five LIBERO textured props into a kitchen tabletop and compare SAM 3.1.

Builds two scenes that share the same room/furniture/camera:
  - baseline: procedural flat-colour bowl/plate/mug/tray
  - textured: the five imported LIBERO assets

Renders one RGB view of the table, asks the remote SAM 3.1 service for the same
prompts, and reports detections / mask coverage. Also writes overlay PNGs.

The currently deployed SAM gateway returns masks only (no scores/prompt echo);
this script maps ``results[i]`` to the requested prompt order and uses mask
coverage as the comparable numeric signal.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import shutil
import uuid
import urllib.error
import urllib.request
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from steward.assets.library import AssetLibrary, instantiate
from steward.assets.validator import validate_template
from steward.authoring.service import AuthoringService, AuthoringError
from steward.glrender import close_renderer
from steward.math3d import quat_from_yaw
from steward.perception_services import check as check_service, load as load_services
from steward.scene.mjcf import build_mjcf
from steward.scene.schema import SceneState, SpatialLayers, pose

LIBERO_NAMES = [
    "libero-white-bowl",
    "libero-akita-black-bowl",
    "libero-plate",
    "libero-porcelain-mug",
    "libero-wooden-tray",
]

# Approximate procedural stand-ins sized from the LIBERO import report.
BASELINE = {
    "baseline-white-bowl": ("nesting_bowl", {
        "radius": 0.045, "height": 0.037, "mass": 0.25, "color": "white",
    }),
    "baseline-black-bowl": ("nesting_bowl", {
        "radius": 0.078, "height": 0.054, "mass": 0.28, "color": "black",
    }),
    "baseline-plate": ("plate", {"radius": 0.082, "height": 0.018, "mass": 0.35}),
    "baseline-mug": ("mug", {"color": "white"}),
    "baseline-tray": ("open_box", {
        "width": 0.30, "depth": 0.16, "height": 0.08, "mass": 0.6,
        "color": [0.55, 0.38, 0.22, 1.0],
    }),
}

FURNITURE = {
    "kitchen-room": ("building", {"width": 6.0, "depth": 5.0}),
    "dining-table": ("dining_table", {}),
    "counter": ("counter", {}),
}

# Absolute world poses on dining-table at (0.6, -0.9); tabletop z = 0.75.
PLACEMENTS = [
    ("w:bowl-white", "white-bowl", {"x": 0.30, "y": -1.10, "z": 0.75}),
    ("w:bowl-black", "black-bowl", {"x": 0.52, "y": -1.10, "z": 0.75}),
    ("w:plate-1", "plate", {"x": 0.78, "y": -1.10, "z": 0.75}),
    ("w:mug-1", "mug", {"x": 0.98, "y": -1.12, "z": 0.75}),
    ("w:tray-1", "tray", {"x": 0.60, "y": -0.78, "z": 0.75}),
]

PROMPTS = [
    "bowl",
    "plate",
    "mug",
    "cup",
    "tray",
    "wooden tray",
    "box",
    "table",
]


def json_deepcopy(obj):
    return json.loads(json.dumps(obj))


def _publish_generated(service: AuthoringService, catalog: dict[str, tuple[str, dict]]) -> None:
    for name, (generator, params) in catalog.items():
        created = service.create_asset(generator=generator, params=params)
        if not created["validation"]["ok"]:
            raise AuthoringError(f"{name}: {created['validation']['errors']}")
        service.library.publish(
            name, created["template"],
            meta={"generator": generator, "params": params},
            validation=created["validation"],
        )


def _copy_libero_assets(src_root: Path, dst: AssetLibrary) -> None:
    src = AssetLibrary(src_root / "assets")
    for name in LIBERO_NAMES:
        rec = src.get(name)
        template = json_deepcopy(rec["template"])
        link = template["body"]["links"][0]
        visual = link["geometry"]["visual"][0]
        mesh_src = Path(visual["ref"])
        work = dst.root.parent / "imported" / "libero" / name
        work.mkdir(parents=True, exist_ok=True)
        mesh_dst = work / mesh_src.name
        if mesh_src.resolve() != mesh_dst.resolve():
            shutil.copy2(mesh_src, mesh_dst)
        visual["ref"] = str(mesh_dst.resolve())
        if "textureFile" in visual:
            tex_src = Path(visual["textureFile"])
            tex_dst = work / tex_src.name
            if tex_src.resolve() != tex_dst.resolve():
                shutil.copy2(tex_src, tex_dst)
            visual["textureFile"] = str(tex_dst.resolve())
        validation = validate_template(template)
        if not validation["ok"]:
            raise AuthoringError(f"copied {name} invalid: {validation['errors']}")
        dst.publish(name, template, meta=rec.get("meta", {}), validation=validation)


def _scene_dict(name: str, asset_map: dict[str, str]) -> dict:
    entities = [
        {"id": "w:room", "asset": "kitchen-room", "at": {"x": 0.0, "y": 0.0}},
        {"id": "w:table-1", "asset": "dining-table", "at": {"x": 0.6, "y": -0.9}},
        {"id": "w:counter-1", "asset": "counter", "at": {"x": 0.0, "y": 2.18}},
    ]
    for eid, key, at in PLACEMENTS:
        entities.append({"id": eid, "asset": asset_map[key], "at": at})
    return {
        "name": name,
        "entities": entities,
        "regions": [{
            "id": "kitchen", "label": "kitchen",
            "polygon": [[-3, -2.5], [3, -2.5], [3, 2.5], [-3, 2.5]],
        }],
    }


def _compose(service: AuthoringService, spec: dict) -> SceneState:
    """Compose without the physical settle check (imported meshes sit on absolute z)."""
    scene = SceneState(mode="world", layers=SpatialLayers(regions=json_deepcopy(spec.get("regions", []))))
    for placement in spec["entities"]:
        record = service.library.get(placement["asset"], placement.get("version"))
        at = placement["at"]
        orientation = at["quat"] if "quat" in at else quat_from_yaw(at.get("yaw", 0.0))
        pose_at = pose([at["x"], at["y"], at.get("z", 0.0)], orientation)
        ent = instantiate(
            record["template"], placement["id"], pose_at,
            asset={"id": placement["asset"], "version": record["version"]},
        )
        scene.entities.append(ent)
    path = service.root / "scenes" / f"{spec['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scene.to_dict(), indent=2), encoding="utf-8")
    return scene


def _camera_over_table() -> dict:
    # Oblique three-quarter view from the near-right side of the table (not top-down),
    # so bowls/mugs keep a side silhouette for SAM.
    return {
        "name": "sam_view",
        "pos": [1.55, -2.05, 1.35],
        "target": [0.65, -0.95, 0.88],
        "fovy": 40,
    }


def render_rgb(scene: SceneState, size: tuple[int, int] = (960, 720)) -> np.ndarray:
    cam = _camera_over_table()
    # Textured appearance for both scenes so lighting matches; only mesh UV differs.
    build = build_mjcf(scene, extra_cameras=[cam], appearance="textured")
    model = build.compile()
    data = mujoco.MjData(model)
    build.apply_initial(model, data)
    renderer = mujoco.Renderer(model, size[1], size[0])
    try:
        renderer.update_scene(data, camera=cam["name"])
        return renderer.render()
    finally:
        close_renderer(renderer)


def _png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _decode_mask(data: str) -> np.ndarray:
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("L")) > 127


def segment_masks(
    base_url: str,
    png: bytes,
    prompts: list[str],
    threshold: float,
    timeout_s: float,
) -> list[tuple[str, float, np.ndarray]]:
    """POST /api/segment; tolerate the deployed masks-only reply schema.

    Results are ordered like ``prompts``. When the gateway omits scores, coverage
    (mask pixel fraction) is used as the numeric signal.
    """
    boundary = uuid.uuid4().hex
    options = json.dumps({"prompts": [{"text": p} for p in prompts], "threshold": threshold})
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"frame.png\"\r\n"
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + png + (
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n"
        f"{options}\r\n--{boundary}--\r\n"
    ).encode()
    url = base_url.rstrip("/") + "/api/segment"
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as resp:
            raw = resp.read()
            kind = resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300]
        raise RuntimeError(f"SAM HTTP {exc.code}: {detail!r}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"SAM unreachable: {exc}") from None
    if not kind.startswith("application/json"):
        raise RuntimeError(f"SAM non-JSON reply ({kind or 'no content type'})")
    reply = json.loads(raw)
    results = reply.get("results")
    if not isinstance(results, list) or len(results) != len(prompts):
        raise RuntimeError(
            f"SAM results length {0 if not isinstance(results, list) else len(results)} "
            f"!= prompts {len(prompts)}"
        )
    out: list[tuple[str, float, np.ndarray]] = []
    for prompt, entry in zip(prompts, results, strict=True):
        if not isinstance(entry, dict):
            continue
        masks = entry.get("masks") or []
        scores = entry.get("scores") or entry.get("out_probs")
        if scores is None:
            scores = [None] * len(masks)
        for score, png_b64 in zip(scores, masks, strict=True):
            mask = _decode_mask(png_b64)
            coverage = float(mask.mean())
            value = float(score) if score is not None else coverage
            out.append((prompt, value, mask))
    return out


def overlay(rgb: np.ndarray, detections: list[tuple[str, float, np.ndarray]], path: Path) -> None:
    img = Image.fromarray(rgb).convert("RGBA")
    palette = [
        (255, 64, 64, 110), (64, 160, 255, 110), (64, 220, 120, 110),
        (255, 200, 64, 110), (200, 64, 255, 110), (64, 255, 220, 110),
    ]
    draw = ImageDraw.Draw(img)
    for i, (prompt, score, mask) in enumerate(detections):
        color = palette[i % len(palette)]
        tint = Image.new("RGBA", img.size, color)
        alpha = Image.fromarray((mask.astype(np.uint8) * color[3]))
        tint.putalpha(alpha)
        img = Image.alpha_composite(img, tint)
        ys, xs = np.where(mask)
        if len(xs):
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            draw = ImageDraw.Draw(img)
            draw.rectangle([x0, y0, x1, y1], outline=color[:3] + (255,), width=2)
            draw.text((x0 + 4, max(0, y0 - 14)), f"{prompt}:{score:.3f}", fill=(255, 255, 255, 255))
    img.convert("RGB").save(path)


def summarize(detections: list[tuple[str, float, np.ndarray]], prompts: list[str]) -> dict:
    by_prompt: dict[str, list[float]] = {p: [] for p in prompts}
    coverage: dict[str, list[float]] = {p: [] for p in prompts}
    for prompt, score, mask in detections:
        by_prompt.setdefault(prompt, []).append(score)
        coverage.setdefault(prompt, []).append(float(mask.mean()))
    return {
        "n_detections": len(detections),
        "best": {p: (round(max(scores), 4) if scores else None) for p, scores in by_prompt.items()},
        "best_coverage": {
            p: (round(max(vals), 4) if vals else None) for p, vals in coverage.items()
        },
        "counts": {p: len(scores) for p, scores in by_prompt.items()},
        "found": sorted(p for p, scores in by_prompt.items() if scores),
    }


def _target_hits(summary: dict) -> dict:
    best = summary["best"]
    return {
        "bowl": best["bowl"],
        "plate": best["plate"],
        "mug_or_cup": max((best["mug"] or 0.0), (best["cup"] or 0.0)) or None,
        "tray_or_box": max(
            (best["tray"] or 0.0),
            (best["wooden tray"] or 0.0),
            (best["box"] or 0.0),
        ) or None,
        "table": best["table"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--libero-root", type=Path, required=True,
        help="Data root that already contains the five published LIBERO assets",
    )
    parser.add_argument(
        "--out-root", type=Path, required=True,
        help="Fresh Steward data root for the two kitchen scenes",
    )
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()

    if args.out_root.exists():
        shutil.rmtree(args.out_root)
    service = AuthoringService(args.out_root)
    print("publishing furniture + baseline props")
    _publish_generated(service, FURNITURE)
    _publish_generated(service, BASELINE)
    print("copying LIBERO textured assets")
    _copy_libero_assets(args.libero_root, service.library)

    baseline_map = {
        "white-bowl": "baseline-white-bowl",
        "black-bowl": "baseline-black-bowl",
        "plate": "baseline-plate",
        "mug": "baseline-mug",
        "tray": "baseline-tray",
    }
    textured_map = {
        "white-bowl": "libero-white-bowl",
        "black-bowl": "libero-akita-black-bowl",
        "plate": "libero-plate",
        "mug": "libero-porcelain-mug",
        "tray": "libero-wooden-tray",
    }
    scenes = {
        "baseline": _compose(service, _scene_dict("kitchen-baseline", baseline_map)),
        "textured": _compose(service, _scene_dict("kitchen-textured", textured_map)),
    }

    out = args.out_root / "sam-compare"
    out.mkdir(parents=True, exist_ok=True)
    services = load_services()
    sam = services["sam3"]
    health = check_service(sam)
    if not health.ok or health.url is None:
        raise SystemExit(f"SAM service unavailable: {health.detail}")
    print(f"SAM ready at {health.url}")

    report = {
        "service": health.url,
        "threshold": args.threshold,
        "camera": _camera_over_table(),
        "prompts": PROMPTS,
        "score_note": (
            "Deployed gateway returns masks only; numeric values are mask coverage "
            "when scores/out_probs are absent."
        ),
        "scenes": {},
    }
    for label, scene in scenes.items():
        print(f"rendering {label}")
        rgb = render_rgb(scene)
        Image.fromarray(rgb).save(out / f"{label}-rgb.png")
        print(f"segmenting {label}")
        detections = segment_masks(
            health.url, _png(rgb), PROMPTS, args.threshold, timeout_s=sam.timeout_s,
        )
        best_by_prompt: dict[str, tuple[str, float, np.ndarray]] = {}
        for prompt, score, mask in detections:
            cur = best_by_prompt.get(prompt)
            if cur is None or score > cur[1]:
                best_by_prompt[prompt] = (prompt, score, mask)
        overlay(rgb, list(best_by_prompt.values()), out / f"{label}-sam.png")
        summary = summarize(detections, PROMPTS)
        summary["target_hits"] = _target_hits(summary)
        report["scenes"][label] = summary
        print(json.dumps({label: summary}, indent=2))

    base = report["scenes"]["baseline"]["target_hits"]
    tex = report["scenes"]["textured"]["target_hits"]
    report["delta_best_score"] = {
        key: None if tex[key] is None and base[key] is None
        else round((tex[key] or 0.0) - (base[key] or 0.0), 4)
        for key in base
    }
    report["newly_found"] = sorted(
        k for k in base if tex[k] is not None and base[k] is None
    )
    report["lost"] = sorted(
        k for k in base if base[k] is not None and tex[k] is None
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "delta_best_score": report["delta_best_score"],
        "newly_found": report["newly_found"],
        "lost": report["lost"],
    }, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
