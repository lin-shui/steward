#!/usr/bin/env python3
"""Compare textured vs flat-color renders to prove UV textures affect pixels."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from steward.assets.library import AssetLibrary
from steward.glrender import close_renderer
from steward.scene.extent import entity_obb
from steward.scene.mjcf import build_mjcf
from steward.scene.schema import Entity, SceneState, exact, pose


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steward-root", type=Path, required=True)
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="Defaults to <steward-root>/imported/texture-ablation",
    )
    args = parser.parse_args()
    root = args.steward_root
    out_dir = args.out_dir or (root / "imported" / "texture-ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = AssetLibrary(root / "assets")
    names = sorted(json.loads((root / "assets" / "index.json").read_text())["assets"])
    rows = []
    for name in names:
        rec = lib.get(name)
        templ = copy.deepcopy(rec["template"])
        visual = templ["body"]["links"][0]["geometry"]["visual"][0]
        if "textureFile" not in visual:
            print({"name": name, "skipped": "no textureFile"})
            continue

        ent = Entity.from_dict(templ)
        ent.id = "w:asset"
        ent.pose = exact(pose())
        scene = SceneState(mode="world", entities=[ent])
        build = build_mjcf(scene)
        model = build.compile()
        data = mujoco.MjData(model)
        build.apply_initial(model, data)
        obb = entity_obb(model, data, build.names["w:asset"])
        center = np.asarray(obb.center)
        radius = max(float(np.linalg.norm(obb.size)), 0.2)
        direction = np.array([1.0, -1.2, 0.8])
        direction = direction / np.linalg.norm(direction)
        cam = {
            "name": "front",
            "pos": (center + direction * radius * 1.6).tolist(),
            "target": center.tolist(),
            "fovy": 45,
        }

        def render(template: dict) -> np.ndarray:
            entity = Entity.from_dict(template)
            entity.id = "w:asset"
            entity.pose = exact(pose())
            built = build_mjcf(SceneState(mode="world", entities=[entity]), extra_cameras=[cam])
            mdl = built.compile()
            dat = mujoco.MjData(mdl)
            built.apply_initial(mdl, dat)
            renderer = mujoco.Renderer(mdl, 360, 480)
            try:
                renderer.update_scene(dat, camera="front")
                return renderer.render()
            finally:
                close_renderer(renderer)

        textured = render(templ)
        flat_template = copy.deepcopy(templ)
        flat_template["body"]["links"][0]["geometry"]["visual"][0].pop("textureFile")
        flat = render(flat_template)
        diff = np.abs(textured.astype(np.int16) - flat.astype(np.int16)).mean()
        Image.fromarray(textured).save(out_dir / f"{name}-textured.png")
        Image.fromarray(flat).save(out_dir / f"{name}-flat.png")
        Image.fromarray(
            np.clip(np.abs(textured.astype(np.int16) - flat.astype(np.int16)) * 3, 0, 255).astype(np.uint8)
        ).save(out_dir / f"{name}-diffx3.png")
        row = {
            "name": name,
            "mean_abs_diff": round(float(diff), 3),
            "textured_std": round(float(textured.std()), 3),
            "flat_std": round(float(flat.std()), 3),
        }
        rows.append(row)
        print(row)

    (out_dir / "ablation.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {out_dir / 'ablation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
