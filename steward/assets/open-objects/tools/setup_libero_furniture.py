#!/usr/bin/env python3
"""Scale and import LIBERO kitchen furniture as fixed Steward assets.

Component XMLs under ``libero/scenes/{fridge,kitchen_background,...}`` use mesh
scales that differ from the arena embeds (often ``1.0`` or ``0.001`` vs arena
``0.01``). This tool rewrites scales to arena size, imports with ``root=fixed``,
and publishes into a Steward data root.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Allow ``python tools/setup_libero_furniture.py`` from a source tree.
_STEWARD_SRC = Path(__file__).resolve().parents[3] / "src"
if _STEWARD_SRC.is_dir() and str(_STEWARD_SRC) not in sys.path:
    sys.path.insert(0, str(_STEWARD_SRC))

from steward.assets.mjcf_object import MjcfImportError  # noqa: E402
from steward.authoring.service import AuthoringService  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "import_fixed_mjcf", Path(__file__).with_name("import_fixed_mjcf.py")
)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
import_fixed_mjcf = _mod.import_fixed_mjcf

OO = Path(__file__).resolve().parents[1]
# Tracked copies under libero/furniture/; full arena trees may live under libero/scenes/.
FURNITURE_ROOTS = (OO / "libero" / "furniture", OO / "libero" / "scenes")
LIB = "LIBERO-assets, CC-BY-4.0"

# Arena embeds use scale 0.01; component XMLs disagree.
FURNITURE = [
    {
        "name": "libero-fridge",
        "rel": Path("fridge") / "fridge.xml",
        "mesh_scale": 0.01,
        "category": "cabinet",
        "mass": 80.0,
        "affordances": ["support-surface", "container"],
    },
    {
        "name": "libero-kitchen-cabinets",
        "rel": Path("kitchen_background") / "kitchen_background.xml",
        "mesh_scale": 0.01,
        "category": "cabinet",
        "mass": 120.0,
        "affordances": ["support-surface", "container"],
    },
    {
        "name": "libero-stove",
        "rel": Path("kitchen_background_stove") / "kitchen_background_stove.xml",
        "mesh_scale": 0.01,
        "category": "counter",
        "mass": 40.0,
        "affordances": ["support-surface"],
    },
]


def _resolve_src(rel: Path) -> Path:
    for root in FURNITURE_ROOTS:
        cand = root / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(rel)


def write_scaled_xml(src: Path, out: Path, mesh_scale: float) -> Path:
    """Rewrite mesh scales and absolutize asset file paths for the importer."""
    tree = ET.parse(src)
    root = tree.getroot()
    for mesh in root.findall("./asset/mesh"):
        mesh.set("scale", f"{mesh_scale} {mesh_scale} {mesh_scale}")
    src_dir = src.parent
    for el in root.findall("./asset/*"):
        if "file" in el.attrib and not Path(el.attrib["file"]).is_absolute():
            el.set("file", str((src_dir / el.attrib["file"]).resolve()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return out


def ensure_furniture(service: AuthoringService, *, force: bool = False) -> list[dict]:
    results = []
    scaled_dir = Path(service.root) / "scaled-libero"
    for item in FURNITURE:
        name = item["name"]
        try:
            service.library.get(name)
            if not force:
                print(f"[skip] asset {name} already published", flush=True)
                results.append({"name": name, "skipped": True})
                continue
        except KeyError:
            pass
        try:
            src = _resolve_src(item["rel"])
        except FileNotFoundError:
            raise SystemExit(
                f"missing LIBERO furniture {item['rel']}; expected under "
                f"libero/furniture/ or libero/scenes/ (see assets/open-objects/README.md)"
            ) from None
        scaled = write_scaled_xml(src, scaled_dir / f"{name}.xml", item["mesh_scale"])
        out_dir = Path(service.root) / "imports" / name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        report = import_fixed_mjcf(
            scaled,
            out_dir,
            category=item["category"],
            mass=item["mass"],
            affordances=item["affordances"],
            attribution=LIB,
            license="CC-BY-4.0",
        )
        template = json.loads(Path(report["template"]).read_text(encoding="utf-8"))
        published = service.publish_asset(
            name,
            template,
            meta={
                "importer": "setup_libero_furniture",
                "source": report["source"],
                "sha256": report["sha256"],
                "attribution": LIB,
                "license": "CC-BY-4.0",
                "root": "fixed",
                "meshScale": item["mesh_scale"],
            },
        )
        print(
            json.dumps(
                {"imported": name, "size": report["sizeMeters"], "version": published["version"]},
                ensure_ascii=False,
            ),
            flush=True,
        )
        results.append({"name": name, "size": report["sizeMeters"], "version": published["version"]})
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("var/steward-oo"),
        help="Steward data root (default: var/steward-oo)",
    )
    ap.add_argument("--force", action="store_true", help="re-import even if the asset name exists")
    args = ap.parse_args()
    service = AuthoringService(args.root.resolve())
    results = ensure_furniture(service, force=args.force)
    print(json.dumps({"root": str(args.root), "furniture": results}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MjcfImportError as exc:
        raise SystemExit(f"setup_libero_furniture: {exc}") from exc
