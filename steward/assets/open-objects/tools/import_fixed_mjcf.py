#!/usr/bin/env python3
"""Import a rigid MJCF object as a ``fixed`` Steward asset (furniture).

``steward import-mjcf`` always publishes ``root=free``. Tall cabinets and fridges
fail tip validation or slide in-scene; this helper keeps the same mesh copy path
but validates and publishes ``root=fixed``.
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path

from steward.assets.generators import TEMPLATE_ID
from steward.assets.mjcf_object import MjcfImportError, _bounds, _box_inertia, _copy_files, _parse
from steward.assets.validator import validate_template
from steward.scene.schema import Entity, Link, RigidTree, exact, pose


def import_fixed_mjcf(
    source: Path,
    output: Path,
    *,
    category: str,
    mass: float,
    affordances: list[str],
    friction: float = 0.9,
    attribution: str | None = None,
    license: str | None = None,
) -> dict:
    """Convert ``source`` into ``output`` with ``root=fixed`` and return the import report."""
    source, output = source.expanduser().resolve(), output.expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".xml":
        raise MjcfImportError(f"MJCF source must be an existing .xml file: {source}")
    if not category:
        raise MjcfImportError("category must be nonempty")
    if not math.isfinite(mass) or mass <= 0:
        raise MjcfImportError("mass must be finite and positive")
    if output.exists():
        raise MjcfImportError(f"output already exists: {output}")
    parsed = _parse(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mjcf-import-", dir=output.parent) as scratch:
        work = Path(scratch) / "out"
        visuals, collisions = _copy_files(parsed, work)
        size, center = _bounds({"visual": visuals})
        collision_size, collision_center = _bounds({"collision": collisions})
        shift = [-center[0], -center[1], -(collision_center[2] - collision_size[2] / 2)]
        center[2] += shift[2]
        for geom in visuals + collisions:
            p = geom["pose"]["p"]
            geom["pose"]["p"] = [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]
        link = Link(
            id="body",
            name=category,
            geometry={"visual": visuals, "collision": collisions},
            inertial=exact({
                "mass": mass,
                "diagonal": _box_inertia(mass, size),
                "pose": pose([0.0, 0.0, center[2]]),
            }),
            affordances=[exact(a) for a in affordances],
            material=exact({"friction": friction}),
        )
        template = Entity(
            id=TEMPLATE_ID,
            role="object",
            category=exact(category),
            pose=exact(pose()),
            body=RigidTree(root=exact("fixed"), links=[link]),
        ).to_dict()
        validation = validate_template(template)
        if not validation["ok"]:
            raise MjcfImportError(f"imported object failed validation: {validation['errors']}")
        for geom in (
            template["body"]["links"][0]["geometry"]["visual"]
            + template["body"]["links"][0]["geometry"]["collision"]
        ):
            for key in ("ref", "textureFile"):
                if key in geom:
                    geom[key] = str(output / Path(geom[key]).relative_to(work))
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report = {
            "source": str(source),
            "sha256": digest,
            "category": category,
            "massKg": mass,
            "sizeMeters": [round(s, 6) for s in size],
            "root": "fixed",
            "attribution": attribution,
            "license": license,
            "validation": validation,
            "template": str(output / "template.json"),
        }
        (work / "template.json").write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        work.rename(output)
    return report
