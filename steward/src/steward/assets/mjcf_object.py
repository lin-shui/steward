"""Import one rigid object from a MuJoCo MJCF file into a Steward asset template.

The supported input is the object layout of LIBERO and RoboCasa: a single object made of mesh
visual geoms (``contype="0" conaffinity="0"``, optionally with a 2D UV texture through their
material) and a collision decomposition of box or mesh geoms. Default classes, ``childclass``,
compiler asset directories and body translations are resolved. Joints other than a free joint,
rotated bodies, alternative orientations (``euler``, ``axisangle``, ...) and other geom types are
rejected rather than approximated.

Visual and collision geoms keep their source poses and mesh scales. The template origin lies
under the centre of the visual bounds, at the height of the lowest collision point, so the object
rests on the floor at its origin. Mass is supplied by the caller; inertia is that of a
uniform box over the visual bounds. Source contact parameters are replaced by one Steward friction.
Output is staged and validated before it appears; existing output directories are refused. Mesh
and texture references use the absolute output directory, so it must stay where it was written.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
from PIL import Image

from steward.assets.generators import TEMPLATE_ID
from steward.assets.validator import validate_template
from steward.scene.extent import entity_obb
from steward.scene.mjcf import build_mjcf
from steward.scene.schema import Entity, Link, RigidTree, SceneState, exact, pose, primitive

_ORIENTATIONS = ("euler", "axisangle", "xyaxes", "zaxis", "fromto")
_JOINTS = ("joint", "slide", "hinge", "ball")
_DEFAULT_RGBA = [0.7, 0.7, 0.7, 1.0]


class MjcfImportError(ValueError):
    """An unsupported or incomplete source; no output directory is published."""


def import_mjcf_object(source: Path, output: Path, *, category: str, mass: float,
                       affordances: list[str], friction: float = 0.9,
                       attribution: str | None = None, license: str | None = None) -> dict:
    """Convert ``source`` into ``output`` and return the import report.

    ``output`` receives ``template.json``, ``report.json`` and copies of every referenced mesh
    and texture. The template is validated (schema, compile, settling on a floor) before the
    directory is published. ``attribution`` and ``license`` are recorded in the report verbatim.
    """
    source, output = source.expanduser().resolve(), output.expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".xml":
        raise MjcfImportError(f"MJCF source must be an existing .xml file: {source}")
    if not category:
        raise MjcfImportError("category must be nonempty")
    if not math.isfinite(mass) or mass <= 0:
        raise MjcfImportError("mass must be finite and positive")
    if not math.isfinite(friction) or friction <= 0:
        raise MjcfImportError("friction must be finite and positive")
    if output.exists():
        raise MjcfImportError(f"output already exists: {output}; choose a new directory")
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
        link = Link(id="body", name=category, geometry={"visual": visuals, "collision": collisions},
                    inertial=exact({"mass": mass, "diagonal": _box_inertia(mass, size),
                                    "pose": pose([0.0, 0.0, center[2]])}),
                    affordances=[exact(a) for a in affordances], material=exact({"friction": friction}))
        template = Entity(id=TEMPLATE_ID, role="object", category=exact(category), pose=exact(pose()),
                          body=RigidTree(root=exact("free"), links=[link])).to_dict()
        validation = validate_template(template)
        if not validation["ok"]:
            raise MjcfImportError(f"imported object failed validation: {validation['errors']}")
        for geom in template["body"]["links"][0]["geometry"]["visual"] + \
                template["body"]["links"][0]["geometry"]["collision"]:
            for key in ("ref", "textureFile"):
                if key in geom:
                    geom[key] = str(output / Path(geom[key]).relative_to(work))
        kinds = sorted({"mesh" if g["kind"] == "mesh" else g["shape"] for g in collisions})
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report = {
            "source": str(source), "sha256": digest, "category": category, "massKg": mass,
            "sizeMeters": [round(s, 6) for s in size], "visuals": len(visuals),
            "textures": sum("textureFile" in g for g in visuals),
            "collisions": len(collisions), "collisionKinds": kinds,
            "attribution": attribution, "license": license, "validation": validation,
            "template": str(output / "template.json"),
            "limitations": [
                "Inertia is a uniform solid box over the visual bounds with the given mass.",
                f"Source contact parameters are replaced by friction {friction}.",
            ],
        }
        (work / "template.json").write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        work.rename(output)
    return report


def _floats(text: str | None, n: int, default: list[float], where: str) -> list[float]:
    if text is None:
        return list(default)
    try:
        values = [float(x) for x in text.split()]
    except ValueError:
        raise MjcfImportError(f"{where}: {text!r} is not a list of numbers") from None
    if len(values) != n or not all(math.isfinite(v) for v in values):
        raise MjcfImportError(f"{where}: expected {n} finite numbers, got {text!r}")
    return values


def _defaults(root: ET.Element) -> dict[str, dict[str, str]]:
    """Geom attributes of every default class, with inheritance applied."""
    classes: dict[str, dict[str, str]] = {}

    def visit(element: ET.Element, inherited: dict[str, str]) -> None:
        attrs = dict(inherited)
        geom = element.find("geom")
        if geom is not None:
            attrs.update(geom.attrib)
        classes[element.get("class", "main")] = attrs
        for child in element.findall("default"):
            visit(child, attrs)

    for top in root.findall("default"):
        visit(top, {})
    return classes


def _parse(source: Path) -> dict:
    """Resolve the source into visual and collision geoms with absolute file paths."""
    try:
        root = ET.parse(source).getroot()
    except ET.ParseError as exc:
        raise MjcfImportError(f"{source}: not well-formed XML: {exc}") from None
    if root.tag != "mujoco":
        raise MjcfImportError(f"{source}: root element is <{root.tag}>, not <mujoco>")
    base = source.parent
    compiler = root.find("compiler")
    dirs = {"mesh": base, "texture": base}
    if compiler is not None:
        assetdir = compiler.get("assetdir")
        for kind in dirs:
            sub = compiler.get(f"{kind}dir", assetdir)
            if sub:
                dirs[kind] = base / sub
    meshes: dict[str, dict] = {}
    textures: dict[str, Path] = {}
    materials: dict[str, dict] = {}
    for asset in root.findall("asset"):
        for mesh in asset.findall("mesh"):
            if not mesh.get("file"):
                raise MjcfImportError(f"{source}: mesh {mesh.get('name')!r} has no file")
            if mesh.get("refpos") or mesh.get("refquat"):
                raise MjcfImportError(f"{source}: mesh refpos/refquat is not supported")
            name = mesh.get("name") or Path(mesh.get("file")).stem
            meshes[name] = {"file": dirs["mesh"] / mesh.get("file"),
                            "scale": _floats(mesh.get("scale"), 3, [1.0, 1.0, 1.0], f"mesh {name} scale")}
        for texture in asset.findall("texture"):
            if texture.get("file") and texture.get("type", "cube") == "2d":
                name = texture.get("name") or Path(texture.get("file")).stem
                textures[name] = dirs["texture"] / texture.get("file")
        for material in asset.findall("material"):
            materials[material.get("name", "")] = {
                "texture": textures.get(material.get("texture", "")),
                "rgba": _floats(material.get("rgba"), 4, [1.0, 1.0, 1.0, 1.0], f"material {material.get('name')} rgba"),
            }
    classes = _defaults(root)
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise MjcfImportError(f"{source}: missing <worldbody>")
    visuals: list[dict] = []
    collisions: list[dict] = []

    def visit(body: ET.Element, offset: list[float], childclass: str) -> None:
        where = f"{source}: body {body.get('name', '<unnamed>')!r}"
        if any(k in body.attrib for k in _ORIENTATIONS) or \
                _floats(body.get("quat"), 4, [1.0, 0.0, 0.0, 0.0], f"{where} quat") != [1.0, 0.0, 0.0, 0.0]:
            raise MjcfImportError(f"{where}: rotated bodies are not supported")
        if any(j.get("type", "hinge") != "free" if tag == "joint" else True
               for tag in _JOINTS for j in body.findall(tag)):
            raise MjcfImportError(f"{where}: only a free joint is supported; this is not one rigid object")
        p = _floats(body.get("pos"), 3, [0.0, 0.0, 0.0], f"{where} pos") if body is not worldbody else [0.0] * 3
        at = [offset[i] + p[i] for i in range(3)]
        cls = body.get("childclass", childclass)
        for geom in body.findall("geom"):
            _geom(geom, at, cls)
        for child in body.findall("body"):
            visit(child, at, cls)

    def _geom(element: ET.Element, offset: list[float], childclass: str) -> None:
        cls = element.get("class", childclass)
        if cls not in classes and cls != "main":
            raise MjcfImportError(f"{source}: unknown default class {cls!r}")
        attrs = classes.get(cls, {}) | element.attrib
        where = f"{source}: geom {attrs.get('name') or attrs.get('mesh') or '<unnamed>'!r}"
        if any(k in attrs for k in _ORIENTATIONS):
            raise MjcfImportError(f"{where}: only quat orientations are supported")
        p = _floats(attrs.get("pos"), 3, [0.0, 0.0, 0.0], f"{where} pos")
        q = _floats(attrs.get("quat"), 4, [1.0, 0.0, 0.0, 0.0], f"{where} quat")
        at = pose([offset[i] + p[i] for i in range(3)], q)
        kind = attrs.get("type", "sphere")
        visual = attrs.get("contype", "1") == "0" and attrs.get("conaffinity", "1") == "0"
        if kind == "mesh":
            mesh = meshes.get(attrs.get("mesh", ""))
            if mesh is None:
                raise MjcfImportError(f"{where}: unknown mesh {attrs.get('mesh')!r}")
            geom = {"kind": "mesh", "file": mesh["file"], "scale": mesh["scale"], "pose": at}
        elif kind == "box" and not visual:
            half = _floats(attrs.get("size"), 3, [0.0, 0.0, 0.0], f"{where} size")
            if min(half) <= 0:
                raise MjcfImportError(f"{where}: box needs three positive half-sizes")
            geom = {"kind": "box", "size": [2 * h for h in half], "pose": at}
        else:
            raise MjcfImportError(f"{where}: {'visual' if visual else 'collision'} {kind} geoms are not supported")
        if visual:
            material = materials.get(attrs.get("material", ""))
            geom["texture"] = material["texture"] if material else None
            geom["rgba"] = material["rgba"] if material else _floats(attrs.get("rgba"), 4, _DEFAULT_RGBA, f"{where} rgba")
            visuals.append(geom)
        else:
            collisions.append(geom)

    visit(worldbody, [0.0, 0.0, 0.0], "main")
    if not visuals:
        raise MjcfImportError(f"{source}: no visual mesh geoms (contype=0 conaffinity=0)")
    if not collisions:
        raise MjcfImportError(f"{source}: no collision geoms")
    for geom in visuals + collisions:
        for key in ("file", "texture"):
            if geom.get(key) is not None and not geom[key].is_file():
                raise MjcfImportError(f"{source}: missing {key} {geom[key]}")
    return {"visuals": visuals, "collisions": collisions}


def _copy_files(parsed: dict, work: Path) -> tuple[list[dict], list[dict]]:
    """Copy referenced files into ``work`` and return Steward visual and collision geometry."""
    copied: dict[Path, Path] = {}

    def copy(src: Path, folder: str) -> str:
        if src not in copied:
            dst = work / folder / f"{len(copied):03d}-{src.name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied[src] = dst
        return str(copied[src])

    visuals = []
    for geom in parsed["visuals"]:
        out = {"kind": "mesh", "ref": copy(geom["file"], "visual"), "scale": geom["scale"],
               "rgba": geom["rgba"], "pose": geom["pose"]}
        if geom["texture"] is not None:
            out["textureFile"] = copy(geom["texture"], "visual")
            out["rgba"] = _mean_color(geom["texture"], geom["rgba"])
        visuals.append(out)
    collisions = []
    for geom in parsed["collisions"]:
        if geom["kind"] == "mesh":
            collisions.append({"kind": "mesh", "ref": copy(geom["file"], "collision"), "scale": geom["scale"],
                               "rgba": [0.8, 0.8, 0.8, 0.0], "pose": geom["pose"]})
        else:
            collisions.append(primitive("box", geom["size"], geom["pose"], [0.8, 0.8, 0.8, 0.0]))
    return visuals, collisions


def _mean_color(texture: Path, tint: list[float]) -> list[float]:
    """Average texture color times the material tint: the flat color of a textured geom."""
    try:
        with Image.open(texture) as image:
            r, g, b = image.convert("RGB").resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
    except OSError as exc:
        raise MjcfImportError(f"cannot read texture {texture}: {exc}") from exc
    return [round(c / 255 * t, 4) for c, t in zip((r, g, b), tint[:3])] + [tint[3]]


def _bounds(geometry: dict[str, list[dict]]) -> tuple[list[float], list[float]]:
    """Size and centre of the bounding box of ``geometry`` (one role) in the source frame."""
    inertial = exact({"mass": 1.0, "diagonal": [1.0, 1.0, 1.0], "pose": pose()}) if "collision" in geometry else None
    link = Link(id="body", name="body", geometry=geometry, inertial=inertial)
    probe = Entity(id="w:probe", role="object", category=exact("probe"), pose=exact(pose()),
                   body=RigidTree(root=exact("fixed"), links=[link]))
    build = build_mjcf(SceneState(mode="world", entities=[probe]), appearance="flat")
    try:
        model = build.compile()
    except ValueError as exc:
        raise MjcfImportError(f"{next(iter(geometry))} geometry does not compile: {exc}") from exc
    data = mujoco.MjData(model)
    build.apply_initial(model, data)
    obb = entity_obb(model, data, build.names[probe.id])
    return [float(s) for s in obb.size], [float(c) for c in obb.center]


def _box_inertia(mass: float, size: list[float]) -> list[float]:
    x, y, z = size
    return [mass / 12 * (y * y + z * z), mass / 12 * (x * x + z * z), mass / 12 * (x * x + y * y)]
