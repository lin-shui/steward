"""Scene meshes fitted from open scans.

The canonical files keep the scan's shape and texture coordinates. Each use is scaled to the
collision box of that object, with the bottom on z = 0 and the footprint centred. The robot is
not in this module.
"""

from __future__ import annotations

import math
from pathlib import Path

from steward.math3d import quat_from_yaw
from steward.scene.schema import mesh, pose

_VISUAL = Path(__file__).resolve().parents[3] / "assets" / "visual"
_POLY = _VISUAL / "polyhaven"
_GSO = _VISUAL / "gso"


def _fit(folder: Path, asset: str, size: tuple[float, float, float]) -> Path:
    src = folder / asset / f"{asset}.obj"
    dest = folder / "fitted" / f"{asset}-{size[0]:.3f}-{size[1]:.3f}-{size[2]:.3f}.obj"
    if dest.is_file():
        return dest
    lines = src.read_text(encoding="utf-8").splitlines()
    verts = [tuple(float(v) for v in line.split()[1:4]) for line in lines if line.startswith("v ")]
    lo = [min(p[i] for p in verts) for i in range(3)]
    hi = [max(p[i] for p in verts) for i in range(3)]
    scale = tuple(size[i] / (hi[i] - lo[i]) for i in range(3))
    out = []
    index = 0
    for line in lines:
        if line.startswith("mtllib") or line.startswith("usemtl"):
            continue
        if line.startswith("v "):
            x, y, z = verts[index]
            index += 1
            out.append(f"v {x * scale[0]:.6f} {y * scale[1]:.6f} {z * scale[2]:.6f}")
        else:
            out.append(line)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dest


def _scan(g: dict) -> dict:
    """Mark an open scan so flat appearance keeps the fitted primitives instead."""
    return {**g, "when": "textured"}


def _geom(folder: Path, asset: str, size: tuple[float, float, float], rgba: list[float]) -> dict:
    obj = _fit(folder, asset, size)
    png = folder / asset / f"{asset}.png"
    return _scan(mesh(str(obj), None, rgba, str(png)))


def _extent(folder: Path, asset: str) -> list[float]:
    src = folder / asset / f"{asset}.obj"
    verts = [tuple(float(v) for v in line.split()[1:4])
             for line in src.read_text(encoding="utf-8").splitlines() if line.startswith("v ")]
    return [max(p[i] for p in verts) - min(p[i] for p in verts) for i in range(3)]


def _fit_diameter(folder: Path, asset: str, diameter: float) -> Path:
    """One scale for every axis, taken from the widest horizontal span."""
    extent = _extent(folder, asset)
    scale = diameter / max(extent[0], extent[1])
    return _fit(folder, asset, (extent[0] * scale, extent[1] * scale, extent[2] * scale))


def _fit_height(folder: Path, asset: str, height: float) -> Path:
    """One scale for every axis, taken from the height, so a mug or a glass is not stretched."""
    extent = _extent(folder, asset)
    scale = height / extent[2]
    return _fit(folder, asset, (extent[0] * scale, extent[1] * scale, extent[2] * scale))


def _textured(folder: Path, asset: str, obj: Path, rgba: list[float]) -> dict:
    return _scan(mesh(str(obj), None, list(rgba), str(folder / asset / f"{asset}.png")))


def bowl_mesh(radius: float, height: float, rgba: list[float]) -> dict:
    """Scanned white cereal bowl, scaled uniformly to this bowl's diameter.

    ``height`` is the collision cylinder. Applying it to the mesh flattens a round bowl into a
    plate, so the scan keeps its own height. The photograph is white, and the bowl colour
    multiplies it.
    """
    del height
    obj = _fit_diameter(_GSO, "cereal_bowl", radius * 2)
    png = _GSO / "cereal_bowl" / "cereal_bowl.png"
    return _scan(mesh(str(obj), None, list(rgba), str(png)))


def table_mesh(width: float, depth: float, height: float) -> dict:
    """Scanned four-leg wooden table. The top is fitted to this table's width, depth and height.

    The three axes are scaled separately so objects placed on the collision top stay on the wood.
    A draped scan was not used: its cloth made the top smaller than the collision.
    """
    return _geom(_POLY, "wooden_table_02", (width, depth, height), [1.0, 1.0, 1.0, 1.0])


def chair_mesh(seat: float, back_height: float) -> dict:
    """Scanned dining chair, scaled uniformly to this chair's back height.

    The mesh already faces +x, with the back on -x, matching the collision chair. ``seat`` is the
    collision seat and is not used to squash the scan into a square.
    """
    del seat
    obj = _fit_height(_POLY, "dining_chair_02", back_height)
    return _textured(_POLY, "dining_chair_02", obj, [1.0, 1.0, 1.0, 1.0])


def mug_mesh(radius: float, height: float, rgba: list[float]) -> dict:
    """Scanned porcelain mug, scaled uniformly to this mug's height. The handle points along +y.

    The photograph is white. A near-black colour keeps a floor, otherwise the handle disappears.
    """
    del radius
    tint = [0.25 + 0.75 * float(c) for c in rgba[:3]]
    tint.append(float(rgba[3]) if len(rgba) > 3 else 1.0)
    obj = _fit_height(_GSO, "coffee_mug", height)
    return _textured(_GSO, "coffee_mug", obj, tint)


def plate_mesh(radius: float, height: float, rgba: list[float]) -> dict:
    """Scanned round plate, scaled uniformly to this plate's diameter. The photograph is untinted."""
    del height, rgba
    obj = _fit_diameter(_GSO, "salad_plate", radius * 2)
    return _textured(_GSO, "salad_plate", obj, [1.0, 1.0, 1.0, 1.0])


def cup_mesh(radius: float, height: float, rgba: list[float]) -> dict:
    """Scanned tumbler, scaled uniformly to this cup's height.

    Glass keeps the colour and no photograph: a texture would paint the glass opaque, and the
    textured-glass test forbids a material.
    """
    del radius
    obj = _fit_height(_GSO, "tumbler_cup", height)
    if len(rgba) > 3 and float(rgba[3]) < 0.9:
        return _scan(mesh(str(obj), None, list(rgba)))
    return _textured(_GSO, "tumbler_cup", obj, list(rgba))


def wine_glass_mesh(height: float, rgba: list[float]) -> dict:
    """Stemmed wine glass, scaled uniformly to the collision stack's height. No photograph."""
    obj = _fit_height(_GSO, "wine_glass", height)
    return _scan(mesh(str(obj), None, list(rgba)))


def _fit_span(folder: Path, asset: str, length: float, axis: int = 0) -> Path:
    """One scale for every axis, taken from one axis of the scan."""
    extent = _extent(folder, asset)
    scale = length / extent[axis]
    return _fit(folder, asset, (extent[0] * scale, extent[1] * scale, extent[2] * scale))


def _fit_longest(folder: Path, asset: str, length: float) -> Path:
    extent = _extent(folder, asset)
    return _fit_span(folder, asset, length, max(range(3), key=lambda i: extent[i]))


def _photo(folder: Path, asset: str, obj: Path) -> dict:
    return _textured(folder, asset, obj, [1.0, 1.0, 1.0, 1.0])


def counter_mesh(width: float, depth: float, height: float) -> dict:
    """Long wooden cabinet, fitted to this counter's top. The slatted front faces local -y."""
    obj = _fit(_POLY, "modern_cabinet", (width, depth, height))
    png = _POLY / "modern_cabinet" / "modern_cabinet.png"
    return _scan(mesh(str(obj), pose([0, 0, 0], quat_from_yaw(math.pi)), [1.0, 1.0, 1.0, 1.0], str(png)))


def sideboard_mesh(length: float, depth: float, height: float) -> dict:
    """The same cabinet turned so its length runs along local y and its front faces +x."""
    obj = _fit(_POLY, "modern_cabinet", (length, depth, height))
    png = _POLY / "modern_cabinet" / "modern_cabinet.png"
    return _scan(mesh(str(obj), pose([0, 0, 0], quat_from_yaw(-math.pi / 2)), [1.0, 1.0, 1.0, 1.0], str(png)))


def cabinet_mesh(width: float, depth: float, height: float) -> dict:
    """Painted nightstand. Width runs along local y and the front faces +x."""
    obj = _fit(_POLY, "nightstand", (width, depth, height))
    png = _POLY / "nightstand" / "nightstand.png"
    return _scan(mesh(str(obj), pose([0, 0, 0], quat_from_yaw(-math.pi / 2)), [1.0, 1.0, 1.0, 1.0], str(png)))


def split_drawer_front(asset: str, size: tuple[float, float, float], yaw: float,
                       opening: tuple[float, float, float, float], origin: tuple[float, float, float],
                       photo_front: bool = True) -> tuple[dict, dict | None]:
    """Cut one drawer opening out of a fitted cabinet scan.

    The scan is a solid block on the carcass, so a sliding joint never moves the picture.
    With ``photo_front``, triangles on the front of ``opening`` become a mesh in the drawer
    link: ``origin`` is the joint origin in the cabinet, and the returned mesh pose is the
    identity, so the photo front rides the slide. A worn cupboard whose drawer face is not a
    flat panel passes ``photo_front=False``: the opening is only a hole, and the caller draws
    a plain box. Triangles filling the opening are dropped. At slide position 0 a photo front
    sits back in the hole. ``opening`` is ``(y0, y1, z0, z1)`` in the cabinet frame.
    """
    y0, y1, z0, z1 = opening
    kind = "skin" if photo_front else "hole"
    tag = (f"{size[0]:.3f}-{size[1]:.3f}-{size[2]:.3f}"
           f"-{y0:.3f}-{y1:.3f}-{z0:.3f}-{z1:.3f}-{kind}")
    shell_path = _POLY / "fitted" / f"{asset}-shell-{tag}.obj"
    front_path = _POLY / "fitted" / f"{asset}-front-{tag}.obj"
    png = str(_POLY / asset / f"{asset}.png")
    ready = shell_path.is_file() and (front_path.is_file() or not photo_front)
    if not ready:
        fitted = _fit(_POLY, asset, size)
        verts, uvs, faces = _parse_obj(fitted)
        entity = [_rotate(v, yaw) for v in verts]
        front_x = max(p[0] for p in entity)
        back_x = min(p[0] for p in entity) + 0.04
        shell_faces, front_faces = [], []
        for corners in faces:
            xs, ys, zs = zip(*(entity[vi - 1] for vi, _ in corners))
            cx, cy, cz = sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)
            on_skin = photo_front and y0 <= cy <= y1 and z0 <= cz <= z1 and cx > front_x - 0.045
            pad = 0.015
            in_mouth = ((y0 - pad) <= cy <= (y1 + pad) and (z0 - pad) <= cz <= (z1 + pad)
                        and cx > back_x)
            if on_skin:
                front_faces.append(corners)
            elif not in_mouth:
                shell_faces.append(corners)
        if not shell_faces or (photo_front and not front_faces):
            raise ValueError(f"{asset}: drawer opening {opening} did not cut a front out of the scan")
        _write_obj(shell_path, verts, uvs, shell_faces, None)
        if photo_front:
            _write_obj(front_path, verts, uvs, front_faces, lambda v: _sub(_rotate(v, yaw), origin))
    shell = _scan(mesh(str(shell_path), pose([0, 0, 0], quat_from_yaw(yaw)), [1.0, 1.0, 1.0, 1.0], png))
    front = _scan(mesh(str(front_path), pose(), [1.0, 1.0, 1.0, 1.0], png)) if photo_front else None
    return shell, front


def scanned_drawer(asset: str, size: tuple[float, float, float], yaw: float,
                   origin: tuple[float, float, float]) -> tuple[dict, dict]:
    """Carcass and the one drawer that the scan already models as its own mesh.

    ``origin`` is the slide joint in the cabinet frame. The returned drawer mesh uses an identity
    pose and rides that joint. Both parts use the whole object's scale, so the drawer stays in
    its hole.
    """
    extent = _extent(_POLY, asset)
    scale = tuple(size[i] / extent[i] for i in range(3))
    tag = (f"{size[0]:.3f}-{size[1]:.3f}-{size[2]:.3f}"
           f"-{origin[0]:.3f}-{origin[1]:.3f}-{origin[2]:.3f}")
    shell_path = _scale_obj(_POLY / asset / f"{asset}-shell.obj", scale,
                            _POLY / "fitted" / f"{asset}-shell-{tag}.obj")
    drawer_path = _scale_obj(_POLY / asset / f"{asset}-drawer.obj", scale,
                             _POLY / "fitted" / f"{asset}-drawer-{tag}.obj",
                             lambda v: _sub(_rotate(v, yaw), origin))
    png = str(_POLY / asset / f"{asset}.png")
    shell = _scan(mesh(str(shell_path), pose([0, 0, 0], quat_from_yaw(yaw)), [1.0, 1.0, 1.0, 1.0], png))
    drawer = _scan(mesh(str(drawer_path), pose(), [1.0, 1.0, 1.0, 1.0], png))
    return shell, drawer


def _scale_obj(source: Path, scale: tuple[float, float, float], dest: Path, transform=None) -> Path:
    if dest.is_file():
        return dest
    out = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("mtllib") or line.startswith("usemtl"):
            continue
        if line.startswith("v "):
            point = tuple(float(v) * scale[i] for i, v in enumerate(line.split()[1:4]))
            if transform is not None:
                point = transform(point)
            out.append(f"v {point[0]:.6f} {point[1]:.6f} {point[2]:.6f}")
        else:
            out.append(line)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dest


def _rotate(v: tuple[float, float, float], yaw: float) -> tuple[float, float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    x, y, z = v
    return (x * c - y * s, x * s + y * c, z)


def _sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _parse_obj(path: Path) -> tuple[list[tuple[float, float, float]], list[str], list[list[tuple[int, int | None]]]]:
    verts: list[tuple[float, float, float]] = []
    uvs: list[str] = []
    faces: list[list[tuple[int, int | None]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            x, y, z = (float(n) for n in line.split()[1:4])
            verts.append((x, y, z))
        elif line.startswith("vt "):
            uvs.append(line)
        elif line.startswith("f "):
            corners = []
            for tok in line.split()[1:]:
                parts = tok.split("/")
                ti = int(parts[1]) if len(parts) > 1 and parts[1] else None
                corners.append((int(parts[0]), ti))
            faces.append(corners)
    return verts, uvs, faces


def _write_obj(path: Path, verts: list[tuple[float, float, float]], uvs: list[str],
               faces: list[list[tuple[int, int | None]]],
               transform) -> None:
    remap: dict[int, int] = {}
    used: list[tuple[float, float, float]] = []
    lines: list[str] = []
    face_lines: list[str] = []
    for corners in faces:
        tokens = []
        for vi, ti in corners:
            if vi not in remap:
                remap[vi] = len(used) + 1
                used.append(verts[vi - 1])
            tokens.append(f"{remap[vi]}/{ti}" if ti else str(remap[vi]))
        face_lines.append("f " + " ".join(tokens))
    for v in used:
        x, y, z = transform(v) if transform else v
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    lines.extend(uvs)
    lines.extend(face_lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _surface_box(size: tuple[float, float, float], tile: float) -> Path:
    """A box centred on the origin. Each face carries its own texture coordinates, in metres."""
    dest = _POLY / "surfaces" / f"box-{size[0]:.3f}-{size[1]:.3f}-{size[2]:.3f}-{tile:.2f}.obj"
    if dest.is_file():
        return dest
    hx, hy, hz = (c / 2 for c in size)
    # Four corners per face, outward counter-clockwise, then that face's plane coordinates.
    faces = (
        ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (size[0], size[1])),
        ((-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (size[0], size[1])),
        ((hx, -hy, -hz), (hx, -hy, hz), (hx, hy, hz), (hx, hy, -hz), (size[1], size[2])),
        ((-hx, hy, -hz), (-hx, hy, hz), (-hx, -hy, hz), (-hx, -hy, -hz), (size[1], size[2])),
        ((-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz), (size[0], size[2])),
        ((hx, -hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (hx, -hy, hz), (size[0], size[2])),
    )
    lines = []
    for corners, (span_u, span_v) in ((face[:4], face[4]) for face in faces):
        base = len([line for line in lines if line.startswith("v ")])
        for i, corner in enumerate(corners):
            lines.append(f"v {corner[0]:.5f} {corner[1]:.5f} {corner[2]:.5f}")
            uu = (0.0, span_u / tile, span_u / tile, 0.0)[i]
            vv = (0.0, 0.0, span_v / tile, span_v / tile)[i]
            lines.append(f"vt {uu:.5f} {vv:.5f}")
        a = base + 1
        lines.append(f"f {a}/{a} {a+1}/{a+1} {a+2}/{a+2}")
        lines.append(f"f {a}/{a} {a+2}/{a+2} {a+3}/{a+3}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def surface_mesh(size: tuple[float, float, float], at: dict, texture: str, tile: float = 1.0) -> dict:
    """A flat surface the size of a floor or a wall, covered with a repeating photograph."""
    obj = _surface_box(tuple(size), tile)
    png = _POLY / "surfaces" / f"{texture}.png"
    return _scan(mesh(str(obj), at, [1.0, 1.0, 1.0, 1.0], str(png)))


def teddy_mesh(height: float) -> dict:
    """Scanned plush bear. The scan lies down, so ``height`` sizes its longest axis."""
    return _photo(_GSO, "teddy_bear", _fit_longest(_GSO, "teddy_bear", height))


def scissors_mesh(length: float) -> dict:
    """Scanned scissors lying flat, handles toward -x and blades toward +x."""
    return _photo(_GSO, "scissors", _fit_span(_GSO, "scissors", length, 0))


def airplane_mesh(length: float) -> dict:
    """Scanned toy airplane, nose toward +x, scaled uniformly to this airplane's length."""
    return _photo(_GSO, "toy_plane", _fit_span(_GSO, "toy_plane", length, 0))


def screwdriver_mesh(length: float) -> dict:
    """Scanned screwdriver lying on its side, tip toward +x."""
    return _photo(_GSO, "screwdriver", _fit_span(_GSO, "screwdriver", length, 0))


def pistol_mesh(length: float) -> dict:
    """Pistol lying flat, slide along +x and grip toward -y, scaled uniformly to this length."""
    return _photo(_POLY, "service_pistol", _fit_span(_POLY, "service_pistol", length, 0))


def pill_mesh(height: float) -> dict:
    """Scanned supplement bottle, scaled uniformly to this bottle's height."""
    return _photo(_GSO, "pill_bottle", _fit_height(_GSO, "pill_bottle", height))


def perfume_mesh(height: float) -> dict:
    """Scanned small cosmetic bottle, scaled uniformly to this bottle's height."""
    return _photo(_GSO, "perfume_bottle", _fit_height(_GSO, "perfume_bottle", height))
