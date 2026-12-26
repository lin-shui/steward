#!/usr/bin/env python3
"""Compose open-objects ``gaussians.ply`` at Steward scene poses for NPU / hybrid render.

Resolves library PLYs under ``discoverse/objects`` and ``embodiedgen/objects`` (and optional
extra search roots). Scene asset ids may use hyphens (``ds-plate`` from ``import.sh``) or
underscores (catalogue ids); both map to the same on-disk object directory. When a Steward
data root is given, ``importShiftM`` is read from the published ``imports/<name>/template.json``
so splats match the MuJoCo visual frame.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
DEFAULT_ASSET_ROOTS = (
    HERE / "discoverse" / "objects",
    HERE / "embodiedgen" / "objects",
    HERE / "objects",
)

_PLY_SCALARS = {
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "ushort": "u2",
    "uint16": "u2",
    "short": "i2",
    "int16": "i2",
    "uint": "u4",
    "uint32": "u4",
    "int": "i4",
    "int32": "i4",
}


def asset_name_candidates(asset_id: str) -> list[str]:
    """Return hyphen/underscore variants for Steward asset ids vs catalogue directory names."""
    raw = str(asset_id)
    out: list[str] = []
    for name in (raw, raw.replace("-", "_"), raw.replace("_", "-")):
        if name not in out:
            out.append(name)
    return out


def load_catalogs(paths: list[Path] | None = None) -> dict:
    """Merge tracked open-objects catalogues (and optional extras) into ``{"objects": [...]}``."""
    if paths is None:
        paths = [
            HERE / "discoverse" / "catalog.json",
            HERE / "embodiedgen" / "catalog.json",
            HERE / "catalog.json",
        ]
    by_id: dict[str, dict] = {}
    for path in paths:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        objects = payload.get("objects", payload if isinstance(payload, list) else [])
        for obj in objects:
            oid = obj.get("id")
            if oid:
                by_id[oid] = obj
    return {"objects": list(by_id.values())}


def resolve_object_dir(asset_id: str, search_roots: list[Path] | None = None) -> Path | None:
    """Directory that holds ``gaussians.ply`` for ``asset_id``, or None.

    Prefers ``embodiedgen/objects`` for ``eg_*`` ids and ``discoverse/objects`` for ``ds_*``
    when using the default search roots (both trees may temporarily hold copies).
    """
    if search_roots is None:
        raw = str(asset_id)
        if raw.startswith(("eg_", "eg-")):
            roots = [
                HERE / "embodiedgen" / "objects",
                HERE / "discoverse" / "objects",
                HERE / "objects",
            ]
        elif raw.startswith(("ds_", "ds-")):
            roots = [
                HERE / "discoverse" / "objects",
                HERE / "embodiedgen" / "objects",
                HERE / "objects",
            ]
        else:
            roots = list(DEFAULT_ASSET_ROOTS)
    else:
        roots = search_roots
    for root in roots:
        if not root.is_dir():
            continue
        for name in asset_name_candidates(asset_id):
            path = root / name
            if (path / "gaussians.ply").is_file():
                return path
    return None


def import_shift_m(root: Path | None, asset_id: str) -> list[float]:
    """Origin shift ``import-mjcf`` applied; defaults to zero when the template is missing."""
    if root is None:
        return [0.0, 0.0, 0.0]
    for name in asset_name_candidates(asset_id):
        template = root / "imports" / name / "template.json"
        if not template.is_file():
            continue
        body = json.loads(template.read_text(encoding="utf-8"))
        visual = body["body"]["links"][0]["geometry"]["visual"][0]
        return [round(float(v), 6) for v in visual["pose"]["p"]]
    return [0.0, 0.0, 0.0]


def catalog_entry(catalog: dict, asset_id: str) -> dict | None:
    by_id = {o["id"]: o for o in catalog.get("objects", [])}
    for name in asset_name_candidates(asset_id):
        if name in by_id:
            return by_id[name]
    return None


def sanitize_npu_import_path(*, veld_root: Path | None = None) -> None:
    """Drop broken system PyTorch paths and prepend veld ``ora_infer`` when present."""
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.pop("PYTORCH_INSTALL_PATH", None)
    os.environ.pop("PYTORCH_NPU_INSTALL_PATH", None)
    drop = ("/usr/local/lib64/python", "/usr/local/lib/python")
    sys.path[:] = [p for p in sys.path if p and not any(p.startswith(d) for d in drop)]
    pp = os.environ.get("PYTHONPATH", "")
    if pp:
        os.environ["PYTHONPATH"] = ":".join(
            p for p in pp.split(":") if p and not any(p.startswith(d) for d in drop)
        )
    root = veld_root
    if root is None:
        env = os.environ.get("VELD_ROOT") or os.environ.get("ORA_INFER_ROOT")
        root = Path(env) if env else Path("/home/l00580360/veld-system-gitcode")
    ora = root / "ora_infer" if root.name != "ora_infer" else root
    if ora.is_dir() and str(ora) not in sys.path:
        sys.path.insert(0, str(ora))


def read_ply(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY")
        fmt = count = None
        props: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: truncated header")
            tok = line.split()
            if not tok:
                continue
            if tok[0] == b"format":
                fmt = tok[1].decode()
            elif tok[0] == b"element":
                in_vertex = tok[1] == b"vertex"
                if in_vertex:
                    count = int(tok[2])
            elif tok[0] == b"property" and in_vertex:
                if tok[1] == b"list":
                    raise ValueError(f"{path}: list property in vertex")
                props.append((tok[2].decode(), _PLY_SCALARS[tok[1].decode()]))
            elif tok[0] == b"end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: unsupported format {fmt}")
        dtype = np.dtype([(n, "<" + t) for n, t in props])
        raw = np.frombuffer(f.read(dtype.itemsize * count), dtype=dtype, count=count)
    return {n: np.ascontiguousarray(raw[n], dtype=np.float32) for n, _ in props}


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    ).astype(np.float32)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    w, x, y, z = q
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        np.float32,
    )
    return (v @ r.T).astype(np.float32)


def ply_local_to_veld(v: dict[str, np.ndarray]) -> dict:
    n = v["x"].shape[0]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1)
    quats = np.stack([v[f"rot_{i}"] for i in range(4)], axis=1)
    quats /= np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8, None)
    scales = np.exp(np.clip(np.stack([v[f"scale_{i}"] for i in range(3)], axis=1), -20.0, 5.0))
    opacities = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"], -20.0, 20.0)))
    dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], axis=1)
    rest_keys = sorted(
        (k for k in v if k.startswith("f_rest_")), key=lambda k: int(k.split("_")[-1])
    )
    bands = len(rest_keys) // 3
    if bands:
        rest = np.stack([v[k] for k in rest_keys], axis=1).reshape(n, 3, bands).transpose(0, 2, 1)
    else:
        rest = np.zeros((n, 0, 3), np.float32)
    colors = np.concatenate([dc[:, None, :], rest], axis=1)
    return {
        "xyz": xyz,
        "quats": quats,
        "scales": scales,
        "opacities": opacities[:, None],
        "colors": colors,
        "sh_bands": bands,
    }


def transform_to_world(
    points: dict, pose_p: np.ndarray, pose_q: np.ndarray, import_shift: np.ndarray
) -> dict:
    """Mesh-local gaussians → Steward world frame (body pose + import origin shift)."""
    local = points["xyz"] + import_shift.astype(np.float32)
    xyz = quat_rotate(pose_q, local) + pose_p.astype(np.float32)
    q_body = pose_q.astype(np.float32)[None, :]
    quats = quat_mul(np.broadcast_to(q_body, points["quats"].shape), points["quats"])
    quats /= np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8, None)
    return {
        "xyz": xyz,
        "quats": quats,
        "scales": points["scales"],
        "opacities": points["opacities"],
        "colors": points["colors"],
        "sh_bands": points["sh_bands"],
    }


def load_entity_poses(scene_path: Path) -> list[dict]:
    """Return ``{entity, asset, p, q}`` for every scene entity that has a pose."""
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    out = []
    for e in scene["entities"]:
        asset = e.get("asset")
        asset_id = asset.get("id") if isinstance(asset, dict) else asset
        pose = (
            e["pose"]["value"]
            if isinstance(e.get("pose"), dict) and "value" in e["pose"]
            else e.get("pose")
        )
        if not asset_id or not pose:
            continue
        out.append(
            {
                "entity": e["id"],
                "asset": asset_id,
                "p": np.array(pose["p"][:3], np.float32),
                "q": np.array(pose["q"][:4], np.float32),
            }
        )
    return out


def gs_placements(
    scene_path: Path,
    *,
    catalog: dict | None = None,
    search_roots: list[Path] | None = None,
    root: Path | None = None,
    skip_mismatched: bool = False,
) -> list[dict]:
    """Scene entities that have a resolvable ``gaussians.ply``."""
    catalog = catalog or load_catalogs()
    placements = []
    for place in load_entity_poses(scene_path):
        obj_dir = resolve_object_dir(place["asset"], search_roots)
        if obj_dir is None:
            continue
        meta = catalog_entry(catalog, place["asset"]) or {"id": obj_dir.name, "gaussians": "gaussians.ply"}
        if skip_mismatched and meta.get("gs_fit", {}).get("aligned") is False:
            continue
        shift = meta.get("importShiftM")
        if not shift:
            shift = import_shift_m(root, place["asset"])
        placements.append(
            {
                **place,
                "object_dir": obj_dir,
                "gaussians": meta.get("gaussians") or "gaussians.ply",
                "import_shift": np.array(shift, np.float32),
                "meta": meta,
            }
        )
    return placements


def compose_placements(placements: list[dict], *, max_per_object: int = 0) -> dict:
    """Concatenate world-frame gaussians for every placement."""
    chunks = []
    bands = 0
    for place in placements:
        ply = place["object_dir"] / place["gaussians"]
        local = ply_local_to_veld(read_ply(ply))
        if max_per_object and local["xyz"].shape[0] > max_per_object:
            rng = np.random.default_rng(0)
            w = local["opacities"].reshape(-1)
            w = np.clip(w, 1e-4, None)
            w /= w.sum()
            idx = rng.choice(local["xyz"].shape[0], size=max_per_object, replace=False, p=w)
            local = {
                k: (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and k != "sh_bands" else v)
                for k, v in local.items()
            }
        world = transform_to_world(local, place["p"], place["q"], place["import_shift"])
        bands = max(bands, int(world["sh_bands"]))
        chunks.append(world)
        print(
            f"[compose] {place['entity']:16s} {place['asset']:16s} "
            f"n={world['xyz'].shape[0]:7d} p={place['p'].round(3).tolist()}",
            flush=True,
        )
    if not chunks:
        raise ValueError("no gaussian placements to compose")

    def cat(key: str) -> np.ndarray:
        return np.concatenate([c[key] for c in chunks], axis=0)

    return {
        "xyz": cat("xyz"),
        "quats": cat("quats"),
        "scales": cat("scales"),
        "opacities": cat("opacities"),
        "colors": cat("colors"),
        "sh_bands": bands,
    }


def pack_splats(points: dict, device: str):
    """Pack world-frame gaussians for veld ``gauss_splat.Rasterizer``."""
    import torch

    means = torch.from_numpy(points["xyz"]).to(device=device, dtype=torch.float32)
    quats = torch.from_numpy(points["quats"]).to(device=device, dtype=torch.float32)
    scales = torch.from_numpy(points["scales"]).to(device=device, dtype=torch.float32)
    opac = torch.from_numpy(points["opacities"].reshape(-1)).to(device=device, dtype=torch.float32)
    colors = torch.from_numpy(points["colors"]).to(device=device, dtype=torch.float32)
    o = opac.clamp(1e-6, 1.0 - 1e-6)
    shn = colors[:, 1:16, :].contiguous()
    if shn.shape[1] < 15:
        pad = torch.zeros((means.shape[0], 15 - shn.shape[1], 3), device=device)
        shn = torch.cat([shn, pad], dim=1)
    return {
        "means": means.contiguous(),
        "quats": torch.nn.functional.normalize(quats, dim=-1).contiguous(),
        "scales": scales.clamp_min(1e-8).log().contiguous(),
        "opacities": torch.log(o / (1.0 - o)).contiguous(),
        "sh0": colors[:, :1, :].contiguous(),
        "shN": shn,
    }


def look_at_c2w(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    right = np.cross(forward, up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.cross(forward, np.array([1.0, 0.0, 0.0], np.float32))
    right /= max(float(np.linalg.norm(right)), 1e-8)
    true_up = np.cross(right, forward)
    true_up /= max(float(np.linalg.norm(true_up)), 1e-8)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, true_up, forward, eye
    return c2w


def sh_degree_from_bands(bands: int) -> int:
    return {0: 0, 3: 1, 8: 2, 15: 3}.get(int(bands), 0)


def free_camera_c2w(
    lookat: list[float] | np.ndarray,
    distance: float,
    azimuth_deg: float,
    elevation_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match MuJoCo free-camera framing used by ``steward.glrender.free_camera``.

    @returns ``(c2w, eye, forward, up, right)`` with look direction in ``c2w[:3, 2]``.
    """
    az = np.deg2rad(float(azimuth_deg))
    el = np.deg2rad(float(elevation_deg))
    forward = np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], np.float64
    )
    eye = np.asarray(lookat, np.float64) - forward * float(distance)
    world_up = np.array([0.0, 0.0, 1.0], np.float64)
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) < 1e-8:
        right = np.cross(forward, np.array([1.0, 0.0, 0.0], np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), 1e-8)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, up, forward, eye
    return c2w, eye, forward, up, right


def free_camera_intrinsics(fovy_deg: float, width: int, height: int) -> dict:
    fy = 0.5 * height / np.tan(np.deg2rad(float(fovy_deg)) / 2.0)
    return {
        "width": int(width),
        "height": int(height),
        "fx": float(fy),
        "fy": float(fy),
        "cx": width * 0.5,
        "cy": height * 0.5,
        "fovy_deg": float(fovy_deg),
    }


def placements_from_pose_dump(
    pose_rows: list[dict],
    *,
    catalog: dict | None = None,
    search_roots: list[Path] | None = None,
    root: Path | None = None,
    skip_mismatched: bool = False,
) -> list[dict]:
    """Build GS placements from a per-frame entity pose dump (live Ego capture)."""
    catalog = catalog or load_catalogs()
    out = []
    for row in pose_rows:
        asset_id = row.get("asset")
        if not asset_id:
            continue
        obj_dir = resolve_object_dir(str(asset_id), search_roots)
        if obj_dir is None:
            continue
        meta = catalog_entry(catalog, str(asset_id)) or {
            "id": obj_dir.name,
            "gaussians": "gaussians.ply",
        }
        if skip_mismatched and meta.get("gs_fit", {}).get("aligned") is False:
            continue
        shift = meta.get("importShiftM") or import_shift_m(root, str(asset_id))
        out.append(
            {
                "entity": row["entity"],
                "asset": asset_id,
                "p": np.array(row["p"][:3], np.float32),
                "q": np.array(row["q"][:4], np.float32),
                "object_dir": obj_dir,
                "gaussians": meta.get("gaussians") or "gaussians.ply",
                "import_shift": np.array(shift, np.float32),
                "meta": meta,
            }
        )
    return out
