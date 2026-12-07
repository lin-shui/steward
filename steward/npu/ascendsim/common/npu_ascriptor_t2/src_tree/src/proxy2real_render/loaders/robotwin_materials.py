"""Prepare RTfast geometry and upload its exported mip atlas."""

import math

import numpy as np
import torch

from ..ascrip_kernels.stage02_chunk_cull.reference import chunk_spheres
from .mujoco_materials import _tensor
from .robotwin import SUPERSAMPLE


def _texture_arrays(episode, data, triangles):
    texture = episode.fields["tex"]
    values = {name: episode.array(data, name, texture=True)
              for name in ("uv", "base", "tid", "dens", "buf", "lw", "lh", "loff", "nlev")}
    uv, base, ids, density, atlas, widths, heights, offsets, levels = values.values()
    if (uv.shape != (triangles, 3, 2) or base.shape != (triangles, 3)
            or ids.shape != (triangles,) or density.shape != (triangles,)
            or ids.dtype.kind not in "iu" or (ids < -1).any() or (ids >= len(levels)).any()
            or not np.isfinite(uv).all() or not np.isfinite(base).all()
            or not np.isfinite(density).all() or (density < 0).any()):
        raise ValueError(f"Invalid triangle materials in {episode.scene}")
    if (atlas.ndim != 2 or atlas.shape[1] != 3 or widths.ndim != 2
            or widths.shape != heights.shape or widths.shape != offsets.shape
            or levels.shape != (len(widths),)
            or any(array.dtype.kind not in "iu" for array in (widths, heights, offsets, levels))
            or (levels <= 0).any() or (levels > widths.shape[1]).any()
            or not np.isfinite(atlas).all()):
        raise ValueError(f"Invalid mip tables in {episode.scene}")
    active = np.arange(widths.shape[1]) < levels[:, None]
    w, h, o = widths[active], heights[active], offsets[active]
    if ((w <= 0).any() or (h <= 0).any() or (w > len(atlas)).any() or (h > len(atlas)).any()
            or (o < 0).any() or (o >= len(atlas)).any()
            or (w.astype(np.int64) * h.astype(np.int64) >= 2**31).any()
            or (o.astype(np.int64) + w.astype(np.int64) * h.astype(np.int64) > len(atlas)).any()):
        raise ValueError(f"Active mip level is outside the atlas in {episode.scene}")
    if not len(levels):
        widths = heights = np.ones((1, 1), dtype=np.int64)
        offsets, levels = np.zeros((1, 1), dtype=np.int64), np.ones(1, dtype=np.int64)
        atlas = np.ones((1, 3), dtype=np.float32)
    attributes = np.concatenate((base, uv.reshape(triangles, 6), density[:, None]), axis=1)
    gamma = float(texture.get("gamma", 2.2))
    bias = float(texture.get("lod_bias", 0.0))
    if not (math.isfinite(gamma) and gamma > 0 and math.isfinite(bias)):
        raise ValueError(f"Invalid texture gamma or LOD bias in {episode.meta_path}")
    return attributes, ids, atlas, widths, heights, offsets, levels, 1.0 / gamma, bias, bool(texture.get("flipv"))


def prepare_scene(episode, device):
    with np.load(episode.scene) as data:
        vertices, faces, owners = (episode.array(data, name) for name in ("V", "F", "vobj"))
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                or owners.shape != (len(vertices),) or faces.dtype.kind not in "iu" or owners.dtype.kind not in "iu"
                or not np.isfinite(vertices).all() or (faces < 0).any() or (faces >= len(vertices)).any()
                or (owners < 0).any() or (owners >= episode.poses.shape[1]).any()):
            raise ValueError(f"Invalid geometry in {episode.scene}")
        head_cull = (np.zeros(len(faces)) if episode.fields.get("head_cull_t") is None
                     else episode.array(data, "head_cull_t"))
        if head_cull.shape != (len(faces),) or not np.isin(head_cull, (0, 1)).all():
            raise ValueError(f"Invalid head culling table in {episode.scene}")
        attributes, ids, atlas, widths, heights, offsets, levels, inv_gamma, bias, flip = _texture_arrays(
            episode, data, len(faces),
        )

    vertices = _tensor(vertices, torch.float32, device)
    faces = _tensor(faces, torch.int64, device)
    owners = _tensor(owners, torch.int64, device)
    centers, radii, chunk_owners = chunk_spheres(vertices, faces, owners)
    return dict(
        V=vertices, Fg=faces, vobj=owners, cent=chunk_owners.contiguous(),
        cc=centers.contiguous(), cr=radii.contiguous(), ex=_tensor(head_cull == 0, torch.int8, device),
        rgb_downsample=SUPERSAMPLE, inv_gamma=inv_gamma, lod_bias=bias, flip_v=flip,
        attributes=_tensor(attributes, torch.float32, device), tex_ids=_tensor(ids, torch.int32, device),
        buf=_tensor(atlas, torch.float32, device), lw=_tensor(widths, torch.int64, device),
        lh=_tensor(heights, torch.int64, device), loff=_tensor(offsets, torch.int64, device),
        nlev=_tensor(levels, torch.int64, device),
    ), episode.near
