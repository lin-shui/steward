"""PyTorch reference for one cold MODE1 view, with callable intermediate stages."""

from typing import NamedTuple

import torch

from .layout import CHUNK_SIZE
from .stage01_vertex_transform.reference import transform_vertices
from .stage02_chunk_cull.reference import chunk_spheres, cull_chunks
from .stage03_clip_project.reference import clip_project
from .stage04_row_spans.reference import build_entries
from .stage05_tile_binning.reference import bin_tiles
from .stage06_tile_raster.reference import raster_tiles
from .stage07_shade_prepare.reference import prepare_shading
from .stage08_texture_lod.reference import texture_lod
from .stage09_texture_sample.reference import sample_mode1


class Image(NamedTuple):
    rgb: torch.Tensor
    triangle_raw: torch.Tensor
    depth_raw_bits: torch.Tensor


@torch.no_grad()
def render(vertices, faces, vertex_entity, poses, world_from_camera, camera, materials, *, exempt=None):
    """Render finite FP32 geometry and registered MODE1 textures for a single view."""
    camera_vertices = transform_vertices(vertices, vertex_entity, poses, world_from_camera)
    centers, radii, owners = chunk_spheres(vertices, faces, vertex_entity)
    visible = cull_chunks(centers, radii, owners, poses, world_from_camera, camera)
    triangle_ids, = torch.nonzero(visible.repeat_interleave(CHUNK_SIZE)[:len(faces)], as_tuple=True)
    slots = clip_project(camera_vertices, faces, triangle_ids, camera, exempt)
    entries = build_entries(slots, camera)
    jobs = bin_tiles(entries, camera)
    depth, triangle = raster_tiles(slots, jobs, camera)
    shade = prepare_shading(camera_vertices, faces, triangle, camera, materials)
    mips = texture_lod(shade, materials)
    return Image(sample_mode1(shade, mips, materials, camera), triangle, depth)
