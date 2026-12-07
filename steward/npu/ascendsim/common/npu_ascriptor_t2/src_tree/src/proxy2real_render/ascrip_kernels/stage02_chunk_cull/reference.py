"""Cull and compact the visible chunks."""

import torch

from ..layout import CHUNK_SIZE


def chunk_spheres(vertices, faces, vertex_entity):
    """Build scene constants once, in groups of 64 consecutive faces."""
    if len(faces) == 0:
        return vertices[:0], vertices[:0, 0], vertex_entity[:0]
    pad = -len(faces) % CHUNK_SIZE
    padded = torch.cat((faces, faces[-1:].expand(pad, 3)))
    points = vertices[padded].reshape(-1, CHUNK_SIZE * 3, 3)
    entities = vertex_entity[padded].reshape(-1, CHUNK_SIZE * 3)
    owner = entities[:, 0]
    owner = torch.where((entities == owner[:, None]).all(dim=1), owner, -1)
    center = 0.5 * (points.amin(dim=1) + points.amax(dim=1))
    radius = (points - center[:, None]).norm(dim=2).amax(dim=1)
    return center, radius, owner


def cull_chunks(centers, radii, owners, poses, world_from_camera, camera):
    """Keep chunks whose bounding sphere can intersect the view frustum."""
    pose = poses[owners.clamp_min(0)]
    x, y, z = centers[:, None, :].unbind(dim=-1)
    col_x, col_y, col_z = pose[:, :3, :3].unbind(dim=-1)
    world = ((x * col_x + y * col_y) + z * col_z) + pose[:, :3, 3]
    delta = world - world_from_camera[:3, 3]
    dx, dy, dz = delta.T
    row_x, row_y, row_z = world_from_camera[:3, :3].unbind(dim=0)
    view = (dx[:, None] * row_x + dy[:, None] * row_y) + dz[:, None] * row_z
    x, y, z = view.unbind(dim=1)
    fx, fy, cx, cy = centers.new_tensor(camera.intrinsics).unbind()
    right, bottom = camera.width - cx, camera.height - cy
    radius = radii * 1.0001 + 1e-6
    outside = z + radius < camera.near
    outside |= fx * x + cx * z < -radius * (fx * fx + cx * cx).sqrt()
    outside |= right * z - fx * x < -radius * (fx * fx + right * right).sqrt()
    outside |= fy * y + cy * z < -radius * (fy * fy + cy * cy).sqrt()
    outside |= bottom * z - fy * y < -radius * (fy * fy + bottom * bottom).sqrt()
    return (owners < 0) | ~outside
