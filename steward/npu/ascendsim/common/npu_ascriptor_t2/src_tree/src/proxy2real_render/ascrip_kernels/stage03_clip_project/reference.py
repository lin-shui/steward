"""Clip triangles at the near plane and project slots."""

from typing import NamedTuple

import torch


class Slots(NamedTuple):
    screen: torch.Tensor          # [S, 3, 2], (u, v) for each clipped corner
    depth: torch.Tensor           # [S, 3], positive camera Z
    area: torch.Tensor            # [S], signed double screen area
    inv_area: torch.Tensor        # [S]
    triangle: torch.Tensor        # [S], original scene triangle IDs, int32
    bounds: torch.Tensor          # [S, 4], inclusive pixel bbox as (x0, y0, width, height)


def clip_project(vertices, faces, triangle_ids, camera, exempt=None):
    """Near-clip, triangulate, project and discard empty/culled slots."""
    corners = vertices[faces[triangle_ids]]
    end = corners.roll(-1, dims=1)
    inside = corners[..., 2] >= camera.near
    crosses = inside != inside.roll(-1, dims=1)
    dz = torch.where(crosses, end[..., 2] - corners[..., 2], 1.0)
    t = (camera.near - corners[..., 2]) / dz
    xy = corners[..., :2] + t[..., None] * (end[..., :2] - corners[..., :2])
    intersection = torch.cat((xy, torch.full_like(t[..., None], camera.near)), dim=-1)

    # Emit each inside corner followed by its outgoing intersection, in winding order.
    polygon = torch.stack((corners, intersection), dim=2).flatten(1, 2)
    live = torch.stack((inside, crosses), dim=2).flatten(1, 2)
    ranks = torch.where(live, torch.arange(6, device=vertices.device), 6)
    order = ranks.sort(dim=1).values[:, :4].clamp_max(5)
    polygon = polygon.gather(dim=1, index=order[..., None].expand(-1, -1, 3))
    count = live.sum(dim=1)
    first = count >= 3
    second = count == 4
    clipped = torch.cat((polygon[first, :3], polygon[second][:, (0, 2, 3)]), dim=0)
    triangle = torch.cat((triangle_ids[first], triangle_ids[second]))

    focal = vertices.new_tensor(camera.intrinsics[:2])
    principal = vertices.new_tensor(camera.intrinsics[2:])
    z = clipped[..., 2]
    screen = focal * clipped[..., :2] / z[..., None] + principal
    a, b, c = screen.unbind(dim=1)
    ab, ac = b - a, c - a
    area = ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1]

    lo = (screen.amin(dim=1) - 0.5).ceil().clamp_min(0)
    hi = (screen.amax(dim=1) - 0.5).floor()
    hi = torch.minimum(hi, vertices.new_tensor((camera.width - 1, camera.height - 1)))
    size = hi - lo + 1
    valid = (area != 0) & (size > 0).all(dim=1)
    if camera.cull:
        back = area * camera.cull > 0
        if exempt is not None:
            back &= ~exempt[triangle].bool()
        valid &= ~back
    bounds = torch.cat((lo[valid], size[valid]), dim=1)
    area = area[valid]
    return Slots(screen[valid], z[valid], area, 1.0 / area,
                 triangle[valid].to(torch.int32), bounds.to(torch.int32))
