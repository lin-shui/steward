"""Prepare face shading attributes and texture coordinates."""

from math import hypot
from typing import NamedTuple

import torch

from .._reference_utils import _fma
from ..layout import NO_TRIANGLE


class Shading(NamedTuple):
    pixel: torch.Tensor           # [M], flat indices of hit pixels
    albedo: torch.Tensor          # [M, 3], FP32 base RGB
    light: torch.Tensor           # [M], FP32 diffuse and ambient factor
    uv: torch.Tensor              # [M, 3, 2], at center, +x, +y
    slot: torch.Tensor            # [M], texture image or cubemap face index
    mode: torch.Tensor            # [M], solid (0), repeat (1), cubemap (2)


def _sum3(vector):
    x, y, z = vector.unbind(dim=-1)
    return (x + y) + z


def _interpolate(weights, corners):
    return _sum3(weights[:, :, None] * corners.transpose(1, 2)[:, None])


def _cube_uv(direction, face):
    x, y, z = direction.unbind(dim=-1)
    face = face[:, None]
    s = torch.where(face == 0, -z, torch.where(face == 1, z, torch.where(face == 5, -x, x)))
    t = torch.where(face == 2, z, torch.where(face == 3, -z, -y))
    major = torch.where(face < 2, x, torch.where(face < 4, y, z)).abs().clamp_min(1e-20)
    return (torch.stack((s, t), dim=-1) / major[..., None] + 1.0) * 0.5


def prepare_shading(vertices, faces, triangle, camera, materials):
    """Intersect three pixel rays with the winning original triangle."""
    triangle = triangle.reshape(-1)
    pixel = torch.nonzero(triangle != NO_TRIANGLE, as_tuple=True)[0]
    tid = triangle[pixel].long()
    if ((tid < 0) | (tid >= len(faces))).any():
        raise ValueError("Active triangle ID out of range")
    a, b, c = vertices[faces[tid]].unbind(dim=1)
    e0, e1 = b - a, c - a
    normal = _fma(e0.roll(-1, dims=1), e1.roll(1, dims=1),
                  -(e0.roll(1, dims=1) * e1.roll(-1, dims=1)))
    unit = normal / _sum3(normal * normal).sqrt().clamp_min(1e-12)[:, None]
    light_dir = (-0.3, -0.6, -0.74)
    length = hypot(*light_dir)
    light = 0.3 + 0.7 * _sum3(unit * vertices.new_tensor([v / length for v in light_dir])).abs()

    x = (pixel % camera.width).float() + 0.5
    y = (pixel // camera.width).float() + 0.5
    fx, fy, cx, cy = vertices.new_tensor(camera.intrinsics).unbind()
    rx = (torch.stack((x, x + 1, x), dim=1) - cx) / fx
    ry = (torch.stack((y, y, y + 1), dim=1) - cy) / fy
    rays = torch.stack((rx, ry, torch.ones_like(rx)), dim=-1)
    ray_dot = _sum3(rays * normal[:, None])
    if ((ray_dot == 0) | ~ray_dot.isfinite()).any():
        raise RuntimeError("Active zero/nonfinite ray-plane denominator")

    plane = _sum3(normal * a)
    displacement = rays * (plane[:, None] / ray_dot)[..., None] - a[:, None]
    d00 = _sum3(e0 * e0)[:, None]
    d01 = _sum3(e0 * e1)[:, None]
    d11 = _sum3(e1 * e1)[:, None]
    d20 = _sum3(displacement * e0[:, None])
    d21 = _sum3(displacement * e1[:, None])
    det = d00 * d11 - d01 * d01
    good = det > 0
    safe = torch.where(good, det, 1.0)
    w1 = torch.where(good, (d11 * d20 - d01 * d21) / safe, 1 / 3)
    w2 = torch.where(good, (d00 * d21 - d01 * d20) / safe, 1 / 3)
    weights = torch.stack((1 - w1 - w2, w1, w2), dim=-1)
    center = weights[:, 0].clamp(0.0, 1.0)
    weights[:, 0] = center / _sum3(center).clamp_min(1e-12)[:, None]

    mode = materials["mode"][tid]
    uv = _interpolate(weights, materials["uv"][tid].reshape(-1, 3, 2))
    cube = mode == 2
    direction = _interpolate(weights[cube], materials["dir"][tid[cube]].reshape(-1, 3, 3))
    axis = direction[:, 0].abs().argmax(dim=1, keepdim=True)
    negative = direction[:, 0].gather(dim=1, index=axis) < 0
    face = (axis * 2 + negative).squeeze(dim=1)
    uv[cube] = _cube_uv(direction, face)
    cube_face = torch.zeros_like(tid)
    cube_face[cube] = face
    textured = mode > 0
    texture = materials["tex"][tid[textured]].clamp_min(0)
    slot = torch.zeros_like(tid)
    slot[textured] = materials["slots"][texture, cube_face[textured]]
    return Shading(pixel, materials["rgba"][tid, :3], light, uv, slot, mode)
