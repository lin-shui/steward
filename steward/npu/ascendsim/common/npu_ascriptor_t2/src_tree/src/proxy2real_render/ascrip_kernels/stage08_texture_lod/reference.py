"""Select mip levels and sampling coordinates."""

from typing import NamedTuple

import torch

from .._reference_utils import _fma


class Mips(NamedTuple):
    uv: torch.Tensor              # [M, 2], wrapped or clamped center UV
    levels: torch.Tensor          # [M, 2], lower and upper mip levels
    blend: torch.Tensor           # [M], upper level weight


def texture_lod(shade, materials):
    """Choose adjacent mip levels from the greater of the two UV derivatives."""
    slot = shade.slot
    base_size = torch.stack((materials["lw"][slot, 0], materials["lh"][slot, 0]), dim=1)
    delta = (shade.uv[:, 1:] - shade.uv[:, :1]) * base_size[:, None]
    dx, dy = delta.unbind(dim=-1)
    rho = _fma(dy, dy, dx * dx).sqrt().amax(dim=1)
    rho = torch.where(rho.isnan(), 1.0, torch.where(rho.isposinf(), 1e6, rho))
    last = torch.where(shade.mode > 0, materials["nlev"][slot] - 1, 0)
    lod = torch.minimum(rho.clamp_min(1).log2(), last)
    level0 = lod.floor().to(torch.int64)
    level1 = torch.minimum(level0 + 1, last)
    uv = shade.uv[:, 0]
    uv = torch.where((shade.mode == 2)[:, None], uv.clamp(0.0, 1.0), uv - uv.floor())
    return Mips(uv, torch.stack((level0, level1), dim=1), lod - level0)
