"""Emit conservative row spans from projected slots."""

from typing import NamedTuple

import torch

from .._reference_utils import _expand


ROWS_PER_ENTRY = 4


class Entries(NamedTuple):
    slot: torch.Tensor           # [E], index into Slots
    row: torch.Tensor            # [E], first image row
    start_x: torch.Tensor        # [E, 4], first x for each row
    width: torch.Tensor          # [E, 4], zero for inactive rows


def build_entries(slots, camera):
    """Prune projected bounding boxes into bands of four conservative row spans."""
    x, y, w, h = slots.bounds.unbind(dim=1)
    slot, band = _expand((h + ROWS_PER_ENTRY - 1) // ROWS_PER_ENTRY)
    row = y[slot] + band.to(torch.int32) * ROWS_PER_ENTRY
    rows = row[:, None] + torch.arange(ROWS_PER_ENTRY, device=row.device)
    py = rows[..., None].to(torch.float32) + 0.5

    u, v = slots.screen[slot].unbind(dim=-1)
    u1, u2 = u.roll(-1, dims=1), u.roll(1, dims=1)
    v1, v2 = v.roll(-1, dims=1), v.roll(1, dims=1)
    area = slots.area[slot]
    sign = torch.where(area > 0, 1.0, -1.0)[:, None]
    extent = slots.screen[slot].abs().amax(dim=(1, 2)) + max(camera.width, camera.height) + 2.0
    margin = 1e-10 * (area.abs() + extent * extent)
    tight = (area.abs() > 0) & (margin < 1e30)

    slope = sign * (v1 - v2)
    divisor = torch.where(slope == 0, 1.0, slope)
    intercept = sign[:, None] * (u1[:, None] * (v2[:, None] - py)
                                 - u2[:, None] * (v1[:, None] - py))
    cut = (-margin[:, None, None] - intercept) / divisor[:, None]
    slope = slope[:, None]
    lo = torch.where(slope > 0, cut, -1e18).amax(dim=2)
    hi = torch.where(slope < 0, cut, 1e18).amin(dim=2)
    lo = lo.nan_to_num(nan=-1e18).clamp(-1e18, 1e18)
    hi = hi.nan_to_num(nan=1e18).clamp(-1e18, 1e18)
    first = x[slot, None]
    last = first + w[slot, None] - 1
    start = torch.where(tight[:, None], torch.maximum((lo - 0.5).ceil(), first), first)
    end = torch.where(tight[:, None], torch.minimum((hi - 0.5).floor(), last), last)
    empty = ((slope == 0) & (intercept < -margin[:, None, None])).any(dim=2)
    live = (rows < (y + h)[slot, None]) & ~(tight[:, None] & empty)
    width = torch.where(live, (end - start + 1).clamp_min(0), 0)
    start = torch.where(width > 0, start, 0)
    keep = (width > 0).any(dim=1)
    return Entries(slot[keep].to(torch.int32), row[keep],
                   start[keep].to(torch.int32), width[keep].to(torch.int32))
