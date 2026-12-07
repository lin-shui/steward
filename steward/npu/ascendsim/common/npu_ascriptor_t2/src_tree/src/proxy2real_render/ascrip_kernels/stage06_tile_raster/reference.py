"""Resolve depth bits and triangle IDs within each tile."""

import torch

from .._reference_utils import _expand
from ..layout import INFINITE_DEPTH_BITS, NO_TRIANGLE


def raster_tiles(slots, jobs, camera, *, reciprocal_first=False):
    """Resolve (FP32 depth bits, original triangle ID) for every pixel center."""
    # Positive FP32 depths sort by signed int32 bits. Pack the pair into int64
    # for this reference's segmented min; the native tile owner can keep two lanes.
    empty = (INFINITE_DEPTH_BITS << 32) | NO_TRIANGLE
    keys = torch.full((camera.height * camera.width,), empty, dtype=torch.int64,
                      device=slots.screen.device)
    for span_batch in jobs.spans.split(32768):
        slot, y, x, width = span_batch.unbind(dim=1)
        span, dx = _expand(width)
        px, py = x[span] + dx, y[span]
        slot = slot[span]
        cx = px.float() + 0.5
        cy = py.float() + 0.5
        a, b, c = (slots.screen[slot] - torch.stack((cx, cy), dim=1)[:, None]).unbind(dim=1)
        inv = slots.inv_area[slot]
        w0 = (b[:, 0] * c[:, 1] - c[:, 0] * b[:, 1]) * inv
        w1 = (c[:, 0] * a[:, 1] - a[:, 0] * c[:, 1]) * inv
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        za, zb, zc = slots.depth[slot[inside]].unbind(dim=1)
        if reciprocal_first:
            depth = 1.0 / (w0[inside] * za.reciprocal() + w1[inside] * zb.reciprocal() + w2[inside] * zc.reciprocal())
        else:
            depth = 1.0 / (w0[inside] / za + w1[inside] / zb + w2[inside] / zc)
        bits = depth.contiguous().view(torch.int32).to(torch.int64)
        hit_keys = (bits << 32) | slots.triangle[slot[inside]].to(torch.int64)
        pixel = py[inside].to(torch.int64) * camera.width + px[inside]
        keys.scatter_reduce_(0, pixel, hit_keys, reduce="amin")
    keys = keys.reshape(camera.height, camera.width)
    return keys >> 32, keys.to(torch.int32)
