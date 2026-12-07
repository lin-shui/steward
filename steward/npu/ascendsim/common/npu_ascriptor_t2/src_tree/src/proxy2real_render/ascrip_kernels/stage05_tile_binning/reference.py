"""Group row spans into tile packets."""

from typing import NamedTuple

import torch

from .._reference_utils import _expand
from ..layout import NO_TRIANGLE, TILE_SIZE


class TileJobs(NamedTuple):
    offsets: torch.Tensor        # [NT + 1], spans for each tile in y-major order
    spans: torch.Tensor          # [J, 4], (slot, row, start_x, width) in one tile


class PacketInput(NamedTuple):
    ranges: torch.Tensor          # [tiles, 2], inclusive begin and exclusive end packet
    geometry: torch.Tensor        # [packets * 10, 8], u0/v0/u1/v1/u2/v2/z0/z1/z2/inv_area
    spans: torch.Tensor           # [packets * 4, 8], local y, local x begin/end, triangle ID
    tiles_x: int


def bin_tiles(entries, camera):
    """Split each span at tile borders and group the spans by owning tile."""
    tiles_x = (camera.width + TILE_SIZE - 1) // TILE_SIZE
    tiles_y = (camera.height + TILE_SIZE - 1) // TILE_SIZE
    entry, delta_y = torch.nonzero(entries.width > 0, as_tuple=True)
    row = entries.row[entry] + delta_y
    begin = entries.start_x[entry, delta_y]
    end = begin + entries.width[entry, delta_y]
    first_tile = begin // TILE_SIZE
    span, delta_x = _expand((end - 1) // TILE_SIZE - first_tile + 1)
    tile_x = first_tile[span] + delta_x
    tile = (row[span] // TILE_SIZE) * tiles_x + tile_x
    start = torch.maximum(begin[span], tile_x * TILE_SIZE)
    stop = torch.minimum(end[span], (tile_x + 1) * TILE_SIZE)
    spans = torch.stack((entries.slot[entry[span]], row[span], start, stop - start), dim=1)
    counts = torch.bincount(tile, minlength=tiles_x * tiles_y)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(dim=0)))
    return TileJobs(offsets, spans[tile.argsort(stable=True)].to(torch.int32))


def pack_packets(slots, jobs, camera):
    size = TILE_SIZE
    assert size == 8
    tiles_x = (camera.width + size - 1) // size
    counts = jobs.offsets.diff()
    packet_counts = (counts + size - 1) // size
    end = packet_counts.cumsum(dim=0)
    begin = end - packet_counts
    ranges = torch.stack((begin, end), dim=1).to(torch.int32)
    packet_count = max(1, int(end[-1]))  # Keep the GM inputs allocated for empty scenes.
    geom = slots.screen.new_zeros((packet_count, 10, size))
    geom[:, 6:9, :] = 1.0
    meta = ranges.new_zeros((packet_count, 4, size))
    meta[:, 3, :] = NO_TRIANGLE

    tile = torch.repeat_interleave(torch.arange(len(counts), device=ranges.device), counts)
    index = torch.arange(len(jobs.spans), device=ranges.device) - jobs.offsets[tile]
    packet, lane = begin[tile] + index // size, index % size
    slot, y, start, width = jobs.spans.unbind(dim=1)
    slot = slot.long()
    x = start - (tile % tiles_x) * size
    y = y - (tile // tiles_x) * size
    geom[packet, :, lane] = torch.cat(
        (slots.screen[slot].flatten(1), slots.depth[slot], slots.inv_area[slot, None]), dim=1
    )
    meta[packet, :, lane] = torch.stack((y, x, x + width, slots.triangle[slot]), dim=1).int()
    return PacketInput(ranges, geom.flatten(0, 1), meta.flatten(0, 1), tiles_x)
