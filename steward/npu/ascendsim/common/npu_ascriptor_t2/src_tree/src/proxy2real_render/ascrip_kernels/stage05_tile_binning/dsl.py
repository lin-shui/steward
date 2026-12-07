"""Index, count, scan and pack device spans by tile row."""

import ascriptor.a2 as a

from ..batch_dsl import view_worker
from ..layout import (
    ENTRY_BLOCK, NO_TRIANGLE, ROW_INDEX_CAPACITY, ROW_INDEX_COUNT_BITS, ROW_INDEX_COUNT_MASK,
    TILE_COLUMNS, TILE_SIZE,
)


MAX_TILE_ROWS = (32768 + TILE_SIZE - 1) // TILE_SIZE
PACKETS_PER_WRITE = 4


@a.func
def _increase(counts, row):
    n = a.load_scalar(counts, index=(0, row))
    a.store_scalar(counts, n + 1, index=(0, row))


@a.func
def _append(cursors, lanes, row, lane):
    offset = a.load_scalar(cursors, index=(0, row))
    a.store_scalar(lanes, lane, index=(0, offset))
    a.store_scalar(cursors, offset + 1, index=(0, row))


@a.func
def _index_entry_blocks(entries, extent, directory, entry_lanes, entry_capacity, tiles_y, row_pitch, worker, workers):
    batch = a.alloc(a.i32, [5, ENTRY_BLOCK], space=a.Position.UB)
    owners = a.alloc(a.i32, [2, ENTRY_BLOCK], space=a.Position.UB)
    counts = a.alloc(a.i32, [1, MAX_TILE_ROWS], space=a.Position.UB)
    cursors = a.alloc(a.i32, [1, MAX_TILE_ROWS], space=a.Position.UB)
    ranges = a.alloc(a.i32, [1, MAX_TILE_ROWS], space=a.Position.UB)
    lanes = a.alloc(a.i32, [1, ROW_INDEX_CAPACITY], space=a.Position.UB)
    count = a.Min(a.load_scalar(extent, index=(0, 0)), entry_capacity)
    for group in range(worker, a.CeilDiv(count, ENTRY_BLOCK), workers):
        base = group * ENTRY_BLOCK
        live = a.Min(ENTRY_BLOCK, count - base)
        batch <<= entries[1:6, base:base + ENTRY_BLOCK]
        a.dup(counts, 0, count=row_pitch)
        a.bar_all()
        for lane in range(live):
            y0 = a.load_scalar(batch, index=(0, lane))
            first = tiles_y
            last = a.cvt(-1, a.i32)
            for r in a.unroll(4):
                y = y0 + r
                packed = a.load_scalar(batch, index=(1 + r, lane))
                if 0 <= y and y < tiles_y * TILE_SIZE and (packed >> 16) > 0:
                    row = y >> 3
                    first = a.Min(first, row)
                    last = a.Max(last, row)
            a.store_scalar(owners, first, index=(0, lane))
            a.store_scalar(owners, last, index=(1, lane))
            if last >= 0:
                _increase(counts, first)
                if last != first:
                    _increase(counts, last)

        # A band touches at most two rows. Prefix offsets are local to this block.
        offset = a.cvt(0, a.i32)
        for row in range(row_pitch):
            n = a.load_scalar(counts, index=(0, row))
            a.store_scalar(cursors, offset, index=(0, row))
            a.store_scalar(ranges, (offset << ROW_INDEX_COUNT_BITS) | n, index=(0, row))
            offset = offset + n
        for lane in range(live):
            first = a.load_scalar(owners, index=(0, lane))
            last = a.load_scalar(owners, index=(1, lane))
            if last >= 0:
                _append(cursors, lanes, first, lane)
                if last != first:
                    _append(cursors, lanes, last, lane)
        aligned = a.CeilDiv(offset, 8) * 8
        for lane in range(offset, aligned):
            a.store_scalar(lanes, 0, index=(0, lane))
        a.bar_all()
        directory[group:group + 1, :] <<= ranges[:, :row_pitch]
        if aligned > 0:
            entry_lanes[group:group + 1, :aligned] <<= lanes[:, :aligned]
        a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_index_tile_rows(
    entries: a.GM[a.i32, ("views", 6, "entry_capacity")],
    entry_extent: a.GM[a.i32, ("views", 1, 8)],
    directory: a.GM[a.i32, ("views", "index_blocks", "row_pitch")],
    entry_lanes: a.GM[a.i32, ("views", "index_blocks", ROW_INDEX_CAPACITY)],
    entry_capacity: a.i32,
    index_blocks: a.i32,
    tiles_y: a.i32,
    row_pitch: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    _index_entry_blocks(entries[view, :, :], entry_extent[view, :, :], directory[view, :, :],
                        entry_lanes[view, :, :], entry_capacity, tiles_y, row_pitch, worker, workers)
    return directory, entry_lanes


@a.func
def _stripe(work, groups, tiles_x):
    row = a.scalar_div(work, groups, rounding="trunc")
    first = (work - row * groups) * TILE_COLUMNS
    return row, first, a.Min(first + TILE_COLUMNS, tiles_x)


@a.func
def _span(packed, first_col, end_col):
    start = packed & 65535
    stop = start + (packed >> 16)
    begin = a.Max(first_col, start >> 3)
    end = a.Min(end_col, (stop + 7) >> 3)
    return start, stop, begin, end


@a.func
def _load_indexed_entries(entries, entry_lanes, batch, lanes, group, record, count):
    base = group * ENTRY_BLOCK
    start = record >> ROW_INDEX_COUNT_BITS
    aligned = (start >> 3) << 3
    end = a.CeilDiv(start + count, 8) * 8
    batch <<= entries[:, base:base + ENTRY_BLOCK]
    lanes[:, :end - aligned] <<= entry_lanes[group:group + 1, aligned:end]
    a.bar_all()
    return start - aligned


@a.func
def _count_tile_spans(entries, entry_extent, directory, entry_lanes, counts, entry_capacity, tiles_x, tiles_y,
                      worker, workers):
    hist = a.alloc(a.i32, [1, TILE_COLUMNS], space=a.Position.UB)
    batch = a.alloc(a.i32, [6, ENTRY_BLOCK], space=a.Position.UB)
    lanes = a.alloc(a.i32, [1, ROW_INDEX_CAPACITY], space=a.Position.UB)
    entry_count = a.Min(a.load_scalar(entry_extent, index=(0, 0)), entry_capacity)
    blocks = a.CeilDiv(entry_count, ENTRY_BLOCK)
    groups = a.CeilDiv(tiles_x, TILE_COLUMNS)
    for work in range(worker, tiles_y * groups, workers):
        row, first_col, end_col = _stripe(work, groups, tiles_x)
        row_y = row * 8
        a.dup(hist, 0, count=TILE_COLUMNS)
        for group in range(blocks):
            record = a.load_scalar(directory, index=(group, row))
            count = record & ROW_INDEX_COUNT_MASK
            if count > 0:
                first_lane = _load_indexed_entries(entries, entry_lanes, batch, lanes, group, record, count)
                for i in range(first_lane, first_lane + count):
                    q = a.load_scalar(lanes, index=(0, i))
                    y0 = a.load_scalar(batch, index=(1, q))
                    for r in a.unroll(4):
                        y = y0 + r
                        if row_y <= y and y < row_y + 8:
                            packed = a.load_scalar(batch, index=(2 + r, q))
                            start, stop, first, end = _span(packed, first_col, end_col)
                            if start < stop:
                                for col in range(first, end):
                                    k = col - first_col
                                    n = a.load_scalar(hist, index=(0, k))
                                    a.store_scalar(hist, n + 1, index=(0, k))
        a.bar_all()
        counts[row:row + 1, first_col:first_col + TILE_COLUMNS] <<= hist
        a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_count_tile_spans(
    entries: a.GM[a.i32, ("views", 6, 'entry_capacity')],
    entry_extent: a.GM[a.i32, ("views", 1, 8)],
    directory: a.GM[a.i32, ("views", "index_blocks", "row_pitch")],
    entry_lanes: a.GM[a.i32, ("views", "index_blocks", ROW_INDEX_CAPACITY)],
    counts: a.GM[a.i32, ("views", 'tiles_y', 'count_pitch')],
    entry_capacity: a.i32,
    index_blocks: a.i32,
    tiles_x: a.i32,
    tiles_y: a.i32,
    row_pitch: a.i32,
    count_pitch: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    _count_tile_spans(
        entries[view, :, :], entry_extent[view, :, :], directory[view, :, :], entry_lanes[view, :, :],
        counts[view, :, :], entry_capacity, tiles_x, tiles_y, worker, workers,
    )
    return counts


@a.func
def _scan_tile_packets(counts, ranges_flat, status, tiles_x, tiles_y, range_elements, packet_capacity):
    range_block = 512  # Two offsets for each of up to 256 tiles.
    tile_ranges = a.alloc(a.i32, [1, range_block], space=a.Position.UB)
    totals = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    packet = a.cvt(0, a.i32)
    span_total = a.cvt(0, a.i32)
    with a.auto_sync():
        for base in range(0, range_elements, range_block):
            length = a.Min(range_block, range_elements - base)
            for lane in range(length >> 1):
                tile = (base >> 1) + lane
                begin = a.Min(packet, packet_capacity)
                if tile < tiles_y * tiles_x:
                    row = a.scalar_div(tile, tiles_x, rounding="trunc")
                    col = tile - row * tiles_x
                    n = a.load_scalar(counts, index=(row, col))
                    packet = packet + ((n + 7) >> 3)
                    span_total = span_total + n
                a.store_scalar(tile_ranges, begin, index=(0, lane * 2))
                a.store_scalar(tile_ranges, a.Min(packet, packet_capacity), index=(0, lane * 2 + 1))
            a.bar_all()
            ranges_flat[:, base:base + length] <<= tile_ranges[:, :length]
            a.bar_all()
        a.dup(totals, 0, count=8)
        a.store_scalar(totals, packet, index=(0, 0))
        a.store_scalar(totals, span_total, index=(0, 1))
        status <<= totals


@a.kernel(mode="vec")
def robocasa_batch_scan_tile_packets(
    counts: a.GM[a.i32, ("views", 'tiles_y', 'count_pitch')],
    ranges_flat: a.GM[a.i32, ("views", 1, 'range_elements')],
    status: a.GM[a.i32, ("views", 1, 8)],
    tiles_x: a.i32,
    tiles_y: a.i32,
    count_pitch: a.i32,
    range_elements: a.i32,
    packet_capacity: a.i32,
    views: a.i32,
):
    view = a.vec_id()
    if view < views:
        _scan_tile_packets(
            counts[view, :, :], ranges_flat[view, :, :], status[view, :, :], tiles_x, tiles_y, range_elements,
            packet_capacity,
        )
    return ranges_flat, status


@a.func
def _flush(geometry, meta, gbuf, mbuf, buffer, packet, count):
    gp, mp = 10 * packet, 4 * packet
    gs, ms = 10 * buffer, 4 * buffer
    geometry_length, meta_length = 10 * count, 4 * count
    # The following scalar writes can reuse the same UB packet.
    a.bar_all()
    a.ub_to_gm_pad(geometry[gp:gp + geometry_length, :],
                   gbuf[gs:gs + geometry_length, :], 1, 8 * geometry_length, 0, 0)
    a.ub_to_gm_pad(meta[mp:mp + meta_length, :],
                   mbuf[ms:ms + meta_length, :], 1, 8 * meta_length, 0, 0)
    a.bar_all()


@a.func
def _pack_tile_spans(
    entries, slot_geometry, slot_ids, packet_ranges, entry_extent, directory, entry_lanes, geometry,
    span_meta, entry_capacity, tiles_x, tile_count, geometry_rows, worker, workers,
):
    batch = a.alloc(a.i32, [6, ENTRY_BLOCK], space=a.Position.UB)
    lanes = a.alloc(a.i32, [1, ROW_INDEX_CAPACITY], space=a.Position.UB)
    starts = a.alloc(a.i32, [1, TILE_COLUMNS], space=a.Position.UB)
    cursor = a.alloc(a.i32, [1, TILE_COLUMNS], space=a.Position.UB)
    gbuf = a.alloc(a.f32, [TILE_COLUMNS * PACKETS_PER_WRITE * 10, 8], space=a.Position.UB)
    mbuf = a.alloc(a.i32, [TILE_COLUMNS * PACKETS_PER_WRITE * 4, 8], space=a.Position.UB)
    gwords = gbuf.reframe((TILE_COLUMNS * PACKETS_PER_WRITE * 80,), strides_elements=(1,))
    mwords = mbuf.reframe((TILE_COLUMNS * PACKETS_PER_WRITE * 32,), strides_elements=(1,))
    entry_count = a.Min(a.load_scalar(entry_extent, index=(0, 0)), entry_capacity)
    blocks = a.CeilDiv(entry_count, ENTRY_BLOCK)
    groups = a.CeilDiv(tiles_x, TILE_COLUMNS)
    tiles_y = a.scalar_div(tile_count, tiles_x, rounding="trunc")
    limit = 8 * a.scalar_div(geometry_rows, 10, rounding="trunc")
    for work in range(worker, tiles_y * groups, workers):
        row, first_col, end_col = _stripe(work, groups, tiles_x)
        row_y = row * 8
        for col in range(first_col, end_col):
            offset = a.load_scalar(packet_ranges, index=(row * tiles_x + col, 0))
            a.store_scalar(starts, offset, index=(0, col - first_col))
            a.store_scalar(cursor, 8 * offset, index=(0, col - first_col))
        a.bar_all()
        for group in range(blocks):
            record = a.load_scalar(directory, index=(group, row))
            count = record & ROW_INDEX_COUNT_MASK
            if count > 0:
                first_lane = _load_indexed_entries(entries, entry_lanes, batch, lanes, group, record, count)
                for i in range(first_lane, first_lane + count):
                    q = a.load_scalar(lanes, index=(0, i))
                    y0 = a.load_scalar(batch, index=(1, q))
                    slot = a.load_scalar(batch, index=(0, q))
                    triangle = a.load_scalar(slot_ids, index=slot)
                    values = [
                        a.load_scalar(slot_geometry, index=(0, slot)),
                        a.load_scalar(slot_geometry, index=(1, slot)),
                        a.load_scalar(slot_geometry, index=(2, slot)),
                        a.load_scalar(slot_geometry, index=(3, slot)),
                        a.load_scalar(slot_geometry, index=(4, slot)),
                        a.load_scalar(slot_geometry, index=(5, slot)),
                        a.load_scalar(slot_geometry, index=(6, slot)),
                        a.load_scalar(slot_geometry, index=(7, slot)),
                        a.load_scalar(slot_geometry, index=(8, slot)),
                        a.load_scalar(slot_geometry, index=(10, slot)),
                    ]
                    local_y = y0 - row_y
                    for r in a.unroll(4):
                        y = local_y + r
                        if a.cvt(y, a.u32) < 8:
                            packed = a.load_scalar(batch, index=(2 + r, q))
                            if packed >= (1 << 16):
                                x0, x1, first, end = _span(packed, first_col, end_col)
                                for col in range(first, end):
                                    k = col - first_col
                                    position = a.load_scalar(cursor, index=(0, k))
                                    if position < limit:
                                        a.store_scalar(cursor, position + 1, index=(0, k))
                                        packet, lane = position >> 3, position & 7
                                        buffer = k * PACKETS_PER_WRITE + (packet & (PACKETS_PER_WRITE - 1))
                                        tile_x = col * 8
                                        lo = a.Max(x0 - tile_x, 0)
                                        hi = a.Min(x1 - tile_x, 8)
                                        geometry_lane = 80 * buffer + lane
                                        meta_lane = 32 * buffer + lane
                                        for field in a.unroll(10):
                                            a.store_scalar(gwords, values[field], index=geometry_lane + 8 * field)
                                        a.store_scalar(mwords, y, index=meta_lane)
                                        a.store_scalar(mwords, lo, index=meta_lane + 8)
                                        a.store_scalar(mwords, hi, index=meta_lane + 16)
                                        a.store_scalar(mwords, triangle, index=meta_lane + 24)
                                        if (position & (8 * PACKETS_PER_WRITE - 1)) == 8 * PACKETS_PER_WRITE - 1:
                                            start = a.load_scalar(starts, index=(0, k))
                                            first = a.Max(start, packet - (PACKETS_PER_WRITE - 1))
                                            buffer = k * PACKETS_PER_WRITE + (first & (PACKETS_PER_WRITE - 1))
                                            _flush(geometry, span_meta, gbuf, mbuf, buffer, first, packet + 1 - first)
        # Pad the final packet, then write the remaining packets for this tile.
        for col in range(first_col, end_col):
            k = col - first_col
            position = a.load_scalar(cursor, index=(0, k))
            packet, used = position >> 3, position & 7
            buffer = k * PACKETS_PER_WRITE + (packet & (PACKETS_PER_WRITE - 1))
            if used != 0:
                for lane in range(used, 8):
                    geometry_lane = 80 * buffer + lane
                    meta_lane = 32 * buffer + lane
                    for field in a.unroll(10):
                        pad = 1.0 if 6 <= field < 9 else 0.0
                        a.store_scalar(gwords, pad, index=geometry_lane + 8 * field)
                    a.store_scalar(mwords, 0, index=meta_lane)
                    a.store_scalar(mwords, 0, index=meta_lane + 8)
                    a.store_scalar(mwords, 0, index=meta_lane + 16)
                    a.store_scalar(mwords, NO_TRIANGLE, index=meta_lane + 24)
            end = packet + (1 if used != 0 else 0)
            start = a.load_scalar(starts, index=(0, k))
            first = a.Max(start, packet & ~(PACKETS_PER_WRITE - 1))
            if first < end:
                buffer = k * PACKETS_PER_WRITE + (first & (PACKETS_PER_WRITE - 1))
                _flush(geometry, span_meta, gbuf, mbuf, buffer, first, end - first)


@a.kernel(mode="vec")
def robocasa_batch_pack_tile_spans(
    entries: a.GM[a.i32, ("views", 6, 'entry_capacity')],
    slot_geometry: a.GM[a.f32, ("views", 11, 'slot_capacity')],
    slot_info: a.GM[a.i32, ("views", 6, 'slot_capacity')],
    ranges_flat: a.GM[a.i32, ("views", 1, 'range_elements')],
    entry_extent: a.GM[a.i32, ("views", 1, 8)],
    directory: a.GM[a.i32, ("views", "index_blocks", "row_pitch")],
    entry_lanes: a.GM[a.i32, ("views", "index_blocks", ROW_INDEX_CAPACITY)],
    geometry: a.GM[a.f32, ("views", 'geometry_rows', 8)],
    span_meta: a.GM[a.i32, ("views", 'span_rows', 8)],
    entry_capacity: a.i32,
    slot_capacity: a.i32,
    index_blocks: a.i32,
    row_pitch: a.i32,
    tiles_x: a.i32,
    tile_count: a.i32,
    geometry_rows: a.i32,
    span_rows: a.i32,
    range_elements: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    packet_ranges_view = ranges_flat[view, 0, :].reframe((tile_count, 2), strides_elements=(2, 1))
    _pack_tile_spans(
        entries[view, :, :], slot_geometry[view, :, :], slot_info[view, 0, :], packet_ranges_view,
        entry_extent[view, :, :], directory[view, :, :], entry_lanes[view, :, :], geometry[view, :, :],
        span_meta[view, :, :], entry_capacity, tiles_x, tile_count, geometry_rows, worker, workers,
    )
    return geometry, span_meta
