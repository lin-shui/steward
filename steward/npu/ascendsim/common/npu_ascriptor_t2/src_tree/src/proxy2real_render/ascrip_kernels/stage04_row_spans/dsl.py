"""Generate v23 four-row span entries from projected FP32 slots."""

import ascriptor.a2 as a

from ..batch_dsl import view_worker

from ..layout import ENTRY_BLOCK


SPAN_WRITE_BLOCK = 64
SCAN_BLOCK = 64


@a.func
def _count_slot_bands(slot_info, slot_extent, counts, slot_capacity, group_count, worker, workers):
    heights = a.alloc(a.i32, [1, ENTRY_BLOCK], space=a.Position.UB)
    result = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    slot_count = a.Min(a.load_scalar(slot_extent, index=(0, 0)), slot_capacity)
    with a.auto_sync():
        a.dup(result, 0, count=8)
        for group in range(worker, group_count, workers):
            start = group * ENTRY_BLOCK
            bands = a.cvt(0, a.i32)
            if start < slot_count:
                heights <<= slot_info[5:6, start:start + ENTRY_BLOCK]
                for lane in range(a.Min(ENTRY_BLOCK, slot_count - start)):
                    bh = a.load_scalar(heights, index=(0, lane))
                    bands = bands + ((bh + 3) >> 2)
            a.bar_all()
            a.store_scalar(result, bands, index=(0, 0))
            counts[group:group + 1, :] <<= result
            a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_count_slot_bands(
    slot_info: a.GM[a.i32, ("views", 6, 'slot_capacity')],
    slot_extent: a.GM[a.i32, ("views", 1, 8)],
    counts: a.GM[a.i32, ("views", 'group_count', 8)],
    slot_capacity: a.i32,
    group_count: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    _count_slot_bands(
        slot_info[view, :, :], slot_extent[view, :, :], counts[view, :, :], slot_capacity, group_count, worker,
        workers,
    )
    return counts


@a.func
def _scan_slot_bands(counts, group_ranges, entry_extent, group_count, entry_capacity):
    incoming = a.alloc(a.i32, [SCAN_BLOCK, 8], space=a.Position.UB)
    outgoing = a.alloc(a.i32, [SCAN_BLOCK, 8], space=a.Position.UB)
    result = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    offset = a.cvt(0, a.i32)
    candidates = a.cvt(0, a.i32)
    with a.auto_sync():
        a.dup(outgoing, 0, count=SCAN_BLOCK * 8, dst_blk_stride=1, dst_rep_stride=8)
        for base in range(0, group_count, SCAN_BLOCK):
            length = a.Min(SCAN_BLOCK, group_count - base)
            incoming[:length, :] <<= counts[base:base + length, :]
            a.bar_all()
            for lane in range(length):
                bands = a.load_scalar(incoming, index=(lane, 0))
                start = a.Min(offset, entry_capacity)
                offset = offset + (((bands + 7) >> 3) << 3)
                candidates = candidates + bands
                a.store_scalar(outgoing, start, index=(lane, 0))
                a.store_scalar(outgoing, a.Min(offset, entry_capacity), index=(lane, 1))
            a.bar_all()
            group_ranges[base:base + length, :] <<= outgoing[:length, :]
            a.bar_all()
        a.dup(result, 0, count=8)
        a.bar_all()
        a.store_scalar(result, offset, index=(0, 0))
        a.store_scalar(result, candidates, index=(0, 1))
        entry_extent <<= result


@a.kernel(mode="vec")
def robocasa_batch_scan_slot_bands(
    counts: a.GM[a.i32, ("views", 'group_count', 8)],
    group_ranges: a.GM[a.i32, ("views", 'group_count', 8)],
    entry_extent: a.GM[a.i32, ("views", 1, 8)],
    group_count: a.i32,
    entry_capacity: a.i32,
    views: a.i32,
):
    view = a.vec_id()
    if view < views:
        _scan_slot_bands(
            counts[view, :, :], group_ranges[view, :, :], entry_extent[view, :, :], group_count, entry_capacity,
        )
    return group_ranges, entry_extent


@a.func
def _edge(slope, value, margin, lo, hi, empty):
    if slope != 0.0:
        # The Ascend v23 span bounds agree with FP32 division. Rounding a
        # reciprocal before multiplication can cross a pixel-center threshold.
        boundary = a.scalar_div(-margin - value, slope)
        if slope > 0.0:
            lo = a.Max(lo, boundary)
        else:
            hi = a.Min(hi, boundary)
    elif value < -margin:
        empty = True
    return lo, hi, empty


@a.func
def _packed_row(ua, va, ub, vb, uc, vc, sign, s0, s1, s2, margin, tight,
                y, y_end, xmin, xmax):
    result = a.cvt(0, a.i32)
    if y < y_end:
        if tight:
            py = a.cvt(y, a.f32) + 0.5
            lo = a.cvt(-1e18, a.f32)
            hi = a.cvt(1e18, a.f32)
            empty = False
            lo, hi, empty = _edge(s0, sign * (ub * (vc - py) - uc * (vb - py)), margin, lo, hi, empty)
            lo, hi, empty = _edge(s1, sign * (uc * (va - py) - ua * (vc - py)), margin, lo, hi, empty)
            lo, hi, empty = _edge(s2, sign * (ua * (vb - py) - ub * (va - py)), margin, lo, hi, empty)
            if not empty:
                # Clamp to integer bbox limits before conversion. The adjacent
                # out-of-range endpoints preserve the empty-interval case.
                lower = a.Max(a.cvt(xmin, a.f32), a.Min(lo - 0.5, a.cvt(xmax + 1, a.f32)))
                upper = a.Min(a.cvt(xmax, a.f32), a.Max(hi - 0.5, a.cvt(xmin - 1, a.f32)))
                x0 = a.cvt(lower, a.i32)
                x1 = a.cvt(upper, a.i32)
                if a.cvt(x0, a.f32) < lower:
                    x0 = x0 + 1
                if a.cvt(x1, a.f32) > upper:
                    x1 = x1 - 1
                if x0 <= x1:
                    result = x0 | ((x1 - x0 + 1) << 16)
        else:
            result = xmin | ((xmax - xmin + 1) << 16)
    return result


@a.func
def _write_entries(out, stage, start, count):
    a.bar_all()
    out[:, start:start + count] <<= stage[:, :count]
    a.bar_all()


@a.func
def _emit_row_spans(
    slot_geometry, slot_info, group_ranges, slot_extent, entries, slot_capacity, group_count, max_side, worker,
    workers,
):
    geo = a.alloc(a.f32, [11, ENTRY_BLOCK], space=a.Position.UB)
    info = a.alloc(a.i32, [4, ENTRY_BLOCK], space=a.Position.UB)
    stage = a.alloc(a.i32, [6, SPAN_WRITE_BLOCK], space=a.Position.UB)
    slot_count = a.Min(a.load_scalar(slot_extent, index=(0, 0)), slot_capacity)
    with a.auto_sync():
        for group in range(worker, group_count, workers):
            begin = a.load_scalar(group_ranges, index=(group, 0))
            end = a.load_scalar(group_ranges, index=(group, 1))
            if begin < end:
                base = group * ENTRY_BLOCK
                live = a.Min(ENTRY_BLOCK, slot_count - base)
                geo <<= slot_geometry[:, base:base + ENTRY_BLOCK]
                info <<= slot_info[2:6, base:base + ENTRY_BLOCK]
                a.bar_all()
                cursor = begin
                used = a.cvt(0, a.i32)
                for lane in range(live):
                    ua = a.load_scalar(geo, index=(0, lane))
                    va = a.load_scalar(geo, index=(1, lane))
                    ub = a.load_scalar(geo, index=(2, lane))
                    vb = a.load_scalar(geo, index=(3, lane))
                    uc = a.load_scalar(geo, index=(4, lane))
                    vc = a.load_scalar(geo, index=(5, lane))
                    area = a.load_scalar(geo, index=(9, lane))
                    xmax_vertex = a.Max(a.Max(a.scalar_abs(ua), a.scalar_abs(ub)), a.scalar_abs(uc))
                    ymax_vertex = a.Max(a.Max(a.scalar_abs(va), a.scalar_abs(vb)), a.scalar_abs(vc))
                    d = (a.Max(xmax_vertex, ymax_vertex) + a.cvt(max_side, a.f32)) + 2.0
                    margin = 1e-10 * (a.scalar_abs(area) + d * d)
                    tight = a.scalar_abs(area) > 0.0 and margin < 1e30
                    sign = a.cvt(1.0 if area > 0.0 else -1.0, a.f32)
                    s0, s1, s2 = sign * (vb - vc), sign * (vc - va), sign * (va - vb)
                    xmin = a.load_scalar(info, index=(0, lane))
                    ymin = a.load_scalar(info, index=(1, lane))
                    xmax = xmin + a.load_scalar(info, index=(2, lane)) - 1
                    y_end = ymin + a.load_scalar(info, index=(3, lane))
                    for band in range(ymin, y_end, 4):
                        if cursor + used < end:
                            a.store_scalar(stage, base + lane, index=(0, used))
                            a.store_scalar(stage, band, index=(1, used))
                            for row in range(4):
                                packed = _packed_row(ua, va, ub, vb, uc, vc, sign, s0, s1, s2,
                                                     margin, tight, band + row,
                                                     y_end, xmin, xmax)
                                a.store_scalar(stage, packed, index=(2 + row, used))
                            used = used + 1
                            if used == SPAN_WRITE_BLOCK:
                                _write_entries(entries, stage, cursor, SPAN_WRITE_BLOCK)
                                cursor = cursor + SPAN_WRITE_BLOCK
                                used = a.cvt(0, a.i32)
                tail = end - cursor
                if tail > 0:
                    for lane in range(used, tail):
                        for field in a.unroll(6):
                            a.store_scalar(stage, 0, index=(field, lane))
                    _write_entries(entries, stage, cursor, tail)


@a.kernel(mode="vec")
def robocasa_batch_emit_row_spans(
    slot_geometry: a.GM[a.f32, ("views", 11, 'slot_capacity')],
    slot_info: a.GM[a.i32, ("views", 6, 'slot_capacity')],
    group_ranges: a.GM[a.i32, ("views", 'group_count', 8)],
    slot_extent: a.GM[a.i32, ("views", 1, 8)],
    entries: a.GM[a.i32, ("views", 6, 'entry_capacity')],
    slot_capacity: a.i32,
    group_count: a.i32,
    entry_capacity: a.i32,
    max_side: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    _emit_row_spans(
        slot_geometry[view, :, :], slot_info[view, :, :], group_ranges[view, :, :], slot_extent[view, :, :],
        entries[view, :, :], slot_capacity, group_count, max_side, worker, workers,
    )
    return entries
