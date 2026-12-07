"""A2 tile-owned rasterization of packets of eight row spans."""

import ascriptor.a2 as a

from ..batch_dsl import view_worker

from ..layout import INFINITE_DEPTH_BITS, NO_TRIANGLE


DEPTH_SCALE = 1 << 32
TRIANGLE_BIAS = 1 << 31
EMPTY_KEY = INFINITE_DEPTH_BITS * DEPTH_SCALE + NO_TRIANGLE + TRIANGLE_BIAS
RASTER_PACKET_BATCH = 4


@a.func
def _raster_workspace():
    ys = a.alloc(a.f32, [1, 8], space=a.Position.UB)
    ax = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    ay = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    bx = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    by = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    cx = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    cy = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    scratch = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    w0 = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    w1 = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    w2 = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    coverage = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    coverage_bits = a.alloc(a.u8, [1, 32], space=a.Position.UB)
    ones = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    depth = a.alloc(a.f32, [1, 64], space=a.Position.UB)
    a.dup(ones, 1.0, count=64)
    return ys, ax, ay, bx, by, cx, cy, scratch, w0, w1, w2, coverage, coverage_bits, ones, depth


@a.func
def _tile_centers(xs, tile_x):
    for x in a.unroll(8):
        a.store_scalar(xs, a.cvt(tile_x + x, a.f32) + 0.5, index=(0, x))


@a.func
def _weighted_inverse_depth(out, z, ones, reciprocal_first):
    if reciprocal_first:
        # RTfast rounds the reciprocal to FP32 before weighting it.
        a.div(z, ones, z, count=64)
        a.mul(out, out, z, count=64)
    else:
        a.div(out, out, z, count=64)


@a.func
def _merge_workspace():
    masks = a.alloc(a.u8, [4, 32], space=a.Position.UB)
    addr = a.alloc(a.u32, [1, 8], space=a.Position.UB)
    ids = a.alloc(a.i32, [1, 64], space=a.Position.UB)
    next_depth = a.alloc(a.i32, [1, 64], space=a.Position.UB)
    next_ids = a.alloc(a.i32, [1, 64], space=a.Position.UB)
    return masks, addr, ids, next_depth, next_ids


@a.func
def _merge_winners(meta, bits, coverage_bits, best_depth, best_ids, merge):
    masks, addr, ids, next_depth, next_ids = merge
    a.bar_all()
    pairs = meta.reinterpret(a.u64)
    aligned = True
    for i in a.unroll(4):
        row_pair = (2 * i) + ((2 * i + 1) << 32)
        aligned = aligned and a.load_scalar(pairs, index=(0, i)) == a.cvt(row_pair, a.u64)
    if aligned:
        full = True
        for i in a.unroll(4):
            full = (full and a.load_scalar(pairs, index=(1, i)) == 0
                    and a.load_scalar(pairs, index=(2, i)) == a.cvt(8 + (8 << 32), a.u64))
        spans = ~a.cvt(0, a.u64)
        if not full:
            spans = a.cvt(0, a.u64)
            for row in range(8):
                lo = a.load_scalar(meta, index=(1, row))
                hi = a.load_scalar(meta, index=(2, row))
                row_bits = (255 << lo) & ((1 << hi) - 1)
                spans = spans | (a.cvt(row_bits, a.u64) << (8 * row))
        live = spans & a.load_scalar(coverage_bits.reinterpret(a.u64), index=(0, 0))
        if live != 0:
            a.brcb(ids.reinterpret(a.f32), meta[3:4, :].reinterpret(a.f32),
                   repeat=1, dst_blk_stride=1, dst_rep_stride=8)
            a.bar_v()
            a.compare(masks[0, :], bits.reinterpret(a.f32), best_depth.reinterpret(a.f32),
                      a.CompareMode.LT, repeat=1)
            a.compare(masks[1, :], bits, best_depth, a.CompareMode.EQ, repeat=1)
            a.compare(masks[2, :], ids, best_ids, a.CompareMode.EQ, repeat=1)
            a.bar_all()
            words = masks.reinterpret(a.u64)
            wins = live & a.load_scalar(words, index=(0, 0))
            ties = live & a.load_scalar(words, index=(1, 0)) & ~a.load_scalar(words, index=(2, 0))
            if ties != 0:
                for row in range(8):
                    row_ties = (ties >> (8 * row)) & a.cvt(255, a.u64)
                    if row_ties != 0:
                        tid = a.load_scalar(meta, index=(3, row))
                        for x in a.unroll(8):
                            col = 8 * row + x
                            if row_ties & a.cvt(1 << x, a.u64):
                                if tid < a.load_scalar(best_ids, index=(0, col)):
                                    wins = wins | (a.cvt(1, a.u64) << col)
            if wins != 0:
                a.store_scalar(words, wins, index=(3, 0))
                a.bar_all()
                a.select(next_depth.reinterpret(a.f32), masks[3, :], bits.reinterpret(a.f32),
                         best_depth.reinterpret(a.f32), a.SelectMode.TENSOR_TENSOR, repeat=1, tmp_addr_buf=addr)
                a.select(next_ids.reinterpret(a.f32), masks[3, :], ids.reinterpret(a.f32),
                         best_ids.reinterpret(a.f32), a.SelectMode.TENSOR_TENSOR, repeat=1, tmp_addr_buf=addr)
                a.bar_all()
                best_depth <<= next_depth
                best_ids <<= next_ids
    else:
        for span in range(8):
            x0 = a.load_scalar(meta, index=(1, span))
            x1 = a.load_scalar(meta, index=(2, span))
            hits = a.cvt(a.load_scalar(coverage_bits, index=(0, span)), a.i32) & (255 << x0) & ((1 << x1) - 1)
            if hits != 0:
                row = a.load_scalar(meta, index=(0, span)) * 8
                tid = a.load_scalar(meta, index=(3, span))
                for x in a.unroll(8):
                    if hits & (1 << x):
                        pixel = row + x
                        z = a.load_scalar(bits, index=(0, span * 8 + x))
                        depth = a.load_scalar(best_depth, index=(0, pixel))
                        if z < depth or (z == depth and tid < a.load_scalar(best_ids, index=(0, pixel))):
                            a.store_scalar(best_depth, z, index=(0, pixel))
                            a.store_scalar(best_ids, tid, index=(0, pixel))

    a.bar_all()


@a.func
def _write_robo_tile(depth_bits, triangle, best_depth, best_ids, depth64, offsets, tile_x, tile_y, width, height):
    # Positive FP32 depth bits fit in the low word of the int64 output.
    words = depth64.reinterpret(a.i32).reframe((1, 128), strides_elements=(128, 1))
    a.gather(words, best_depth, offsets, repeat=2)
    a.bar_all()
    cols = a.Min(8, width - tile_x)
    rows = a.Min(8, height - tile_y)
    a.ub_to_gm_pad(depth_bits[tile_y:tile_y + rows, tile_x:tile_x + cols],
                   depth64, rows, cols, 1 if cols <= 4 else 0, width - cols)
    a.ub_to_gm_pad(triangle[tile_y:tile_y + rows, tile_x:tile_x + cols],
                   best_ids, rows, cols, 0, width - cols)


@a.func
def _packet_depths(geom, meta, xs, workspace, tile_y, reciprocal_first):
    ys, ax, ay, bx, by, cx, cy, scratch, w0, w1, w2, coverage, coverage_bits, ones, depth = workspace
    bits = depth.reinterpret(a.i32)
    a.cast(ys, meta[0:1, :], count=8)
    a.adds(ys, ys, a.cvt(tile_y, a.f32) + 0.5, count=8)

    # One 64-lane vector covers eight pixels for each of eight spans.
    a.brcb(ax, geom[0:1, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    a.brcb(ay, geom[1:2, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    a.brcb(bx, geom[2:3, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    a.brcb(by, geom[3:4, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    a.brcb(cx, geom[4:5, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    a.brcb(cy, geom[5:6, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    a.sub(ax, ax, xs, repeat=1, src2_blk_stride=0)
    a.sub(bx, bx, xs, repeat=1, src2_blk_stride=0)
    a.sub(cx, cx, xs, repeat=1, src2_blk_stride=0)
    a.brcb(scratch, ys, repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    a.sub(ay, ay, scratch, count=64)
    a.sub(by, by, scratch, count=64)
    a.sub(cy, cy, scratch, count=64)

    a.mul(w0, bx, cy, count=64)
    a.mul(scratch, cx, by, count=64)
    a.sub(w0, w0, scratch, count=64)
    a.mul(w1, cx, ay, count=64)
    a.mul(scratch, ax, cy, count=64)
    a.sub(w1, w1, scratch, count=64)
    a.brcb(scratch, geom[9:10, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    a.mul(w0, w0, scratch, count=64)
    a.mul(w1, w1, scratch, count=64)
    a.sub(w2, ones, w0, count=64)
    a.sub(w2, w2, w1, count=64)
    a.vmin(coverage, w0, w1, count=64)
    a.vmin(coverage, coverage, w2, count=64)
    a.compare_scalar(coverage_bits, coverage, 0.0, a.CompareMode.GE, repeat=1)

    a.brcb(scratch, geom[6:7, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    _weighted_inverse_depth(w0, scratch, ones, reciprocal_first)
    a.brcb(scratch, geom[7:8, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    _weighted_inverse_depth(w1, scratch, ones, reciprocal_first)
    a.brcb(scratch, geom[8:9, :], repeat=1, dst_blk_stride=1, dst_rep_stride=8)
    _weighted_inverse_depth(w2, scratch, ones, reciprocal_first)
    a.add(w0, w0, w1, count=64)
    a.add(w0, w0, w2, count=64)
    a.div(depth, ones, w0, count=64)

    return bits, coverage_bits


@a.func
def _raster_packet(geom, meta, best, xs, workspace, tile_y, reciprocal_first):
    bits, coverage_bits = _packet_depths(geom, meta, xs, workspace, tile_y, reciprocal_first)
    # Each byte selects the pixels covered by one span.
    for span in range(8):
        x0 = a.load_scalar(meta, index=(1, span))
        x1 = a.load_scalar(meta, index=(2, span))
        hits = a.cvt(a.load_scalar(coverage_bits, index=(0, span)), a.i32)
        hits = hits & (255 << x0) & ((1 << x1) - 1)
        if hits != 0:
            row = a.load_scalar(meta, index=(0, span)) * 8
            tid = a.cvt(a.load_scalar(meta, index=(3, span)), a.i64) + TRIANGLE_BIAS
            for x in a.unroll(8):
                if (hits & (1 << x)) != 0:
                    pixel = row + x
                    z = a.load_scalar(bits, index=(0, span * 8 + x))
                    # Bias the low word so signed triangle IDs keep their order.
                    candidate = a.cvt(z, a.i64) * DEPTH_SCALE + tid
                    if candidate < a.load_scalar(best, index=(0, pixel)):
                        a.store_scalar(best, candidate, index=(0, pixel))


@a.func
def _write_linear_tile(depth_bits, triangle, best, best_id, depth64, tile_x, tile_y, width, height):
    cols = a.Min(8, width - tile_x)
    rows = a.Min(8, height - tile_y)
    # Wait for the preceding tile's DMA before reusing its output buffers.
    a.bar_all()
    for row in range(rows):
        for col in range(cols):
            lane = row * 8 + col
            key = a.load_scalar(best, index=(0, lane))
            a.store_scalar(depth64, key >> 32, index=(row, col))
            tid = (key & (DEPTH_SCALE - 1)) - TRIANGLE_BIAS
            a.store_scalar(best_id, a.cvt(tid, a.i32), index=(0, lane))
    depth_gap = 1 if cols <= 4 else 0
    a.ub_to_gm_pad(depth_bits[tile_y:tile_y + rows, tile_x:tile_x + cols],
                   depth64, rows, cols, depth_gap, width - cols)
    a.ub_to_gm_pad(triangle[tile_y:tile_y + rows, tile_x:tile_x + cols],
                   best_id, rows, cols, 0, width - cols)


@a.func
def _raster_tiles(packet_ranges, geometry, span_meta, depth_bits, triangle, tile_count, tiles_x,
                  width, height, worker, workers, reciprocal_first):
    # Geometry rows are u0,v0,u1,v1,u2,v2,z0,z1,z2,inv_area.
    geom = a.alloc(a.f32, [10, 8], space=a.Position.UB)
    meta = a.alloc(a.i32, [4, 8], space=a.Position.UB)
    xs = a.alloc(a.f32, [1, 8], space=a.Position.UB)
    best = a.alloc(a.i64, [1, 64], space=a.Position.UB)
    empty = a.alloc(a.i64, [1, 64], space=a.Position.UB)
    best_id = a.alloc(a.i32, [1, 64], space=a.Position.UB)
    depth64 = a.alloc(a.i64, [8, 8], space=a.Position.UB)
    tiles_per_work = 1
    if width % 8 != 0:
        # A whole tile row has one owner when image rows share DMA blocks.
        tiles_per_work = tiles_x

    with a.auto_sync():
        workspace = _raster_workspace()
        for lane in range(64):
            a.store_scalar(empty, EMPTY_KEY, index=(0, lane))
        for work in range(worker, tile_count // tiles_per_work, workers):
            for local_tile in range(tiles_per_work):
                tile = work * tiles_per_work + local_tile
                tile_x = (tile % tiles_x) * 8
                tile_y = (tile // tiles_x) * 8
                _tile_centers(xs, tile_x)
                best <<= empty
                begin = a.load_scalar(packet_ranges, index=(tile, 0))
                end = a.load_scalar(packet_ranges, index=(tile, 1))
                for packet in range(begin, end):
                    g = packet * 10
                    m = packet * 4
                    geom <<= geometry[g:g + 10, :]
                    meta <<= span_meta[m:m + 4, :]
                    _raster_packet(geom, meta, best, xs, workspace, tile_y, reciprocal_first)
                _write_linear_tile(depth_bits, triangle, best, best_id, depth64, tile_x, tile_y, width, height)


@a.func
def _raster_robo_tiles(packet_ranges, geometry, span_meta, depth_bits, triangle, tile_count, tiles_x,
                       width, height, worker, workers):
    geometry_ub = a.alloc(a.f32, [10 * RASTER_PACKET_BATCH, 8], space=a.Position.UB)
    meta_ub = a.alloc(a.i32, [4 * RASTER_PACKET_BATCH, 8], space=a.Position.UB)
    xs = a.alloc(a.f32, [1, 8], space=a.Position.UB)
    best = a.alloc(a.i32, [1, 72], space=a.Position.UB)
    best_id = a.alloc(a.i32, [1, 64], space=a.Position.UB)
    depth_offsets = a.alloc(a.u32, [1, 128], space=a.Position.UB)
    depth64 = a.alloc(a.i64, [8, 8], space=a.Position.UB)
    workspace = _raster_workspace()
    merge = _merge_workspace()
    for word in range(128):
        a.store_scalar(depth_offsets, a.cvt(256 if word % 2 != 0 else 4 * (word // 2), a.u32),
                       index=(0, word))
    a.store_scalar(best, 0, index=(0, 64))
    a.bar_all()
    tiles_per_work = 1 if width % 8 == 0 else tiles_x
    for work in range(worker, tile_count // tiles_per_work, workers):
        for local_tile in range(tiles_per_work):
            tile = work * tiles_per_work + local_tile
            tile_x = (tile % tiles_x) * 8
            tile_y = (tile // tiles_x) * 8
            _tile_centers(xs, tile_x)
            a.dup(best[:, :64], INFINITE_DEPTH_BITS, count=64)
            a.dup(best_id, NO_TRIANGLE, count=64)
            a.bar_all()
            begin = a.load_scalar(packet_ranges, index=(tile, 0))
            end = a.load_scalar(packet_ranges, index=(tile, 1))
            for packet in range(begin, end, RASTER_PACKET_BATCH):
                count = a.Min(RASTER_PACKET_BATCH, end - packet)
                g = packet * 10
                m = packet * 4
                geometry_ub[:count * 10, :] <<= geometry[g:g + count * 10, :]
                meta_ub[:count * 4, :] <<= span_meta[m:m + count * 4, :]
                a.bar_all()
                for item in range(count):
                    geom = geometry_ub[item * 10:item * 10 + 10, :]
                    meta = meta_ub[item * 4:item * 4 + 4, :]
                    with a.auto_sync():
                        _packet_depths(geom, meta, xs, workspace, tile_y, True)
                    _merge_winners(meta, workspace[14].reinterpret(a.i32), workspace[12],
                                   best[:, :64], best_id, merge)
            _write_robo_tile(depth_bits, triangle, best, best_id, depth64, depth_offsets,
                             tile_x, tile_y, width, height)
            a.bar_all()


@a.func
def _raster_linear_views(ranges_flat, geometry, span_meta, depth_bits, triangle,
                         tile_count, tiles_x, height, width, views, reciprocal_first):
    view, worker, workers = view_worker(views)
    packet_ranges_view = ranges_flat[view, 0, :].reframe((tile_count, 2), strides_elements=(2, 1))
    depth_bits_view = depth_bits[view, :].reframe((height, width), strides_elements=(width, 1))
    triangle_view = triangle[view, :].reframe((height, width), strides_elements=(width, 1))
    if reciprocal_first:
        _raster_robo_tiles(
            packet_ranges_view, geometry[view, :, :], span_meta[view, :, :], depth_bits_view, triangle_view,
            tile_count, tiles_x, width, height, worker, workers,
        )
    else:
        _raster_tiles(
            packet_ranges_view, geometry[view, :, :], span_meta[view, :, :], depth_bits_view, triangle_view,
            tile_count, tiles_x, width, height, worker, workers, False,
        )


@a.kernel(mode="vec")
def robocasa_batch_raster_tiles_linear(
    ranges_flat: a.GM[a.i32, ("views", 1, 'range_elements')],
    geometry: a.GM[a.f32, ("views", 'geometry_rows', 8)],
    span_meta: a.GM[a.i32, ("views", 'span_rows', 8)],
    depth_bits: a.GM[a.i64, ("views", 'pixel_pitch',)],
    triangle: a.GM[a.i32, ("views", 'pixel_pitch',)],
    tile_count: a.i32,
    tiles_x: a.i32,
    geometry_rows: a.i32,
    span_rows: a.i32,
    height: a.i32,
    width: a.i32,
    range_elements: a.i32,
    pixel_pitch: a.i32,
    views: a.i32,
):
    _raster_linear_views(
        ranges_flat, geometry, span_meta, depth_bits, triangle, tile_count, tiles_x, height, width, views, False,
    )
    return depth_bits, triangle


@a.kernel(mode="vec")
def robo_twin_batch_raster_tiles_linear(
    ranges_flat: a.GM[a.i32, ("views", 1, 'range_elements')],
    geometry: a.GM[a.f32, ("views", 'geometry_rows', 8)],
    span_meta: a.GM[a.i32, ("views", 'span_rows', 8)],
    depth_bits: a.GM[a.i64, ("views", 'pixel_pitch',)],
    triangle: a.GM[a.i32, ("views", 'pixel_pitch',)],
    tile_count: a.i32,
    tiles_x: a.i32,
    geometry_rows: a.i32,
    span_rows: a.i32,
    height: a.i32,
    width: a.i32,
    range_elements: a.i32,
    pixel_pitch: a.i32,
    views: a.i32,
):
    _raster_linear_views(
        ranges_flat, geometry, span_meta, depth_bits, triangle, tile_count, tiles_x, height, width, views, True,
    )
    return depth_bits, triangle
