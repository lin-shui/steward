"""Select mip addresses and sampling coordinates for each prepared pixel."""

import ascriptor.a2 as a

from ..layout import SHADE_BLOCK, SHADE_META


MIP_CACHE_ELEMENTS = 2048
LN2 = 0.6931471805599453
MAX_FP32 = 3.4028234663852886e38


@a.func
def _table_value(table, cache, cache_ready, index):
    if cache_ready:
        value = a.load_scalar(cache, index=(0, index))
    else:
        value = a.load_scalar(table, index=index)
    return value


@a.func
def _footprint(out, uv, neighbor, sizes, work):
    x, y = work[0, :], work[1, :]
    a.sub(x, uv[neighbor, :], uv[0, :], count=SHADE_BLOCK)
    a.sub(y, uv[neighbor + 1, :], uv[1, :], count=SHADE_BLOCK)
    a.bar_v()
    a.mul(x, x, sizes[0, :], count=SHADE_BLOCK)
    a.mul(y, y, sizes[1, :], count=SHADE_BLOCK)
    a.bar_v()
    a.mul(x, x, x, count=SHADE_BLOCK)
    a.mul(y, y, y, count=SHADE_BLOCK)
    a.bar_v()
    a.add(out, x, y, count=SHADE_BLOCK)
    a.bar_v()
    a.sqrt(out, out, count=SHADE_BLOCK)
    a.bar_v()


@a.func
def _wrap_coordinate(x):
    # FP32 coordinates at or above this magnitude are already integral.
    residual = x - x
    if x > -8388608.0 and x < 8388608.0:
        i = a.cvt(x, a.i32)
        if a.cvt(i, a.f32) > x:
            i = i - 1
        residual = x - a.cvt(i, a.f32)
    return residual


@a.func
def _lod_workspace(mip_widths, mip_heights, mip_offsets, level_counts, mip_elements, slot_count):
    uv = a.alloc(a.f32, [6, SHADE_BLOCK], space=a.Position.UB)
    info = a.alloc(a.i64, [SHADE_META, SHADE_BLOCK], space=a.Position.UB)
    bases = a.alloc(a.i64, [2, SHADE_BLOCK], space=a.Position.UB)
    sizes = a.alloc(a.f32, [2, SHADE_BLOCK], space=a.Position.UB)
    footprints = a.alloc(a.f32, [2, SHADE_BLOCK], space=a.Position.UB)
    lod = a.alloc(a.f32, [1, SHADE_BLOCK], space=a.Position.UB)
    ln2 = a.alloc(a.f32, [1, SHADE_BLOCK], space=a.Position.UB)
    work = a.alloc(a.f32, [2, SHADE_BLOCK], space=a.Position.UB)
    widths = a.alloc(a.i64, [1, MIP_CACHE_ELEMENTS], space=a.Position.UB)
    heights = a.alloc(a.i64, [1, MIP_CACHE_ELEMENTS], space=a.Position.UB)
    offsets = a.alloc(a.i64, [1, MIP_CACHE_ELEMENTS], space=a.Position.UB)
    levels = a.alloc(a.i64, [1, MIP_CACHE_ELEMENTS], space=a.Position.UB)
    cache_ready = mip_elements <= MIP_CACHE_ELEMENTS
    if cache_ready:
        a.gm_to_ub_pad(widths, mip_widths, 1, mip_elements, 0, 0)
        a.gm_to_ub_pad(heights, mip_heights, 1, mip_elements, 0, 0)
        a.gm_to_ub_pad(offsets, mip_offsets, 1, mip_elements, 0, 0)
        a.gm_to_ub_pad(levels, level_counts, 1, slot_count, 0, 0)
    a.dup(ln2, LN2, count=SHADE_BLOCK)
    a.bar_all()
    return (uv, info, bases, sizes, footprints, lod, ln2, work), (widths, heights, offsets, levels, cache_ready)


@a.func
def _lod_block(sf, si, tables, workspaces, cache, floats, integers, first, pixels, mip_stride):
    mip_widths, mip_heights, mip_offsets, level_counts = tables
    uv, info, bases, sizes, footprints, lod, ln2, work = workspaces
    widths, heights, offsets, levels, cache_ready = cache
    end = first + SHADE_BLOCK
    floats[:4, :] <<= sf[:4, first:end]
    uv <<= sf[4:, first:end]
    info <<= si[:, first:end]
    a.bar_all()
    for lane in range(SHADE_BLOCK):
        index = a.cvt(0, a.i64)
        last = a.cvt(0, a.i64)
        width = a.cvt(1, a.i64)
        height = a.cvt(1, a.i64)
        if first + lane < pixels and a.load_scalar(info, index=(1, lane)) != 0:
            slot = a.load_scalar(info, index=(0, lane))
            index = slot * mip_stride
            width = _table_value(mip_widths, widths, cache_ready, index)
            height = _table_value(mip_heights, heights, cache_ready, index)
            last = _table_value(level_counts, levels, cache_ready, slot) - 1
        a.store_scalar(bases, index, index=(0, lane))
        a.store_scalar(bases, last, index=(1, lane))
        a.store_scalar(sizes, a.cvt(width, a.f32), index=(0, lane))
        a.store_scalar(sizes, a.cvt(height, a.f32), index=(1, lane))
    a.bar_all()

    _footprint(footprints[0, :], uv, 2, sizes, work)
    _footprint(footprints[1, :], uv, 4, sizes, work)
    a.bar_all()
    for lane in range(SHADE_BLOCK):
        rho_x = a.load_scalar(footprints, index=(0, lane))
        rho_y = a.load_scalar(footprints, index=(1, lane))
        rho = rho_x
        if rho_x != rho_x or rho_y > rho_x:
            rho = rho_y
        if rho != rho:
            rho = 1.0
        elif rho > MAX_FP32:
            rho = 1e6
        a.store_scalar(lod, a.Max(rho, 1.0), index=(0, lane))
    a.bar_all()

    # v23 lowers log2 to a natural logarithm followed by FP32 division.
    a.ln(lod, lod, count=SHADE_BLOCK)
    a.bar_v()
    a.div(lod, lod, ln2, count=SHADE_BLOCK)
    a.bar_all()
    for lane in range(SHADE_BLOCK):
        last = a.load_scalar(bases, index=(1, lane))
        selected = a.Min(a.Max(a.load_scalar(lod, index=(0, lane)), 0.0), a.cvt(last, a.f32))
        lo = a.cvt(selected, a.i64)
        hi = a.Min(lo + 1, last)
        a.store_scalar(floats, selected - a.cvt(lo, a.f32), index=(6, lane))
        wrap = a.load_scalar(info, index=(2, lane)) == 0
        for axis in a.unroll(2):
            uv0 = a.load_scalar(uv, index=(axis, lane))
            out = a.Min(a.Max(uv0, 0.0), 1.0)
            if wrap:
                out = _wrap_coordinate(uv0)
            a.store_scalar(floats, out, index=(4 + axis, lane))

        base = a.load_scalar(bases, index=(0, lane))
        textured = first + lane < pixels and a.load_scalar(info, index=(1, lane)) != 0
        for k in a.unroll(2):
            width = a.cvt(1, a.i64)
            height = a.cvt(1, a.i64)
            offset = a.cvt(0, a.i64)
            if textured:
                mip = base + (lo if k == 0 else hi)
                width = _table_value(mip_widths, widths, cache_ready, mip)
                height = _table_value(mip_heights, heights, cache_ready, mip)
                offset = _table_value(mip_offsets, offsets, cache_ready, mip)
            a.store_scalar(integers, height, index=(3 * k, lane))
            a.store_scalar(integers, width, index=(3 * k + 1, lane))
            a.store_scalar(integers, offset, index=(3 * k + 2, lane))
        a.store_scalar(integers, a.cvt(wrap, a.i64), index=(6, lane))
        a.store_scalar(integers, a.cvt(textured, a.i64), index=(7, lane))
        active = a.load_scalar(info, index=(3, lane)) != 0
        a.store_scalar(integers, a.cvt(active, a.i64), index=(8, lane))

    a.bar_all()
