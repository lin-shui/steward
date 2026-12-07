"""Sample the selected mip levels and write packed cold-view MODE1 RGB8."""

import ascriptor.a2 as a

from ..batch_dsl import view_worker

from ..layout import LOD_FIELDS, LOD_META, SHADE_BLOCK, SHADE_FIELDS, SHADE_META, SHADE_RAYS
from ..stage08_texture_lod.dsl import _lod_block, _lod_workspace


@a.func
def _floor_index(x):
    truncated = a.cvt(x, a.i64)
    if a.cvt(truncated, a.f32) > x:
        truncated = truncated - 1
    return truncated


@a.func
def _coordinate(index, size, wrap):
    result = a.Min(a.Max(index, 0), size - 1)
    if wrap:
        result = index
        if index < 0:
            result = index + size
        elif index >= size:
            result = index - size
    return result


@a.func
def _bilinear(buffer, i00, i01, i10, i11, ax, ay, channel):
    p00 = a.load_scalar(buffer, index=i00 + channel)
    p01 = a.load_scalar(buffer, index=i01 + channel)
    p10 = a.load_scalar(buffer, index=i10 + channel)
    p11 = a.load_scalar(buffer, index=i11 + channel)
    return (p00 * (1.0 - ax) + p01 * ax) * (1.0 - ay) + (p10 * (1.0 - ax) + p11 * ax) * ay


@a.func
def _sample_mip(buffer, texels, u, v, width, height, offset, wrap):
    red = a.cvt(0.0, a.f32)
    green = a.cvt(0.0, a.f32)
    blue = a.cvt(0.0, a.f32)
    invalid = 1
    if (u >= 0.0 and u <= 1.0 and v >= 0.0 and v <= 1.0
            and width > 0 and height > 0 and width < 2147483648 and height < 2147483648
            and width * height < 2147483648 and offset >= 0 and offset < texels):
        x = u * a.cvt(width, a.f32) - 0.5
        y = v * a.cvt(height, a.f32) - 0.5
        x0 = _floor_index(x)
        y0 = _floor_index(y)
        ax = x - a.cvt(x0, a.f32)
        ay = y - a.cvt(y0, a.f32)
        xa = _coordinate(x0, width, wrap)
        xb = _coordinate(x0 + 1, width, wrap)
        ya = _coordinate(y0, height, wrap)
        yb = _coordinate(y0 + 1, height, wrap)
        last = offset + a.Max(ya, yb) * width + a.Max(xa, xb)
        if last < texels:
            i00 = 3 * (offset + ya * width + xa)
            i01 = 3 * (offset + ya * width + xb)
            i10 = 3 * (offset + yb * width + xa)
            i11 = 3 * (offset + yb * width + xb)
            red = _bilinear(buffer, i00, i01, i10, i11, ax, ay, 0)
            green = _bilinear(buffer, i00, i01, i10, i11, ax, ay, 1)
            blue = _bilinear(buffer, i00, i01, i10, i11, ax, ay, 2)
            invalid = 0
    return red, green, blue, invalid


@a.func
def _quantize_mode1(albedo, light):
    value = a.cvt(0, a.i32)
    if albedo == albedo and light == light:
        material = a.cvt(a.Min(a.Max(albedo, 0.0), 1.0) * 255.0 + 0.5, a.i32)
        lit = a.Min(a.cvt(material, a.f32) * light, 255.0)
        value = a.cvt(lit + 0.5, a.i32)
    return a.cvt(value, a.u8)


@a.func
def _sample_block(floats, integers, atlas, rgb, status, packed, state, first, valid, group, texels):
    a.dup(state, 0, count=8)
    a.bar_all()
    invalid_texture = 0
    for lane in range(valid):
        red = a.load_scalar(floats, index=(0, lane))
        green = a.load_scalar(floats, index=(1, lane))
        blue = a.load_scalar(floats, index=(2, lane))
        if a.load_scalar(integers, index=(7, lane)) != 0:
            u = a.load_scalar(floats, index=(4, lane))
            v = a.load_scalar(floats, index=(5, lane))
            weight = a.load_scalar(floats, index=(6, lane))
            wrap = a.load_scalar(integers, index=(6, lane)) != 0
            low_r, low_g, low_b, invalid = _sample_mip(
                atlas, texels, u, v,
                a.load_scalar(integers, index=(1, lane)),
                a.load_scalar(integers, index=(0, lane)),
                a.load_scalar(integers, index=(2, lane)), wrap,
            )
            invalid_texture = a.Max(invalid_texture, invalid)
            high_r = a.cvt(0.0, a.f32)
            high_g = a.cvt(0.0, a.f32)
            high_b = a.cvt(0.0, a.f32)
            if weight != 0.0:
                high_r, high_g, high_b, invalid = _sample_mip(
                    atlas, texels, u, v,
                    a.load_scalar(integers, index=(4, lane)),
                    a.load_scalar(integers, index=(3, lane)),
                    a.load_scalar(integers, index=(5, lane)), wrap,
                )
                invalid_texture = a.Max(invalid_texture, invalid)
            remaining = 1.0 - weight
            red = (low_r * remaining + high_r * weight) * red
            green = (low_g * remaining + high_g * weight) * green
            blue = (low_b * remaining + high_b * weight) * blue

        out_r = a.cvt(0, a.u8)
        out_g = a.cvt(0, a.u8)
        out_b = a.cvt(0, a.u8)
        if a.load_scalar(integers, index=(8, lane)) != 0:
            light = a.load_scalar(floats, index=(3, lane))
            out_r = _quantize_mode1(red, light)
            out_g = _quantize_mode1(green, light)
            out_b = _quantize_mode1(blue, light)
        a.store_scalar(packed, out_r, index=(0, 3 * lane))
        a.store_scalar(packed, out_g, index=(0, 3 * lane + 1))
        a.store_scalar(packed, out_b, index=(0, 3 * lane + 2))

    a.store_scalar(state, invalid_texture, index=(0, 0))
    a.bar_all()
    a.ub_to_gm_pad(rgb[3 * first:3 * (first + valid)], packed, 1, 3 * valid, 0, 0)
    status[group:group + 1, :] <<= state
    a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_lod_sample(
    sf: a.GM[a.f32, ("views", SHADE_FIELDS + SHADE_RAYS, "pitch")],
    si: a.GM[a.i64, ("views", SHADE_META, "pitch")],
    mip_widths: a.GM[a.i64, ("mip_elements",)],
    mip_heights: a.GM[a.i64, ("mip_elements",)],
    mip_offsets: a.GM[a.i64, ("mip_elements",)],
    level_counts: a.GM[a.i64, ("slot_count",)],
    atlas: a.GM[a.f32, ("texture_elements",)],
    rgb: a.GM[a.u8, ("views", "rgb_pitch")],
    status: a.GM[a.i32, ("views", "blocks", 8)],
    pixels: a.i32,
    pitch: a.i32,
    blocks: a.i32,
    mip_elements: a.i32,
    slot_count: a.i32,
    mip_stride: a.i32,
    texture_elements: a.i64,
    rgb_elements: a.i32,
    rgb_pitch: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    workspaces, cache = _lod_workspace(mip_widths, mip_heights, mip_offsets, level_counts, mip_elements, slot_count)
    tables = (mip_widths, mip_heights, mip_offsets, level_counts)
    floats = a.alloc(a.f32, [LOD_FIELDS, SHADE_BLOCK], space=a.Position.UB)
    integers = a.alloc(a.i64, [LOD_META, SHADE_BLOCK], space=a.Position.UB)
    packed = a.alloc(a.u8, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    state = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    texels = texture_elements // 3
    features = sf[view, :SHADE_FIELDS, :]
    metadata = si[view, :, :]
    output = rgb[view, :rgb_elements]
    flags = status[view, :, :]
    for group in range(worker, blocks, workers):
        first = group * SHADE_BLOCK
        valid = a.Min(pixels - first, SHADE_BLOCK)
        _lod_block(features, metadata, tables, workspaces, cache, floats, integers, first, pixels, mip_stride)
        _sample_block(floats, integers, atlas, output, flags, packed, state, first, valid, group, texels)
    return rgb, status

@a.func
def _collect_frame_status(
    slot_extent, entry_extent, packet_status, chunk_extent, shading_status, sampling_status, summary, groups,
):
    batch = 64
    shading = a.alloc(a.i32, [batch, 8], space=a.Position.UB)
    sampling = a.alloc(a.i32, [batch, 8], space=a.Position.UB)
    result = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    shade_error = a.cvt(0, a.i32)
    texture_error = a.cvt(0, a.i32)
    for base in range(0, groups, batch):
        count = a.Min(batch, groups - base)
        shading[:count, :] <<= shading_status[base:base + count, :]
        sampling[:count, :] <<= sampling_status[base:base + count, :]
        a.bar_all()
        for group in range(count):
            shade_error = shade_error | a.load_scalar(shading, index=(group, 0))
            shade_error = shade_error | a.load_scalar(shading, index=(group, 1))
            texture_error = texture_error | a.load_scalar(sampling, index=(group, 0))
        a.bar_all()
    a.store_scalar(result, a.load_scalar(slot_extent, index=(0, 0)), index=(0, 0))
    a.store_scalar(result, a.load_scalar(entry_extent, index=(0, 0)), index=(0, 1))
    a.store_scalar(result, a.load_scalar(packet_status, index=(0, 0)), index=(0, 2))
    a.store_scalar(result, a.load_scalar(chunk_extent, index=(0, 0)), index=(0, 3))
    a.store_scalar(result, shade_error, index=(0, 4))
    a.store_scalar(result, texture_error, index=(0, 5))
    a.store_scalar(result, 0, index=(0, 6))
    a.store_scalar(result, 0, index=(0, 7))
    a.bar_all()
    summary <<= result
    a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_collect_frame_status(
    slot_extent: a.GM[a.i32, ("views", 1, 8)],
    entry_extent: a.GM[a.i32, ("views", 1, 8)],
    packet_status: a.GM[a.i32, ("views", 1, 8)],
    chunk_extent: a.GM[a.i32, ("views", 1, 8)],
    shading_status: a.GM[a.i32, ("views", 'groups', 8)],
    sampling_status: a.GM[a.i32, ("views", 'groups', 8)],
    summary: a.GM[a.i32, ("views", 1, 8)],
    groups: a.i32,
    views: a.i32,
):
    view = a.vec_id()
    if view < views:
        _collect_frame_status(
            slot_extent[view, :, :], entry_extent[view, :, :], packet_status[view, :, :],
            chunk_extent[view, :, :], shading_status[view, :, :], sampling_status[view, :, :],
            summary[view, :, :], groups,
        )
    return summary
