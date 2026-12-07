"""Fuse SAPIEN textured-clay shading, LOD and sampling on the device."""

import ascriptor.a2 as a

from ..batch_dsl import view_worker
from ..layout import NO_TRIANGLE, SAPIEN2, SAPIEN_MATERIAL_FIELDS, SHADE_BLOCK
from ..stage07_shade_prepare.dsl import _light
from ..stage08_texture_lod.dsl import LN2, _wrap_coordinate
from .dsl import _bilinear, _sample_mip


RECT_FLOATS = 4096


@a.func
def _dot(left, right):
    return (left[0] * right[0] + left[1] * right[1]) + left[2] * right[2]


@a.func
def _cross(left, right):
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


@a.func
def _point(vertices, vertex):
    return (
        a.load_scalar(vertices, index=(vertex, 0)),
        a.load_scalar(vertices, index=(vertex, 1)),
        a.load_scalar(vertices, index=(vertex, 2)),
    )


@a.func
def _subtract(left, right):
    return left[0] - right[0], left[1] - right[1], left[2] - right[2]


@a.func
def _plane_depth(normal, origin_dot, rx, ry):
    denominator = _dot(normal, (rx, ry, a.cvt(1.0, a.f32)))
    return origin_dot / (denominator if a.scalar_abs(denominator) > 1e-30 else 1.0)


@a.func
def _bary(rx, ry, depth, bary_u, bary_v, origin, area_squared, min_area):
    b = a.cvt(1.0 / 3.0, a.f32)
    c = a.cvt(1.0 / 3.0, a.f32)
    if area_squared > min_area:
        delta = (rx * depth - origin[0], ry * depth - origin[1], depth - origin[2])
        b = _dot(delta, bary_u) / area_squared
        c = _dot(delta, bary_v) / area_squared
    return b, c


@a.func
def _uv(attributes, tid, b, c):
    b = a.Min(a.Max(b, 0.0), 1.0)
    c = a.Min(a.Max(c, 0.0), 1.0)
    w = a.Min(a.Max((1.0 - b) - c, 0.0), 1.0)
    u = (w * a.load_scalar(attributes, index=(tid, 6)) + b * a.load_scalar(attributes, index=(tid, 8)))
    v = (w * a.load_scalar(attributes, index=(tid, 7)) + b * a.load_scalar(attributes, index=(tid, 9)))
    return u + c * a.load_scalar(attributes, index=(tid, 10)), v + c * a.load_scalar(attributes, index=(tid, 11))


@a.func
def _squared_footprint(tables, slot, stride, dx, dy):
    widths, heights, _, _ = tables
    width = a.cvt(a.load_scalar(widths, index=slot * stride), a.f32)
    height = a.cvt(a.load_scalar(heights, index=slot * stride), a.f32)
    lx, ly = dx[0] * width, dx[1] * height
    rx, ry = dy[0] * width, dy[1] * height
    return a.Max(lx * lx + ly * ly, rx * rx + ry * ry)


@a.func
def _footprint_sapien2(tables, tex_ids, tid, stride, density, depth, fx, rho, lane):
    widths, heights, _, _ = tables
    for kind in a.unroll(2):
        slot = a.load_scalar(tex_ids, index=(tid, kind))
        if slot >= 0:
            width = a.load_scalar(widths, index=slot * stride)
            height = a.load_scalar(heights, index=slot * stride)
            per_axis = (density * depth / fx) * 0.5
            squared = per_axis * per_axis * a.cvt(width * height, a.f32)
            a.store_scalar(rho, a.Max(squared, 1.0), index=(kind, lane))


@a.func
def _fill_solid_block(vertices, faces, attributes, tex_ids, normals, colors, tid):
    diffuse = a.load_scalar(tex_ids, index=(tid, 0))
    emissive = a.load_scalar(tex_ids, index=(tid, 1))
    solid = diffuse < 0 and emissive < 0
    if solid:
        origin = _point(vertices, a.load_scalar(faces, index=(tid, 0)))
        edge0 = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 1))), origin)
        edge1 = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 2))), origin)
        normal = _cross(edge0, edge1)
        for axis in a.unroll(3):
            color = a.load_scalar(attributes, index=(tid, axis))
            emission = a.load_scalar(attributes, index=(tid, 3 + axis))
            a.dup(colors[axis, :], color + emission, count=SHADE_BLOCK)
            a.dup(normals[axis, :], normal[axis], count=SHADE_BLOCK)
        a.bar_all()
    return solid


@a.func
def _prepare_lane(vertices, faces, attributes, tex_ids, rays, tables,
                  rho, coordinates, normals, depth, tid, pixel, lane, width, fx, fy, stride, sapien_version):
    origin = _point(vertices, a.load_scalar(faces, index=(tid, 0)))
    edge0 = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 1))), origin)
    edge1 = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 2))), origin)
    normal = _cross(edge0, edge1)
    area_squared = _dot(normal, normal)
    for axis in a.unroll(3):
        a.store_scalar(normals, normal[axis], index=(axis, lane))

    diffuse = a.load_scalar(tex_ids, index=(tid, 0))
    emission = a.load_scalar(tex_ids, index=(tid, 1))
    if diffuse >= 0 or emission >= 0:
        rx = a.load_scalar(rays, index=pixel % width)
        ry = a.load_scalar(rays, index=width + 1 + pixel // width)
        origin_dot = _dot(normal, origin)
        bary_u = _cross(edge1, normal)
        bary_v = _cross(normal, edge0)
        x_step = 1.0 / fx
        y_step = 1.0 / fy
        if sapien_version == SAPIEN2:
            density = a.load_scalar(attributes, index=(tid, 12))
            _footprint_sapien2(tables, tex_ids, tid, stride, density, depth, fx, rho, lane)
            for sample in range(4):
                sx = rx + (0.25 if sample >= 2 else -0.25) * x_step
                sy = ry + (0.25 if sample % 2 != 0 else -0.25) * y_step
                z = _plane_depth(normal, origin_dot, sx, sy)
                b, c = _bary(sx, sy, z, bary_u, bary_v, origin, area_squared, 1e-30)
                u, v = _uv(attributes, tid, b, c)
                a.store_scalar(coordinates, u, index=(2 * sample, lane))
                a.store_scalar(coordinates, v, index=(2 * sample + 1, lane))
        else:
            b, c = _bary(rx, ry, depth, bary_u, bary_v, origin, area_squared, 0.0)
            u, v = _uv(attributes, tid, b, c)
            a.store_scalar(coordinates, u, index=(0, lane))
            a.store_scalar(coordinates, v, index=(1, lane))

            center = _plane_depth(normal, origin_dot, rx, ry)
            right = _plane_depth(normal, origin_dot, rx + x_step, ry)
            below = _plane_depth(normal, origin_dot, rx, ry + y_step)
            b0, c0 = _bary(rx, ry, center, bary_u, bary_v, origin, area_squared, 0.0)
            b1, c1 = _bary(rx + x_step, ry, right, bary_u, bary_v, origin, area_squared, 0.0)
            b2, c2 = _bary(rx, ry + y_step, below, bary_u, bary_v, origin, area_squared, 0.0)
            u0 = a.load_scalar(attributes, index=(tid, 6))
            v0 = a.load_scalar(attributes, index=(tid, 7))
            u1 = a.load_scalar(attributes, index=(tid, 8)) - u0
            v1 = a.load_scalar(attributes, index=(tid, 9)) - v0
            u2 = a.load_scalar(attributes, index=(tid, 10)) - u0
            v2 = a.load_scalar(attributes, index=(tid, 11)) - v0
            dx = ((b1 - b0) * u1 + (c1 - c0) * u2, (b1 - b0) * v1 + (c1 - c0) * v2)
            dy = ((b2 - b0) * u1 + (c2 - c0) * u2, (b2 - b0) * v1 + (c2 - c0) * v2)
            size = _squared_footprint(tables, diffuse, stride, dx, dy)
            a.store_scalar(rho, a.Max(size, 1.0), index=(0, lane))


@a.func
def _sample_narrow(atlas, texels, u, v, width, height, offset):
    red, green, blue = a.cvt(0.0, a.f32), a.cvt(0.0, a.f32), a.cvt(0.0, a.f32)
    error = a.cvt(1, a.i32)
    if (width > 0 and height > 0 and width < 8388608 and height < 8388608
            and offset >= 0 and offset + width * height <= texels
            and texels <= 715827882):
        if u >= 0.0 and u <= 1.0 and v >= 0.0 and v <= 1.0:
            w = a.cvt(width, a.i32)
            h = a.cvt(height, a.i32)
            x = u * a.cvt(w, a.f32) - 0.5
            y = v * a.cvt(h, a.f32) - 0.5
            x0 = a.cvt(x, a.i32) if x >= 0.0 else -1
            y0 = a.cvt(y, a.i32) if y >= 0.0 else -1
            x1 = x0 + 1
            y1 = y0 + 1
            ax = x - a.cvt(x0, a.f32)
            ay = y - a.cvt(y0, a.f32)
            lx = x0 if x0 >= 0 else w - 1
            rx = x1 if x1 < w else 0
            ly = y0 if y0 >= 0 else h - 1
            ry = y1 if y1 < h else 0
            row0 = a.cvt(offset, a.i32) + ly * w
            row1 = a.cvt(offset, a.i32) + ry * w
            i00 = 3 * (row0 + lx)
            i01 = 3 * (row0 + rx)
            i10 = 3 * (row1 + lx)
            i11 = 3 * (row1 + rx)
            red = _bilinear(atlas, i00, i01, i10, i11, ax, ay, 0)
            green = _bilinear(atlas, i00, i01, i10, i11, ax, ay, 1)
            blue = _bilinear(atlas, i00, i01, i10, i11, ax, ay, 2)
            error = 0
    else:
        red, green, blue, error = _sample_mip(atlas, texels, u, v, width, height, offset, True)
    return red, green, blue, error


@a.func
def _sample_levels(atlas, texels, tables, stride, slot, lod, coordinates, lane, samples):
    widths, heights, offsets, counts = tables
    index = slot * stride
    last = a.load_scalar(counts, index=slot) - 1
    level = a.Min(a.Max(lod, 0.0), a.cvt(last, a.f32))
    low = a.cvt(level, a.i64)
    high = a.Min(low + 1, last)
    weight = level - a.cvt(low, a.f32)
    lo = index + low
    hi = index + high
    lo_width = a.load_scalar(widths, index=lo)
    lo_height = a.load_scalar(heights, index=lo)
    lo_offset = a.load_scalar(offsets, index=lo)
    hi_width = a.load_scalar(widths, index=hi)
    hi_height = a.load_scalar(heights, index=hi)
    hi_offset = a.load_scalar(offsets, index=hi)
    r = a.cvt(0.0, a.f32)
    g = a.cvt(0.0, a.f32)
    b = a.cvt(0.0, a.f32)
    error = a.cvt(0, a.i32)
    for sample in range(samples):
        u = _wrap_coordinate(a.load_scalar(coordinates, index=(2 * sample, lane)))
        v = _wrap_coordinate(a.load_scalar(coordinates, index=(2 * sample + 1, lane)))
        lr, lg, lb, invalid = _sample_narrow(atlas, texels, u, v, lo_width, lo_height, lo_offset)
        error = error | invalid
        if weight != 0.0:
            hr, hg, hb, invalid = _sample_narrow(atlas, texels, u, v, hi_width, hi_height, hi_offset)
            error = error | invalid
            lr = lr * (1.0 - weight) + hr * weight
            lg = lg * (1.0 - weight) + hg * weight
            lb = lb * (1.0 - weight) + hb * weight
        r = r + lr
        g = g + lg
        b = b + lb
    scale = 0.25 if samples == 4 else 1.0
    return r * scale, g * scale, b * scale, error


@a.func
def _shade_color(attributes, tex_ids, atlas, tables, texels, stride, coordinates, rho, colors, tid, lane, samples):
    red = a.load_scalar(attributes, index=(tid, 0))
    green = a.load_scalar(attributes, index=(tid, 1))
    blue = a.load_scalar(attributes, index=(tid, 2))
    re = a.load_scalar(attributes, index=(tid, 3))
    ge = a.load_scalar(attributes, index=(tid, 4))
    be = a.load_scalar(attributes, index=(tid, 5))
    error = a.cvt(0, a.i32)
    slot = a.load_scalar(tex_ids, index=(tid, 0))
    if slot >= 0:
        lod = a.load_scalar(rho, index=(0, lane)) / LN2
        red, green, blue, invalid = _sample_levels(
            atlas, texels, tables, stride, slot, lod, coordinates, lane, samples,
        )
        error = error | invalid
    slot = a.load_scalar(tex_ids, index=(tid, 1))
    if slot >= 0:
        lod = a.load_scalar(rho, index=(1, lane)) / LN2
        re, ge, be, invalid = _sample_levels(
            atlas, texels, tables, stride, slot, lod, coordinates, lane, samples,
        )
        error = error | invalid
    a.store_scalar(colors, red + re, index=(0, lane))
    a.store_scalar(colors, green + ge, index=(1, lane))
    a.store_scalar(colors, blue + be, index=(2, lane))
    return error


@a.func
def _box_taps(coordinates, rho, width, height, axes, texcoords, work, integer, mask):
    # Fractional and higher mip levels use the general trilinear sampler.
    a.cmax(work[0, :], rho[0, :], repeat=1)
    a.bar_all()
    level0 = a.load_scalar(work, index=(0, 0)) == 0.0
    min_x, min_y = width, height
    max_x, max_y = a.cvt(-1, a.i64), a.cvt(-1, a.i64)
    mask_words = mask.reinterpret(a.u64)
    if level0:
        floors = integer.reinterpret(a.i32)
        for sample in range(4):
            for axis in a.unroll(2):
                dim = width if axis == 0 else height
                source = coordinates[2 * sample + axis, :]
                fraction = axes[2 * sample + axis, :]
                position = texcoords[2 * sample + axis, :]
                value = work[2, :]
                a.abs(value, source, count=SHADE_BLOCK)
                a.bar_v()
                a.compare_scalar(mask, value, 32768.0, a.CompareMode.LE, repeat=1)
                a.bar_all()
                safe = a.load_scalar(mask_words, index=(0, 0)) == ~a.cvt(0, a.u64)
                if safe:
                    a.cast(floors, source, round_mode=a.RoundMode.FLOOR, count=SHADE_BLOCK)
                    a.bar_v()
                    a.cast(value, floors, round_mode=a.RoundMode.NONE, count=SHADE_BLOCK)
                    a.bar_v()
                    a.sub(value, source, value, count=SHADE_BLOCK)
                    a.bar_v()
                    a.muls(value, value, a.cvt(dim, a.f32), count=SHADE_BLOCK)
                    a.bar_v()
                    a.adds(value, value, -0.5, count=SHADE_BLOCK)
                    a.bar_v()
                    a.cast(floors, value, round_mode=a.RoundMode.FLOOR, count=SHADE_BLOCK)
                    a.bar_v()
                    a.cast(position, floors, round_mode=a.RoundMode.NONE, count=SHADE_BLOCK)
                    a.bar_v()
                    a.sub(fraction, value, position, count=SHADE_BLOCK)
                    a.cmin(work[0, :], position, repeat=1)
                    a.cmax(work[1, :], position, repeat=1)
                    a.bar_all()
                    min_axis = a.cvt(a.load_scalar(work, index=(0, 0)), a.i64)
                    max_axis = 1 + a.cvt(a.load_scalar(work, index=(1, 0)), a.i64)
                    if axis == 0:
                        min_x = a.Min(min_x, min_axis)
                        max_x = a.Max(max_x, max_axis)
                    else:
                        min_y = a.Min(min_y, min_axis)
                        max_y = a.Max(max_y, max_axis)
                    level0 = level0 and min_axis >= 0 and max_axis < dim
                else:
                    level0 = False
    return min_x, min_y, max_x, max_y, level0


@a.func
def _blend_taps(tile, offsets, values, weights, ax, ay, colors, channel, row_bytes):
    for corner in a.unroll(4):
        offset = 4 * channel + (row_bytes if corner >= 2 else 0) + (12 if corner % 2 != 0 else 0)
        a.gather(values[corner, :], tile, offsets[0, :], start_idx=offset, repeat=1)
    a.bar_v()
    for row in a.unroll(2):
        a.mul(values[2 * row, :], values[2 * row, :], weights[0, :], count=SHADE_BLOCK)
        a.mul(values[2 * row + 1, :], values[2 * row + 1, :], ax, count=SHADE_BLOCK)
    a.bar_v()
    a.add(values[0, :], values[0, :], values[1, :], count=SHADE_BLOCK)
    a.add(values[2, :], values[2, :], values[3, :], count=SHADE_BLOCK)
    a.bar_v()
    a.mul(values[0, :], values[0, :], weights[1, :], count=SHADE_BLOCK)
    a.mul(values[2, :], values[2, :], ay, count=SHADE_BLOCK)
    a.bar_v()
    a.add(values[0, :], values[0, :], values[2, :], count=SHADE_BLOCK)
    a.bar_v()
    a.add(colors[channel, :], colors[channel, :], values[0, :], count=SHADE_BLOCK)
    a.bar_v()


@a.func
def _sample_rect(atlas, texels, tables, stride, coordinates, rho, colors, attributes, tex_ids,
                 tid, tile, axes, texcoords, offsets, values, weights, mask):
    slot = a.load_scalar(tex_ids, index=(tid, 0))
    emissive = a.load_scalar(tex_ids, index=(tid, 1))
    done = False
    if slot >= 0 and emissive < 0:
        index = slot * stride
        w = a.load_scalar(tables[0], index=index)
        h = a.load_scalar(tables[1], index=index)
        start = a.load_scalar(tables[2], index=index)
        if w > 0 and h > 0 and w * h < 2147483648 and start >= 0 and start + w * h <= texels:
            min_x, min_y, max_x, max_y, level0 = _box_taps(coordinates, rho, w, h, axes, texcoords, values, offsets, mask)
            row = 3 * (max_x - min_x + 1)
            rows = max_y - min_y + 1
            pitch = (row + 7) // 8 * 8
            # DMA writes each row with padding to a 32-byte UB boundary.
            if level0 and row > 0 and rows > 0 and pitch * rows <= RECT_FLOATS:
                first = 3 * (start + min_y * w + min_x)
                last = first + (rows - 1) * (3 * w) + row
                a.gm_to_ub_pad(tile, atlas[first:last], rows, row, 3 * w - row, 0, pad=0.0)
                a.bar_all()
                for sample in range(4):
                    x, y = values[0, :], values[1, :]
                    a.adds(x, texcoords[2 * sample, :], -a.cvt(min_x, a.f32), count=SHADE_BLOCK)
                    a.adds(y, texcoords[2 * sample + 1, :], -a.cvt(min_y, a.f32), count=SHADE_BLOCK)
                    a.bar_v()
                    a.muls(x, x, 12.0, count=SHADE_BLOCK)
                    a.muls(y, y, a.cvt(4 * pitch, a.f32), count=SHADE_BLOCK)
                    a.bar_v()
                    a.add(x, x, y, count=SHADE_BLOCK)
                    a.bar_v()
                    a.cast(offsets.reinterpret(a.i32), x, round_mode=a.RoundMode.TRUNC, count=SHADE_BLOCK)
                    a.bar_v()
                    ax, ay = axes[2 * sample, :], axes[2 * sample + 1, :]
                    a.bar_all()
                    a.muls(weights[0, :], ax, -1.0, count=SHADE_BLOCK)
                    a.muls(weights[1, :], ay, -1.0, count=SHADE_BLOCK)
                    a.bar_v()
                    a.adds(weights[0, :], weights[0, :], 1.0, count=SHADE_BLOCK)
                    a.adds(weights[1, :], weights[1, :], 1.0, count=SHADE_BLOCK)
                    a.bar_v()
                    for ch in a.unroll(3):
                        _blend_taps(tile, offsets, values, weights, ax, ay, colors, ch, 4 * pitch)
                    a.bar_all()
                for ch in a.unroll(3):
                    emission = a.load_scalar(attributes, index=(tid, 3 + ch))
                    a.muls(colors[ch, :], colors[ch, :], 0.25, count=SHADE_BLOCK)
                    a.bar_v()
                    a.adds(colors[ch, :], colors[ch, :], emission, count=SHADE_BLOCK)
                a.bar_all()
                done = True
    return done


@a.func
def _gamma_shade(colors):
    for channel in a.unroll(3):
        out = colors[channel, :]
        a.vmaxs(out, out, 1e-30, count=SHADE_BLOCK)
        a.bar_v()
        a.vmins(out, out, 1.0, count=SHADE_BLOCK)
        a.bar_v()
        a.ln(out, out, count=SHADE_BLOCK)
        a.bar_v()
        a.muls(out, out, 1.0 / 2.2, count=SHADE_BLOCK)
        a.bar_v()
        a.exp(out, out, count=SHADE_BLOCK)
        a.bar_v()
        a.muls(out, out, 255.0, count=SHADE_BLOCK)
        a.bar_v()
        a.mul(out, out, colors[3, :], count=SHADE_BLOCK)
        a.bar_v()


@a.kernel(mode="vec")
def sapien_batch_shade(
    triangles: a.GM[a.i32, ("views", "pixel_pitch")],
    depth: a.GM[a.i64, ("views", "pixel_pitch")],
    vertices: a.GM[a.f32, ("views", "vertex_pitch")],
    faces: a.GM[a.i64, ("triangle_count", 3)],
    attributes: a.GM[a.f32, ("triangle_count", SAPIEN_MATERIAL_FIELDS)],
    tex_ids: a.GM[a.i32, ("triangle_count", 2)],
    cameras: a.GM[a.f32, ("views", 8)],
    rays: a.GM[a.f32, ("views", "ray_count")],
    light: a.GM[a.f32, (8,)],
    mip_widths: a.GM[a.i64, ("mip_elements",)],
    mip_heights: a.GM[a.i64, ("mip_elements",)],
    mip_offsets: a.GM[a.i64, ("mip_elements",)],
    level_counts: a.GM[a.i64, ("slot_count",)],
    atlas: a.GM[a.f32, ("texture_elements",)],
    rgb: a.GM[a.u8, ("views", "rgb_pitch")],
    shade_status: a.GM[a.i32, ("views", "blocks", 8)],
    sample_status: a.GM[a.i32, ("views", "blocks", 8)],
    pixels: a.i32,
    width: a.i32,
    pixel_pitch: a.i32,
    vertex_count: a.i32,
    vertex_pitch: a.i32,
    triangle_count: a.i32,
    ray_count: a.i32,
    blocks: a.i32,
    mip_elements: a.i32,
    slot_count: a.i32,
    mip_stride: a.i32,
    texture_elements: a.i64,
    rgb_pitch: a.i32,
    sapien_version: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    positions = vertices[view, :].reframe((vertex_count, 3), strides_elements=(3, 1))
    camera_rays = rays[view, :]
    fx, fy = a.load_scalar(cameras, index=(view, 0)), a.load_scalar(cameras, index=(view, 1))
    lx, ly, lz = a.load_scalar(light, index=4), a.load_scalar(light, index=5), a.load_scalar(light, index=6)
    tables = (mip_widths, mip_heights, mip_offsets, level_counts)
    texels = texture_elements // 3
    samples = 4 if sapien_version == SAPIEN2 else 1
    rho = a.alloc(a.f32, [2, SHADE_BLOCK], space=a.Position.UB)
    coordinates = a.alloc(a.f32, [8, SHADE_BLOCK], space=a.Position.UB)
    colors = a.alloc(a.f32, [4, SHADE_BLOCK], space=a.Position.UB)
    normals = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    unit = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    work = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    ids = a.alloc(a.i32, [1, SHADE_BLOCK], space=a.Position.UB)
    raw_depth = a.alloc(a.i64, [1, SHADE_BLOCK], space=a.Position.UB)
    distances = raw_depth.reinterpret(a.f32)
    packed = a.alloc(a.u8, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    flags = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    sampling_flags = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    interleave = a.alloc(a.u32, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    factors = a.alloc(a.f32, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    quantized = a.alloc(a.i16, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    half = a.alloc(a.f16, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    rect_tile = a.alloc(a.f32, [1, RECT_FLOATS], space=a.Position.UB)
    rect_weights = a.alloc(a.f32, [8, SHADE_BLOCK], space=a.Position.UB)
    rect_coords = a.alloc(a.f32, [8, SHADE_BLOCK], space=a.Position.UB)
    rect_offsets = a.alloc(a.u32, [1, SHADE_BLOCK], space=a.Position.UB)
    rect_mask = a.alloc(a.u8, [1, 32], space=a.Position.UB)
    tap_values = a.alloc(a.f32, [4, SHADE_BLOCK], space=a.Position.UB)
    tap_weights = a.alloc(a.f32, [2, SHADE_BLOCK], space=a.Position.UB)
    for lane in range(SHADE_BLOCK):
        for channel in a.unroll(3):
            a.store_scalar(interleave, a.cvt(4 * (channel * SHADE_BLOCK + lane), a.u32),
                           index=(0, 3 * lane + channel))
    a.dup(flags, 0, count=8)
    a.dup(sampling_flags, 0, count=8)
    a.bar_all()
    for group in range(worker, blocks, workers):
        first = group * SHADE_BLOCK
        valid = a.Min(SHADE_BLOCK, pixels - first)
        a.dup(rho, 1.0, count=2 * SHADE_BLOCK)
        a.dup(colors, 0.0, count=4 * SHADE_BLOCK)
        a.dup(normals, 0.0, count=3 * SHADE_BLOCK)
        a.gm_to_ub_pad(ids, triangles[view, first:first + valid], 1, valid, 0, 0)
        a.gm_to_ub_pad(raw_depth, depth[view, first:first + valid], 1, valid, 0, 0)
        a.bar_all()
        uniform = a.cvt(-1, a.i32)
        solid = False
        if valid == SHADE_BLOCK:
            first_id = a.load_scalar(ids, index=(0, 0))
            if first_id >= 0 and first_id < triangle_count:
                a.compare_scalar(rect_mask, ids, first_id, a.CompareMode.EQ, repeat=1)
                a.bar_all()
                if a.load_scalar(rect_mask.reinterpret(a.u64), index=(0, 0)) == ~a.cvt(0, a.u64):
                    uniform = first_id
                    solid = _fill_solid_block(positions, faces, attributes, tex_ids, normals, colors, uniform)
        invalid_face = a.cvt(0, a.i32)
        if not solid:
            for lane in range(valid):
                pixel = first + lane
                tid = a.load_scalar(ids, index=(0, lane))
                if tid != NO_TRIANGLE:
                    if tid >= 0 and tid < triangle_count:
                        z = a.load_scalar(distances, index=(0, 2 * lane))
                        _prepare_lane(
                            positions, faces, attributes, tex_ids, camera_rays, tables,
                            rho, coordinates, normals, z, tid, pixel, lane, width, fx, fy, mip_stride, sapien_version,
                        )
                    else:
                        invalid_face = 1
        a.bar_all()
        _light(colors[3, :], normals, unit, work, lx, ly, lz)
        if not solid:
            a.sqrt(rho, rho, count=2 * SHADE_BLOCK)
            a.bar_v()
            a.ln(rho, rho, count=2 * SHADE_BLOCK)
            a.bar_all()
        invalid_texture = a.cvt(0, a.i32)
        sampled = solid
        if not sampled and uniform >= 0 and sapien_version == SAPIEN2:
            sampled = _sample_rect(
                atlas, texels, tables, mip_stride, coordinates, rho, colors, attributes, tex_ids,
                uniform, rect_tile, rect_weights, rect_coords, rect_offsets, tap_values, tap_weights, rect_mask,
            )
        if not sampled:
            for lane in range(valid):
                tid = a.load_scalar(ids, index=(0, lane))
                if tid >= 0 and tid < triangle_count:
                    error = _shade_color(
                        attributes, tex_ids, atlas, tables, texels, mip_stride, coordinates, rho, colors,
                        tid, lane, samples,
                    )
                    invalid_texture = invalid_texture | error
        a.bar_all()
        _gamma_shade(colors)
        a.gather(factors, colors[:3, :].reframe((1, 3 * SHADE_BLOCK), strides_elements=(3 * SHADE_BLOCK, 1)),
                 interleave, repeat=3)
        a.bar_v()
        a.vmins(factors, factors, 255.0, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.adds(factors, factors, 0.5, count=3 * SHADE_BLOCK)
        a.bar_v()
        # Round in FP32 before passing the exact byte-range integers through FP16.
        a.cast(quantized, factors, dst_rep_stride=4, src_rep_stride=8,
               round_mode=a.RoundMode.TRUNC, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.cast(half, quantized, round_mode=a.RoundMode.NONE, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.cast(packed, half, dst_rep_stride=4, src_rep_stride=8,
               round_mode=a.RoundMode.TRUNC, count=3 * SHADE_BLOCK)
        a.store_scalar(flags, invalid_face, index=(0, 0))
        a.store_scalar(sampling_flags, invalid_texture, index=(0, 0))
        a.bar_all()
        a.ub_to_gm_pad(rgb[view, 3 * first:3 * (first + valid)], packed, 1, 3 * valid, 0, 0)
        shade_status[view, group:group + 1, :] <<= flags
        sample_status[view, group:group + 1, :] <<= sampling_flags
        a.bar_all()
    return rgb, shade_status, sample_status
