"""Shade CALVIN T2 pixels and apply the saved camera's far plane."""

import ascriptor.a2 as a

from ..batch_dsl import view_worker
from ..layout import INFINITE_DEPTH_BITS, NO_TRIANGLE, SHADE_BLOCK
from ..stage07_shade_prepare.dsl import _light
from ..stage08_texture_lod.dsl import LN2, _wrap_coordinate
from .sapien import _cross, _dot, _point, _sample_narrow, _subtract


@a.func
def _barycentric(origin, edges, gram, x, y, z):
    e0, e1 = edges
    d00, d01, d11, den = gram
    delta = (x * z - origin[0], y * z - origin[1], z - origin[2])
    d20, d21 = _dot(delta, e0), _dot(delta, e1)
    return (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den


@a.func
def _interpolate_uv(uv, w, b, c):
    u0, v0, u1, v1, u2, v2 = uv
    return (w * u0 + b * u1) + c * u2, (w * v0 + b * v1) + c * v2


@a.func
def _plane_uv(origin, edges, gram, normal, plane, uv, x, y):
    den = (normal[0] * x + normal[1] * y) + normal[2]
    safe = den if a.scalar_abs(den) > 1e-30 else 1e-30
    b, c = _barycentric(origin, edges, gram, x, y, plane / safe)
    return _interpolate_uv(uv, (1.0 - b) - c, b, c)


@a.func
def _texture_parameters(uv, origin, edges, gram, normal, plane, x, y, z, dx, dy, width, height):
    b, c = a.cvt(1.0 / 3.0, a.f32), a.cvt(1.0 / 3.0, a.f32)
    footprint = a.cvt(0.0, a.f32)
    if gram[3] > 1e-30:
        b, c = _barycentric(origin, edges, gram, x, y, z)
        b, c = a.Min(a.Max(b, 0.0), 1.0), a.Min(a.Max(c, 0.0), 1.0)
        u0, v0 = _plane_uv(origin, edges, gram, normal, plane, uv, x, y)
        ux, vx = _plane_uv(origin, edges, gram, normal, plane, uv, x + dx, y)
        uy, vy = _plane_uv(origin, edges, gram, normal, plane, uv, x, y + dy)
        dux, dvx = (ux - u0) * width, (vx - v0) * height
        duy, dvy = (uy - u0) * width, (vy - v0) * height
        footprint = a.Max(dux * dux + dvx * dvx, duy * duy + dvy * dvy)
    w = a.Min(a.Max((1.0 - b) - c, 0.0), 1.0)
    u, v = _interpolate_uv(uv, w, b, c)
    return u, v, footprint


@a.func
def _prepare_pixels(ids, bits, vertices, faces, uv, slots, cameras_rays, widths, heights,
                    normals, coords, lod, tex_slots, first, valid, width, far, dx, dy,
                    triangle_count, slot_count, mip_stride):
    depth = bits.reinterpret(a.f32)
    shade_error = a.cvt(0, a.i32)
    texture_error = a.cvt(0, a.i32)
    textured = False
    last = a.cvt(-1, a.i32)
    slot = a.cvt(-1, a.i32)
    zero = a.cvt(0.0, a.f32)
    ox, oy, oz = zero, zero, zero
    e0x, e0y, e0z, e1x, e1y, e1z = zero, zero, zero, zero, zero, zero
    nx, ny, nz, plane = zero, zero, zero, zero
    d00, d01, d11, den = zero, zero, zero, zero
    u0, v0, u1, v1, u2, v2 = zero, zero, zero, zero, zero, zero
    w, h = zero, zero
    for lane in range(valid):
        tid = a.load_scalar(ids, index=(0, lane))
        z = a.load_scalar(depth, index=(0, 2 * lane))
        if tid >= 0 and tid < triangle_count and z <= far:
            if tid != last:
                last = tid
                ox, oy, oz = _point(vertices, a.load_scalar(faces, index=(tid, 0)))
                e0x, e0y, e0z = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 1))), (ox, oy, oz))
                e1x, e1y, e1z = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 2))), (ox, oy, oz))
                nx, ny, nz = _cross((e0x, e0y, e0z), (e1x, e1y, e1z))
                slot = a.load_scalar(slots, index=tid)
                if 0 <= slot < slot_count:
                    e0, e1 = (e0x, e0y, e0z), (e1x, e1y, e1z)
                    d00, d01, d11 = _dot(e0, e0), _dot(e0, e1), _dot(e1, e1)
                    den = d00 * d11 - d01 * d01
                    plane = _dot((nx, ny, nz), (ox, oy, oz))
                    u0 = a.load_scalar(uv, index=(tid, 0))
                    v0 = a.load_scalar(uv, index=(tid, 1))
                    u1 = a.load_scalar(uv, index=(tid, 2))
                    v1 = a.load_scalar(uv, index=(tid, 3))
                    u2 = a.load_scalar(uv, index=(tid, 4))
                    v2 = a.load_scalar(uv, index=(tid, 5))
                    w = a.cvt(a.load_scalar(widths, index=slot * mip_stride), a.f32)
                    h = a.cvt(a.load_scalar(heights, index=slot * mip_stride), a.f32)
                    textured = True
                elif slot != -1:
                    texture_error = 1
            a.store_scalar(normals, nx, index=(0, lane))
            a.store_scalar(normals, ny, index=(1, lane))
            a.store_scalar(normals, nz, index=(2, lane))
            if 0 <= slot < slot_count:
                pixel = first + lane
                x = a.load_scalar(cameras_rays, index=pixel % width)
                y = a.load_scalar(cameras_rays, index=width + 1 + pixel // width)
                u, v, footprint = _texture_parameters(
                    (u0, v0, u1, v1, u2, v2), (ox, oy, oz), ((e0x, e0y, e0z), (e1x, e1y, e1z)),
                    (d00, d01, d11, den), (nx, ny, nz), plane, x, y, z, dx, dy, w, h,
                )
                a.store_scalar(coords, u, index=(0, lane))
                a.store_scalar(coords, v, index=(1, lane))
                a.store_scalar(lod, footprint, index=(0, lane))
                a.store_scalar(tex_slots, slot, index=(0, lane))
        else:
            if tid != NO_TRIANGLE and (tid < 0 or tid >= triangle_count):
                shade_error = 1
            a.store_scalar(ids, NO_TRIANGLE, index=(0, lane))
            a.store_scalar(bits, a.cvt(INFINITE_DEPTH_BITS, a.i64), index=(0, lane))
    return shade_error, texture_error, textured


@a.func
def _colors(ids, owners, entity_rgb, tex_slots, coordinates, lod, colors, atlas, texels, tables,
            valid, entities, mip_stride):
    widths, heights, offsets, level_counts = tables
    shade_error, texture_error = a.cvt(0, a.i32), a.cvt(0, a.i32)
    last, owner, slot = a.cvt(-1, a.i32), a.cvt(-1, a.i32), a.cvt(-1, a.i32)
    top = a.cvt(0, a.i64)
    low_key, high_key = a.cvt(-1, a.i64), a.cvt(-1, a.i64)
    lw, lh, lo, hw, hh, ho = (a.cvt(0, a.i64), a.cvt(0, a.i64), a.cvt(0, a.i64),
                             a.cvt(0, a.i64), a.cvt(0, a.i64), a.cvt(0, a.i64))
    base_r, base_g, base_b = a.cvt(0.0, a.f32), a.cvt(0.0, a.f32), a.cvt(0.0, a.f32)
    for lane in range(valid):
        tid = a.load_scalar(ids, index=(0, lane))
        if tid != NO_TRIANGLE:
            if tid != last:
                last = tid
                owner = a.load_scalar(owners, index=tid)
                if owner < 0 or owner >= entities:
                    shade_error = 1
                else:
                    base_r = a.load_scalar(entity_rgb, index=(owner, 0))
                    base_g = a.load_scalar(entity_rgb, index=(owner, 1))
                    base_b = a.load_scalar(entity_rgb, index=(owner, 2))
                    slot = a.load_scalar(tex_slots, index=(0, lane))
                    if slot >= 0:
                        top = a.load_scalar(level_counts, index=slot) - 1
            if 0 <= owner < entities:
                r, g, b = a.cvt(1.0, a.f32), a.cvt(1.0, a.f32), a.cvt(1.0, a.f32)
                if slot >= 0:
                    level = a.load_scalar(lod, index=(0, lane))
                    low = a.Min(a.cvt(level, a.i64), top)
                    high = a.Min(low + 1, top)
                    blend = a.Min(a.Max(level - a.cvt(low, a.f32), 0.0), 1.0)
                    u = _wrap_coordinate(a.load_scalar(coordinates, index=(0, lane)))
                    v = 1.0 - _wrap_coordinate(a.load_scalar(coordinates, index=(1, lane)))
                    start = slot * mip_stride
                    index = start + low
                    if index != low_key:
                        low_key = index
                        lw = a.load_scalar(widths, index=index)
                        lh = a.load_scalar(heights, index=index)
                        lo = a.load_scalar(offsets, index=index)
                    r, g, b, error = _sample_narrow(atlas, texels, u, v, lw, lh, lo)
                    texture_error = texture_error | error
                    if blend > 0.0:
                        hr, hg, hb = r, g, b
                        if high != low:
                            index = start + high
                            if index != high_key:
                                high_key = index
                                hw = a.load_scalar(widths, index=index)
                                hh = a.load_scalar(heights, index=index)
                                ho = a.load_scalar(offsets, index=index)
                            hr, hg, hb, error = _sample_narrow(atlas, texels, u, v, hw, hh, ho)
                            texture_error = texture_error | error
                        r, g, b = (r * (1.0 - blend) + hr * blend,
                                   g * (1.0 - blend) + hg * blend,
                                   b * (1.0 - blend) + hb * blend)
                a.store_scalar(colors, r * base_r, index=(0, lane))
                a.store_scalar(colors, g * base_g, index=(1, lane))
                a.store_scalar(colors, b * base_b, index=(2, lane))
    return shade_error, texture_error


@a.kernel(mode="vec")
def calvin_batch_shade(
    triangles: a.GM[a.i32, ("views", "pixel_pitch")],
    depth: a.GM[a.i64, ("views", "pixel_pitch")],
    vertices: a.GM[a.f32, ("views", "vertex_pitch")],
    faces: a.GM[a.i64, ("triangle_count", 3)],
    owners: a.GM[a.i32, ("triangle_count",)],
    uv: a.GM[a.f32, ("triangle_count", 6)],
    texture_slots: a.GM[a.i32, ("triangle_count",)],
    entity_rgb: a.GM[a.f32, ("entity_count", 3)],
    cameras: a.GM[a.f32, ("views", 8)],
    far_planes: a.GM[a.f32, ("views", 8)],
    rays: a.GM[a.f32, ("views", "ray_count")],
    light: a.GM[a.f32, (8,)],
    mip_widths: a.GM[a.i64, ("mip_elements",)],
    mip_heights: a.GM[a.i64, ("mip_elements",)],
    mip_offsets: a.GM[a.i64, ("mip_elements",)],
    level_counts: a.GM[a.i64, ("slot_count",)],
    atlas: a.GM[a.f32, ("texture_elements",)],
    rgb: a.GM[a.u8, ("views", "rgb_pitch")],
    visible_triangles: a.GM[a.i32, ("views", "pixel_pitch")],
    visible_depth: a.GM[a.i64, ("views", "pixel_pitch")],
    shade_status: a.GM[a.i32, ("views", "blocks", 8)],
    sample_status: a.GM[a.i32, ("views", "blocks", 8)],
    pixels: a.i32,
    width: a.i32,
    pixel_pitch: a.i32,
    vertex_count: a.i32,
    vertex_pitch: a.i32,
    triangle_count: a.i32,
    entity_count: a.i32,
    ray_count: a.i32,
    blocks: a.i32,
    mip_elements: a.i32,
    slot_count: a.i32,
    mip_stride: a.i32,
    texture_elements: a.i64,
    rgb_pitch: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    positions = vertices[view, :].reframe((vertex_count, 3), strides_elements=(3, 1))
    camera_rays = rays[view, :]
    far = a.load_scalar(far_planes, index=(view, 0))
    dx = 1.0 / a.load_scalar(cameras, index=(view, 0))
    dy = 1.0 / a.load_scalar(cameras, index=(view, 1))
    lx, ly, lz = a.load_scalar(light, index=0), a.load_scalar(light, index=1), a.load_scalar(light, index=2)
    tables = mip_widths, mip_heights, mip_offsets, level_counts
    texels = texture_elements // 3

    ids = a.alloc(a.i32, [1, SHADE_BLOCK], space=a.Position.UB)
    bits = a.alloc(a.i64, [1, SHADE_BLOCK], space=a.Position.UB)
    slots = a.alloc(a.i32, [1, SHADE_BLOCK], space=a.Position.UB)
    normals = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    unit = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    work = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    factors = a.alloc(a.f32, [1, SHADE_BLOCK], space=a.Position.UB)
    coordinates = a.alloc(a.f32, [2, SHADE_BLOCK], space=a.Position.UB)
    lod = a.alloc(a.f32, [1, SHADE_BLOCK], space=a.Position.UB)
    colors = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    interleave = a.alloc(a.u32, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    flat = a.alloc(a.f32, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    integers = a.alloc(a.i16, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    half = a.alloc(a.f16, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    packed = a.alloc(a.u8, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    shade_flags = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    sample_flags = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    for lane in range(SHADE_BLOCK):
        for channel in a.unroll(3):
            a.store_scalar(interleave, a.cvt(4 * (channel * SHADE_BLOCK + lane), a.u32),
                           index=(0, 3 * lane + channel))
    a.dup(shade_flags, 0, count=8)
    a.dup(sample_flags, 0, count=8)
    a.bar_all()
    for group in range(worker, blocks, workers):
        first = group * SHADE_BLOCK
        valid = a.Min(SHADE_BLOCK, pixels - first)
        a.gm_to_ub_pad(ids, triangles[view, first:first + valid], 1, valid, 0, 0)
        a.gm_to_ub_pad(bits, depth[view, first:first + valid], 1, valid, 0, 0)
        a.dup(slots, -1, count=SHADE_BLOCK)
        a.dup(normals, 0.0, count=3 * SHADE_BLOCK)
        a.dup(lod, 1.0, count=SHADE_BLOCK)
        a.dup(colors, 0.0, count=3 * SHADE_BLOCK)
        a.bar_all()
        shade_error, texture_error, textured = _prepare_pixels(
            ids, bits, positions, faces, uv, texture_slots, camera_rays, mip_widths, mip_heights,
            normals, coordinates, lod, slots, first, valid, width, far, dx, dy,
            triangle_count, slot_count, mip_stride,
        )
        a.bar_all()
        if textured:
            a.sqrt(lod, lod, count=SHADE_BLOCK)
            a.bar_v()
            a.vmaxs(lod, lod, 1e-8, count=SHADE_BLOCK)
            a.bar_v()
            a.ln(lod, lod, count=SHADE_BLOCK)
            a.bar_v()
            a.muls(lod, lod, 1.0 / LN2, count=SHADE_BLOCK)
            a.bar_v()
            a.vmaxs(lod, lod, 0.0, count=SHADE_BLOCK)
        _light(factors, normals, unit, work, lx, ly, lz)
        a.bar_all()
        bad_owner, bad_mip = _colors(
            ids, owners, entity_rgb, slots, coordinates, lod, colors, atlas, texels, tables,
            valid, entity_count, mip_stride,
        )
        a.bar_all()
        a.mul(colors, colors, factors, repeat=3, src2_rep_stride=0)
        a.bar_v()
        a.gather(flat, colors.reframe((1, 3 * SHADE_BLOCK), strides_elements=(3 * SHADE_BLOCK, 1)),
                 interleave, repeat=3)
        a.bar_v()
        a.vmaxs(flat, flat, 0.0, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.vmins(flat, flat, 1.0, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.muls(flat, flat, 255.0, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.adds(flat, flat, 0.5, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.cast(integers, flat, dst_rep_stride=4, src_rep_stride=8,
               round_mode=a.RoundMode.TRUNC, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.cast(half, integers, round_mode=a.RoundMode.NONE, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.cast(packed, half, dst_rep_stride=4, src_rep_stride=8,
               round_mode=a.RoundMode.TRUNC, count=3 * SHADE_BLOCK)
        a.store_scalar(shade_flags, shade_error | bad_owner, index=(0, 0))
        a.store_scalar(sample_flags, texture_error | bad_mip, index=(0, 0))
        a.bar_all()
        a.ub_to_gm_pad(rgb[view, 3 * first:3 * (first + valid)], packed, 1, 3 * valid, 0, 0)
        a.ub_to_gm_pad(visible_triangles[view, first:first + valid], ids, 1, valid, 0, 0)
        a.ub_to_gm_pad(visible_depth[view, first:first + valid], bits, 1, valid, 0, 0)
        shade_status[view, group:group + 1, :] <<= shade_flags
        sample_status[view, group:group + 1, :] <<= sample_flags
        a.bar_all()
    return rgb, visible_triangles, visible_depth, shade_status, sample_status
