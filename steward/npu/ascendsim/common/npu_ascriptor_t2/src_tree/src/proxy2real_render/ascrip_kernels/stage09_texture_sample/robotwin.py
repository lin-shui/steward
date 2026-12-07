"""Apply RTfast texture shading to the four raster samples of each RGB pixel."""

import ascriptor.a2 as a

from ..layout import NO_TRIANGLE, SHADE_BLOCK
from ..stage07_shade_prepare.dsl import _light
from ..stage08_texture_lod.dsl import LN2, _wrap_coordinate
from .dsl import _sample_mip


MATERIAL_FIELDS = 10
BACKGROUND = 185.0
SOLID_CACHE_ROWS = 8
MIP_CACHE_FLOATS = 4096


@a.func
def _dot(left, right):
    # RTfast uses the three-element reduction order (x + z) + y.
    return (left[0] * right[0] + left[2] * right[2]) + left[1] * right[1]


@a.func
def _point(vertices, vertex):
    return (a.load_scalar(vertices, index=(vertex, 0)), a.load_scalar(vertices, index=(vertex, 1)),
            a.load_scalar(vertices, index=(vertex, 2)))


@a.func
def _subtract(left, right):
    return left[0] - right[0], left[1] - right[1], left[2] - right[2]


@a.func
def _sample_rows(triangles, depth, ids, raw_depth, first, valid, width):
    half_width = width // 2
    row, column = first // half_width, first % half_width
    if column + valid <= half_width:
        for dy in a.unroll(2):
            offset = (row * 2 + dy) * width + column * 2
            length = 2 * valid
            a.gm_to_ub_pad(ids[dy, :], triangles[offset:offset + length], 1, length, 0, 0)
            a.gm_to_ub_pad(raw_depth[dy, :], depth[offset:offset + length], 1, length, 0, 0)
    else:
        for lane in range(valid):
            pixel = first + lane
            offset = 2 * (pixel // half_width * width + pixel % half_width)
            for dy in a.unroll(2):
                for dx in a.unroll(2):
                    address = offset + dy * width + dx
                    tid = a.load_scalar(triangles, index=address)
                    bits = a.load_scalar(depth, index=address)
                    a.store_scalar(ids, tid, index=(dy, 2 * lane + dx))
                    a.store_scalar(raw_depth, bits, index=(dy, 2 * lane + dx))
    a.bar_all()


@a.func
def _attributes(vertices, faces, materials, slots, camera, rays, first, valid, width, fx,
                ids, distances, sample, normals, uv, rho, triangle_count):
    dx, dy = sample % 2, sample // 2
    half_width = width // 2
    error = a.cvt(0, a.i32)
    background, textured = False, False
    last = a.cvt(-1, a.i32)
    slot = a.cvt(-1, a.i32)
    zero = a.cvt(0.0, a.f32)
    ox, oy, oz = zero, zero, zero
    e0x, e0y, e0z, e1x, e1y, e1z = zero, zero, zero, zero, zero, zero
    nx, nz, ny, d00, d01, d11, den, density = zero, zero, zero, zero, zero, zero, zero, zero
    u0, v0, u1, v1, u2, v2 = zero, zero, zero, zero, zero, zero
    for lane in range(valid):
        tid = a.load_scalar(ids, index=(dy, 2 * lane + dx))
        if tid >= 0 and tid < triangle_count:
            if tid != last:
                last = tid
                ox, oy, oz = _point(vertices, a.load_scalar(faces, index=(tid, 0)))
                e0x, e0y, e0z = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 1))), (ox, oy, oz))
                e1x, e1y, e1z = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 2))), (ox, oy, oz))
                nx = e0y * e1z - e0z * e1y
                ny = e0z * e1x - e0x * e1z
                nz = e0x * e1y - e0y * e1x
                slot = a.load_scalar(slots, index=tid)
                if slot >= 0:
                    edge0, edge1 = (e0x, e0y, e0z), (e1x, e1y, e1z)
                    d00, d01, d11 = _dot(edge0, edge0), _dot(edge0, edge1), _dot(edge1, edge1)
                    den = d00 * d11 - d01 * d01
                    density = a.load_scalar(materials, index=(tid, 9))
                    u0 = a.load_scalar(materials, index=(tid, 3))
                    v0 = a.load_scalar(materials, index=(tid, 4))
                    u1 = a.load_scalar(materials, index=(tid, 5))
                    v1 = a.load_scalar(materials, index=(tid, 6))
                    u2 = a.load_scalar(materials, index=(tid, 7))
                    v2 = a.load_scalar(materials, index=(tid, 8))
                    textured = True
            # _light sums its buffers in storage order.
            a.store_scalar(normals, nx, index=(0, lane))
            a.store_scalar(normals, nz, index=(1, lane))
            a.store_scalar(normals, ny, index=(2, lane))
            if slot >= 0:
                pixel = first + lane
                x = (pixel % half_width) * 2 + dx
                y = (pixel // half_width) * 2 + dy
                z = a.load_scalar(distances, index=(dy, 4 * lane + 2 * dx))
                px = a.load_scalar(rays, index=x) * z
                py = a.load_scalar(rays, index=width + 1 + y) * z
                delta = (
                    _world_delta(camera, 0, px, py, z, ox),
                    _world_delta(camera, 4, px, py, z, oy),
                    _world_delta(camera, 8, px, py, z, oz),
                )
                w1, w2 = a.cvt(1.0 / 3.0, a.f32), a.cvt(1.0 / 3.0, a.f32)
                if den > 1e-30:
                    d20, d21 = _dot(delta, (e0x, e0y, e0z)), _dot(delta, (e1x, e1y, e1z))
                    w1 = a.Min(a.Max((d11 * d20 - d01 * d21) / den, 0.0), 1.0)
                    w2 = a.Min(a.Max((d00 * d21 - d01 * d20) / den, 0.0), 1.0)
                w0 = a.Min(a.Max(1.0 - w1 - w2, 0.0), 1.0)
                a.store_scalar(uv, (w0 * u0 + w1 * u1) + w2 * u2, index=(0, lane))
                a.store_scalar(uv, (w0 * v0 + w1 * v1) + w2 * v2, index=(1, lane))
                a.store_scalar(rho, a.Max(density * z / fx, 1.0), index=(0, lane))
        elif tid == NO_TRIANGLE:
            background = True
        else:
            error = 1
    return error, background, textured


@a.func
def _rotate(camera, row, px, py, z):
    x = px * a.load_scalar(camera, index=row)
    y = py * a.load_scalar(camera, index=row + 1)
    depth = z * a.load_scalar(camera, index=row + 2)
    return (x + y) + depth


@a.func
def _world_delta(camera, row, px, py, z, origin):
    return (_rotate(camera, row, px, py, z) + a.load_scalar(camera, index=row + 3)) - origin


@a.func
def _sample_cached_mip(atlas, texels, u, v, width, height, offset, mip, cache, keys):
    texel_limit = MIP_CACHE_FLOATS // 3
    if (width > 0 and height > 0 and width <= texel_limit and height <= texel_limit
            and width * height <= texel_limit and offset >= 0 and offset + width * height <= texels):
        count = width * height
        slot = a.cvt(mip & 1, a.i32)
        if a.load_scalar(keys, index=(0, slot)) != mip:
            length = 3 * count
            begin = 3 * offset
            a.gm_to_ub_pad(cache[slot, :], atlas[begin:begin + length], 1, length, 0, 0)
            a.store_scalar(keys, mip, index=(0, slot))
            a.bar_all()
        red, green, blue, invalid = _sample_mip(cache[slot, :], count, u, v, width, height, 0, True)
    else:
        red, green, blue, invalid = _sample_mip(atlas, texels, u, v, width, height, offset, True)
    return red, green, blue, invalid


@a.func
def _linear_colors(materials, texture_ids, atlas, tables, ids, uv, lod, colors, valid, sample,
                   triangle_count, slot_count, stride, texels, flip_v, atlas_cache, cache_keys):
    dx, dy = sample % 2, sample // 2
    widths, heights, offsets, counts = tables
    invalid = a.cvt(0, a.i32)
    last = a.cvt(-1, a.i32)
    slot = a.cvt(-1, a.i32)
    mip = a.cvt(-1, a.i64)
    width, height, offset, count = a.cvt(1, a.i64), a.cvt(1, a.i64), a.cvt(0, a.i64), a.cvt(1, a.i64)
    zero = a.cvt(0.0, a.f32)
    base_r, base_g, base_b = zero, zero, zero
    for lane in range(valid):
        tid = a.load_scalar(ids, index=(dy, 2 * lane + dx))
        if tid >= 0 and tid < triangle_count:
            if tid != last:
                last = tid
                slot = a.load_scalar(texture_ids, index=tid)
                base_r = a.load_scalar(materials, index=(tid, 0))
                base_g = a.load_scalar(materials, index=(tid, 1))
                base_b = a.load_scalar(materials, index=(tid, 2))
                if slot >= 0 and slot < slot_count:
                    count = a.load_scalar(counts, index=slot)
            red, green, blue = a.cvt(1.0, a.f32), a.cvt(1.0, a.f32), a.cvt(1.0, a.f32)
            if slot >= 0:
                if slot < slot_count:
                    lev = a.Min(a.Max(a.load_scalar(lod, index=(0, lane)), 0), count - 1)
                    index = slot * stride + lev
                    if index != mip:
                        mip = index
                        width = a.load_scalar(widths, index=mip)
                        height = a.load_scalar(heights, index=mip)
                        offset = a.load_scalar(offsets, index=mip)
                    u = _wrap_coordinate(a.load_scalar(uv, index=(0, lane)))
                    v = _wrap_coordinate(a.load_scalar(uv, index=(1, lane)))
                    if flip_v != 0:
                        v = 1.0 - v
                    red, green, blue, error = _sample_cached_mip(
                        atlas, texels, u, v, width, height, offset, mip, atlas_cache, cache_keys,
                    )
                    invalid = invalid | error
                else:
                    invalid = 1
            a.store_scalar(colors, red * base_r, index=(0, lane))
            a.store_scalar(colors, green * base_g, index=(1, lane))
            a.store_scalar(colors, blue * base_b, index=(2, lane))
    return invalid


@a.func
def _lit_colors(colors, light, gamma):
    count = 3 * SHADE_BLOCK
    a.vmaxs(colors, colors, 1e-30, count=count)
    a.bar_v()
    a.vmins(colors, colors, 1.0, count=count)
    a.bar_v()
    a.ln(colors, colors, count=count)
    a.bar_v()
    a.muls(colors, colors, gamma, count=count)
    a.bar_v()
    a.exp(colors, colors, count=count)
    a.bar_v()
    a.muls(colors, colors, 255.0, count=count)
    a.bar_v()
    a.mul(colors, colors, light, repeat=3, src2_rep_stride=0)
    a.bar_v()
    a.vmins(colors, colors, 255.0, count=count)
    a.bar_all()


@a.func
def _display(colors, light, pooled, ids, valid, sample, gamma, background):
    dx, dy = sample % 2, sample // 2
    _lit_colors(colors, light, gamma)
    if background:
        for lane in range(valid):
            if a.load_scalar(ids, index=(dy, 2 * lane + dx)) == NO_TRIANGLE:
                for channel in a.unroll(3):
                    a.store_scalar(colors, BACKGROUND, index=(channel, lane))
        a.bar_all()
    a.add(pooled, pooled, colors, count=3 * SHADE_BLOCK)
    a.bar_v()


@a.func
def _uniform_solid(ids, mask, valid, texture_ids, triangle_count):
    solid = a.cvt(-1, a.i32)
    if valid == SHADE_BLOCK:
        triangle = a.load_scalar(ids, index=(0, 0))
        a.compare_scalar(mask, ids.reframe((1, 4 * SHADE_BLOCK), strides_elements=(4 * SHADE_BLOCK, 1)),
                         triangle, a.CompareMode.EQ, repeat=4)
        a.bar_all()
        equal = True
        for word in a.unroll(4):
            equal = equal and a.load_scalar(mask.reinterpret(a.u64), index=(0, word)) == ~a.cvt(0, a.u64)
        if equal:
            if triangle == NO_TRIANGLE:
                solid = triangle
            elif triangle >= 0 and triangle < triangle_count:
                if a.load_scalar(texture_ids, index=triangle) < 0:
                    solid = triangle
    return solid


@a.func
def _solid_pool(tid, vertices, faces, materials, normals, colors, factors,
                unit, light_work, lx, ly, lz, gamma, pooled):
    if tid == NO_TRIANGLE:
        a.dup(pooled, 4.0 * BACKGROUND, count=3 * SHADE_BLOCK)
    else:
        origin = _point(vertices, a.load_scalar(faces, index=(tid, 0)))
        e0 = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 1))), origin)
        e1 = _subtract(_point(vertices, a.load_scalar(faces, index=(tid, 2))), origin)
        a.dup(normals[0, :], e0[1] * e1[2] - e0[2] * e1[1], count=SHADE_BLOCK)
        a.dup(normals[1, :], e0[0] * e1[1] - e0[1] * e1[0], count=SHADE_BLOCK)
        a.dup(normals[2, :], e0[2] * e1[0] - e0[0] * e1[2], count=SHADE_BLOCK)
        for channel in a.unroll(3):
            base = a.load_scalar(materials, index=(tid, channel))
            a.dup(colors[channel, :], base, count=SHADE_BLOCK)
        a.bar_v()
        _light(factors, normals, unit, light_work, lx, lz, ly)
        _lit_colors(colors, factors, gamma)
        # Keep the same addition order as the four raster samples.
        a.add(pooled, colors, colors, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.add(pooled, pooled, colors, count=3 * SHADE_BLOCK)
        a.bar_v()
        a.add(pooled, pooled, colors, count=3 * SHADE_BLOCK)
    a.bar_v()


@a.func
def _pack_rgb8(pooled, interleave, pixels, integers, half, packed):
    a.muls(pooled, pooled, 0.25, count=3 * SHADE_BLOCK)
    a.bar_v()
    a.gather(pixels, pooled.reframe((1, 3 * SHADE_BLOCK), strides_elements=(3 * SHADE_BLOCK, 1)),
             interleave, repeat=3)
    a.bar_v()
    a.adds(pixels, pixels, 0.5, count=3 * SHADE_BLOCK)
    a.bar_v()
    a.cast(integers, pixels, dst_rep_stride=4, src_rep_stride=8,
           round_mode=a.RoundMode.TRUNC, count=3 * SHADE_BLOCK)
    a.bar_v()
    a.cast(half, integers, round_mode=a.RoundMode.NONE, count=3 * SHADE_BLOCK)
    a.bar_v()
    a.cast(packed, half, dst_rep_stride=4, src_rep_stride=8,
           round_mode=a.RoundMode.TRUNC, count=3 * SHADE_BLOCK)


@a.kernel(mode="vec")
def robo_twin_batch_shade(
    triangles: a.GM[a.i32, ("views", "pixel_pitch")],
    depth: a.GM[a.i64, ("views", "pixel_pitch")],
    vertices: a.GM[a.f32, ("vertex_pitch",)],
    faces: a.GM[a.i64, ("triangle_count", 3)],
    materials: a.GM[a.f32, ("triangle_count", MATERIAL_FIELDS)],
    texture_ids: a.GM[a.i32, ("triangle_count",)],
    world_from_camera: a.GM[a.f32, ("views", 16)],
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
    rgb_pixels: a.i32,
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
    flip_v: a.i32,
    views: a.i32,
):
    positions = vertices.reframe((vertex_count, 3), strides_elements=(3, 1))
    camera_cache = a.alloc(a.f32, [1, 16], space=a.Position.UB)
    camera = camera_cache.reframe((16,), strides_elements=(1,))
    light_cv = (a.load_scalar(light, index=0), a.load_scalar(light, index=1), a.load_scalar(light, index=2))
    gamma, lod_bias = a.load_scalar(light, index=3), a.load_scalar(light, index=4)
    tables = mip_widths, mip_heights, mip_offsets, level_counts
    texels = texture_elements // 3

    ids = a.alloc(a.i32, [2, 2 * SHADE_BLOCK], space=a.Position.UB)
    raw_depth = a.alloc(a.i64, [2, 2 * SHADE_BLOCK], space=a.Position.UB)
    distances = raw_depth.reinterpret(a.f32).reframe((2, 4 * SHADE_BLOCK), strides_elements=(4 * SHADE_BLOCK, 1))
    normals = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    unit = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    light_work = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    factors = a.alloc(a.f32, [1, SHADE_BLOCK], space=a.Position.UB)
    colors = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    pooled = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    uv = a.alloc(a.f32, [2, SHADE_BLOCK], space=a.Position.UB)
    rho = a.alloc(a.f32, [1, SHADE_BLOCK], space=a.Position.UB)
    lod = a.alloc(a.i32, [1, SHADE_BLOCK], space=a.Position.UB)
    interleave = a.alloc(a.u32, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    pixels = a.alloc(a.f32, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    integers = a.alloc(a.i16, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    half = a.alloc(a.f16, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    packed = a.alloc(a.u8, [1, 3 * SHADE_BLOCK], space=a.Position.UB)
    solid_mask = a.alloc(a.u8, [1, 32], space=a.Position.UB)
    solid_keys = a.alloc(a.i32, [1, SOLID_CACHE_ROWS], space=a.Position.UB)
    solid_rgb = a.alloc(a.u8, [SOLID_CACHE_ROWS, 3 * SHADE_BLOCK], space=a.Position.UB)
    atlas_cache = a.alloc(a.f32, [2, MIP_CACHE_FLOATS], space=a.Position.UB)
    cache_keys = a.alloc(a.i64, [1, 4], space=a.Position.UB)
    a.store_scalar(cache_keys, a.cvt(-1, a.i64), index=(0, 0))
    a.store_scalar(cache_keys, a.cvt(-1, a.i64), index=(0, 1))
    shade_flags = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    sample_flags = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    for lane in range(SHADE_BLOCK):
        for channel in a.unroll(3):
            a.store_scalar(interleave, a.cvt(4 * (channel * SHADE_BLOCK + lane), a.u32),
                           index=(0, 3 * lane + channel))
    a.dup(shade_flags, 0, count=8)
    a.dup(sample_flags, 0, count=8)
    a.bar_all()
    # Distribute the blocks of each camera over all vector cores.
    for view in range(views):
        camera_cache <<= world_from_camera[view:view + 1, :]
        a.dup(solid_keys, -1, count=SOLID_CACHE_ROWS)
        a.bar_all()
        camera_rays = rays[view, :]
        fx = a.load_scalar(cameras, index=(view, 0))
        light_x = _rotate(camera, 0, light_cv[0], light_cv[1], light_cv[2])
        light_y = _rotate(camera, 4, light_cv[0], light_cv[1], light_cv[2])
        light_z = _rotate(camera, 8, light_cv[0], light_cv[1], light_cv[2])
        for group in range(a.vec_id(), blocks, a.vec_count()):
            first = group * SHADE_BLOCK
            valid = a.Min(SHADE_BLOCK, rgb_pixels - first)
            _sample_rows(triangles[view, :], depth[view, :], ids, raw_depth, first, valid, width)
            shade_error, sample_error = a.cvt(0, a.i32), a.cvt(0, a.i32)
            solid = _uniform_solid(ids, solid_mask, valid, texture_ids, triangle_count)
            if solid >= 0:
                slot = solid & (SOLID_CACHE_ROWS - 1)
                if a.load_scalar(solid_keys, index=(0, slot)) != solid:
                    _solid_pool(solid, positions, faces, materials, normals, colors, factors,
                                unit, light_work, light_x, light_y, light_z, gamma, pooled)
                    _pack_rgb8(pooled, interleave, pixels, integers, half, packed)
                    a.bar_all()
                    solid_rgb[slot:slot + 1, :] <<= packed
                    a.store_scalar(solid_keys, solid, index=(0, slot))
                    a.bar_all()
                a.ub_to_gm_pad(rgb[view, 3 * first:3 * (first + valid)], solid_rgb[slot, :],
                               1, 3 * valid, 0, 0)
            else:
                a.dup(pooled, 0.0, count=3 * SHADE_BLOCK)
                for sample in range(4):
                    a.dup(normals, 0.0, count=3 * SHADE_BLOCK)
                    a.dup(colors, 0.0, count=3 * SHADE_BLOCK)
                    a.dup(rho, 1.0, count=SHADE_BLOCK)
                    a.bar_all()
                    error, background, textured = _attributes(
                        positions, faces, materials, texture_ids, camera, camera_rays, first,
                        valid, width, fx, ids, distances, sample, normals, uv, rho, triangle_count,
                    )
                    shade_error = shade_error | error
                    a.bar_all()
                    if textured:
                        a.ln(rho, rho, count=SHADE_BLOCK)
                        a.bar_v()
                        a.muls(rho, rho, 1.0 / LN2, count=SHADE_BLOCK)
                        a.bar_v()
                        a.adds(rho, rho, lod_bias, count=SHADE_BLOCK)
                        a.bar_v()
                        a.cast(lod, rho, round_mode=a.RoundMode.TO_EVEN, count=SHADE_BLOCK)
                    _light(factors, normals, unit, light_work, light_x, light_z, light_y)
                    a.bar_all()
                    error = _linear_colors(materials, texture_ids, atlas, tables, ids, uv, lod, colors, valid, sample,
                                           triangle_count, slot_count, mip_stride, texels, flip_v, atlas_cache, cache_keys)
                    sample_error = sample_error | error
                    a.bar_all()
                    _display(colors, factors, pooled, ids, valid, sample, gamma, background)

                _pack_rgb8(pooled, interleave, pixels, integers, half, packed)
                a.bar_all()
                a.ub_to_gm_pad(rgb[view, 3 * first:3 * (first + valid)], packed, 1, 3 * valid, 0, 0)
            a.store_scalar(shade_flags, shade_error, index=(0, 0))
            a.store_scalar(sample_flags, sample_error, index=(0, 0))
            a.bar_all()
            shade_status[view, group:group + 1, :] <<= shade_flags
            sample_status[view, group:group + 1, :] <<= sample_flags
            a.bar_all()
    return rgb, shade_status, sample_status
