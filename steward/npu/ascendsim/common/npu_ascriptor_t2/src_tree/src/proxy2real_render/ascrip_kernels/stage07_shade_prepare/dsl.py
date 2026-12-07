"""Cold-view mode-1 shade attributes with the v23 FP32 device arithmetic."""

import ascriptor.a2 as a

from ..batch_dsl import view_worker

from ..layout import NO_TRIANGLE, SHADE_BLOCK, SHADE_FIELDS, SHADE_META, SHADE_RAYS


ONE_THIRD = 1.0 / 3.0
MAX_FP32 = 3.4028234663852886e38


@a.func
def _dot3(out, left, right, work):
    for k in a.unroll(3):
        a.mul(work[k, :], left[k, :], right[k, :], count=SHADE_BLOCK)
    a.bar_v()
    a.add(out, work[0, :], work[1, :], count=SHADE_BLOCK)
    a.bar_v()
    a.add(out, out, work[2, :], count=SHADE_BLOCK)
    a.bar_v()


@a.func
def _sub_products(out, x, y, z, w, work):
    a.mul(work[0, :], x, y, count=SHADE_BLOCK)
    a.mul(work[1, :], z, w, count=SHADE_BLOCK)
    a.bar_v()
    a.sub(out, work[0, :], work[1, :], count=SHADE_BLOCK)
    a.bar_v()


@a.func
def _ray_denominator(out, normal, rx, ry, work):
    a.mul(work[0, :], normal[0, :], rx, count=SHADE_BLOCK)
    a.mul(work[1, :], normal[1, :], ry, count=SHADE_BLOCK)
    a.bar_v()
    a.add(out, work[0, :], work[1, :], count=SHADE_BLOCK)
    a.bar_v()
    a.add(out, out, normal[2, :], count=SHADE_BLOCK)
    a.bar_v()


@a.func
def _light(out, normal, unit, work, lx, ly, lz):
    _dot3(out, normal, normal, work)
    a.sqrt(out, out, count=SHADE_BLOCK)
    a.bar_v()
    a.vmaxs(out, out, 1e-12, count=SHADE_BLOCK)
    a.bar_v()
    for k in a.unroll(3):
        a.div(unit[k, :], normal[k, :], out, count=SHADE_BLOCK)
    a.bar_v()
    a.muls(work[0, :], unit[0, :], lx, count=SHADE_BLOCK)
    a.muls(work[1, :], unit[1, :], ly, count=SHADE_BLOCK)
    a.muls(work[2, :], unit[2, :], lz, count=SHADE_BLOCK)
    a.bar_v()
    a.add(out, work[0, :], work[1, :], count=SHADE_BLOCK)
    a.bar_v()
    a.add(out, out, work[2, :], count=SHADE_BLOCK)
    a.bar_v()
    a.abs(out, out, count=SHADE_BLOCK)
    a.bar_v()
    a.muls(out, out, 0.7, count=SHADE_BLOCK)
    a.bar_v()
    a.adds(out, out, 0.3, count=SHADE_BLOCK)
    a.bar_v()


@a.func
def _weights(out, rx, ry, nr, origin, edge0, edge1, terms, delta, work, values, center):
    d00, d01, d11 = terms[0, :], terms[1, :], terms[2, :]
    d20, d21, dist = values[0, :], values[1, :], values[2, :]
    den = terms[5, :]
    a.div(dist, terms[4, :], nr, count=SHADE_BLOCK)
    a.bar_v()
    a.mul(delta[0, :], rx, dist, count=SHADE_BLOCK)
    a.mul(delta[1, :], ry, dist, count=SHADE_BLOCK)
    a.sub(delta[2, :], dist, origin[2, :], count=SHADE_BLOCK)
    a.bar_v()
    a.sub(delta[0, :], delta[0, :], origin[0, :], count=SHADE_BLOCK)
    a.sub(delta[1, :], delta[1, :], origin[1, :], count=SHADE_BLOCK)
    a.bar_v()
    _dot3(d20, delta, edge0, work)
    _dot3(d21, delta, edge1, work)
    _sub_products(out[1, :], d11, d20, d01, d21, work)
    _sub_products(out[2, :], d00, d21, d01, d20, work)
    a.div(out[1, :], out[1, :], den, count=SHADE_BLOCK)
    a.div(out[2, :], out[2, :], den, count=SHADE_BLOCK)
    a.bar_all()
    for lane in range(SHADE_BLOCK):
        b = a.load_scalar(out, index=(1, lane))
        c = a.load_scalar(out, index=(2, lane))
        if not (a.load_scalar(terms, index=(3, lane)) > 0.0):
            b = ONE_THIRD
            c = ONE_THIRD
        a.store_scalar(out, (1.0 - b) - c, index=(0, lane))
        a.store_scalar(out, b, index=(1, lane))
        a.store_scalar(out, c, index=(2, lane))
    a.bar_all()
    if center:
        for k in a.unroll(3):
            a.vmaxs(out[k, :], out[k, :], 0.0, count=SHADE_BLOCK)
        a.bar_v()
        for k in a.unroll(3):
            a.vmins(out[k, :], out[k, :], 1.0, count=SHADE_BLOCK)
        a.bar_v()
        a.add(dist, out[0, :], out[1, :], count=SHADE_BLOCK)
        a.bar_v()
        a.add(dist, dist, out[2, :], count=SHADE_BLOCK)
        a.bar_v()
        a.vmaxs(dist, dist, 1e-12, count=SHADE_BLOCK)
        a.bar_v()
        for k in a.unroll(3):
            a.div(out[k, :], out[k, :], dist, count=SHADE_BLOCK)
        a.bar_v()


@a.func
def _cube_face(x, y, z):
    ax, ay, az = a.scalar_abs(x), a.scalar_abs(y), a.scalar_abs(z)
    face = a.cvt(4, a.i32) + a.cvt(z < 0.0, a.i32)
    if ax >= ay and ax >= az:
        face = a.cvt(x < 0.0, a.i32)
    elif ay >= az:
        face = a.cvt(2, a.i32) + a.cvt(y < 0.0, a.i32)
    return face


@a.func
def _cube_ratio(x, y, z, face):
    u = x
    if face == 0:
        u = -z
    elif face == 1:
        u = z
    elif face == 5:
        u = -x
    v = -y
    if face == 2:
        v = z
    elif face == 3:
        v = -z
    major = z
    if face < 2:
        major = x
    elif face < 4:
        major = y
    return u, v, a.Max(a.scalar_abs(major), 1e-20)


@a.func
def _cubemap(floats, integers, z, tex_id, slots, ratios):
    a.bar_all()
    a.dup(ratios, 1.0, count=9 * SHADE_BLOCK)
    a.bar_all()
    for lane in range(SHADE_BLOCK):
        if a.load_scalar(integers, index=(2, lane)) != 0:
            face = _cube_face(a.load_scalar(floats, index=(4, lane)),
                              a.load_scalar(floats, index=(5, lane)),
                              a.load_scalar(z, index=(0, lane)))
            slot = a.load_scalar(slots, index=(a.load_scalar(tex_id, index=(0, lane)), face))
            a.store_scalar(integers, slot, index=(0, lane))
            for ray in a.unroll(3):
                x = a.load_scalar(floats, index=(4 + 2 * ray, lane))
                y = a.load_scalar(floats, index=(5 + 2 * ray, lane))
                u, v, major = _cube_ratio(x, y, a.load_scalar(z, index=(ray, lane)), face)
                a.store_scalar(ratios, u, index=(3 * ray, lane))
                a.store_scalar(ratios, v, index=(3 * ray + 1, lane))
                a.store_scalar(ratios, major, index=(3 * ray + 2, lane))
    a.bar_all()
    for ray in a.unroll(3):
        u, v, major = ratios[3 * ray, :], ratios[3 * ray + 1, :], ratios[3 * ray + 2, :]
        a.div(u, u, major, count=SHADE_BLOCK)
        a.div(v, v, major, count=SHADE_BLOCK)
        a.bar_v()
        a.adds(u, u, 1.0, count=SHADE_BLOCK)
        a.adds(v, v, 1.0, count=SHADE_BLOCK)
        a.bar_v()
        a.muls(u, u, 0.5, count=SHADE_BLOCK)
        a.muls(v, v, 0.5, count=SHADE_BLOCK)
    a.bar_all()
    for lane in range(SHADE_BLOCK):
        if a.load_scalar(integers, index=(2, lane)) != 0:
            for ray in a.unroll(3):
                a.store_scalar(floats, a.load_scalar(ratios, index=(3 * ray, lane)), index=(4 + 2 * ray, lane))
                a.store_scalar(floats, a.load_scalar(ratios, index=(3 * ray + 1, lane)), index=(5 + 2 * ray, lane))


@a.func
def _prepare_shading(
    triangles, vertices, faces, rgba, mode, textures, uv, directions, slots, rays, light, sf, si, status,
    pixels, texture_count, blocks, width, triangle_count, triangle_base, face_base, attribute_base, worker,
    workers,
):
    points = a.alloc(a.f32, [9, SHADE_BLOCK], space=a.Position.UB)
    screen_rays = a.alloc(a.f32, [4, SHADE_BLOCK], space=a.Position.UB)
    material = a.alloc(a.f32, [9, SHADE_BLOCK], space=a.Position.UB)
    normal = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    terms = a.alloc(a.f32, [6, SHADE_BLOCK], space=a.Position.UB)
    work = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    delta = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    values = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    weights = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    safe_rays = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    cube_z = a.alloc(a.f32, [3, SHADE_BLOCK], space=a.Position.UB)
    cube_ratios = a.alloc(a.f32, [9, SHADE_BLOCK], space=a.Position.UB)
    tex_id = a.alloc(a.i32, [1, SHADE_BLOCK], space=a.Position.UB)
    floats = a.alloc(a.f32, [SHADE_FIELDS + SHADE_RAYS, SHADE_BLOCK], space=a.Position.UB)
    integers = a.alloc(a.i64, [SHADE_META, SHADE_BLOCK], space=a.Position.UB)
    state = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    lx, ly, lz = a.load_scalar(light, index=4), a.load_scalar(light, index=5), a.load_scalar(light, index=6)
    a.dup(state, 0, count=8)
    a.bar_all()

    for group in range(worker, blocks, workers):
        base = group * SHADE_BLOCK
        valid = a.Min(SHADE_BLOCK, pixels - base)
        a.dup(points, 0.0, count=9 * SHADE_BLOCK)
        a.dup(screen_rays, 0.0, count=4 * SHADE_BLOCK)
        a.dup(material, 0.0, count=9 * SHADE_BLOCK)
        a.dup(floats[:3, :], 0.0, count=3 * SHADE_BLOCK)
        a.bar_all()

        invalid_index = a.cvt(0, a.i32)
        has_cube = False
        for lane in range(SHADE_BLOCK):
            for field in a.unroll(SHADE_META):
                a.store_scalar(integers, a.cvt(0, a.i64), index=(field, lane))
        for lane in range(valid):
            pixel = base + lane
            triangle = a.load_scalar(triangles, index=pixel)
            if triangle != NO_TRIANGLE:
                rel = triangle - triangle_base
                if rel < 0 or rel >= triangle_count:
                    invalid_index = invalid_index + 1
                else:
                    a.store_scalar(integers, a.cvt(1, a.i64), index=(3, lane))
                    face = face_base + rel
                    attr = attribute_base + rel
                    for corner in a.unroll(3):
                        vertex = a.load_scalar(faces, index=(face, corner))
                        for k in a.unroll(3):
                            a.store_scalar(points, a.load_scalar(vertices, index=(vertex, k)),
                                           index=(3 * corner + k, lane))
                    for ch in a.unroll(3):
                        a.store_scalar(floats, a.load_scalar(rgba, index=(attr, ch)), index=(ch, lane))
                    px, py = pixel % width, pixel // width + width + 1
                    for ri in a.unroll(4):
                        ray_index = (px, py, px + 1, py + 1)
                        a.store_scalar(screen_rays, a.load_scalar(rays, index=ray_index[ri]), index=(ri, lane))
                    md = a.load_scalar(mode, index=attr)
                    if md > 0:
                        tx = a.Max(a.load_scalar(textures, index=attr), 0)
                        if tx >= texture_count:
                            invalid_index = invalid_index + 1
                        else:
                            a.store_scalar(integers, a.cvt(1, a.i64), index=(1, lane))
                            a.store_scalar(integers, a.load_scalar(slots, index=(tx, 0)), index=(0, lane))
                            if md == 2:
                                has_cube = True
                                a.store_scalar(tex_id, tx, index=(0, lane))
                                a.store_scalar(integers, a.cvt(1, a.i64), index=(2, lane))
                                for corner in a.unroll(3):
                                    for k in a.unroll(3):
                                        value = a.load_scalar(directions, index=(attr, 3 * corner + k))
                                        a.store_scalar(material, value, index=(3 * k + corner, lane))
                            else:
                                for corner in a.unroll(3):
                                    for k in a.unroll(2):
                                        value = a.load_scalar(uv, index=(attr, 2 * corner + k))
                                        a.store_scalar(material, value, index=(3 * k + corner, lane))
        a.bar_all()
        origin, edge0, edge1 = points[:3, :], points[3:6, :], points[6:, :]
        for k in a.unroll(3):
            a.sub(edge0[k, :], edge0[k, :], origin[k, :], count=SHADE_BLOCK)
            a.sub(edge1[k, :], edge1[k, :], origin[k, :], count=SHADE_BLOCK)
        a.bar_v()
        for k in a.unroll(3):
            j, l = (k + 1) % 3, (k + 2) % 3
            _sub_products(normal[k, :], edge0[j, :], edge1[l, :], edge0[l, :], edge1[j, :], work)
        _light(floats[3, :], normal, delta, work, lx, ly, lz)
        _dot3(terms[0, :], edge0, edge0, work)
        _dot3(terms[1, :], edge0, edge1, work)
        _dot3(terms[2, :], edge1, edge1, work)
        _sub_products(terms[3, :], terms[0, :], terms[2, :], terms[1, :], terms[1, :], work)
        _dot3(terms[4, :], normal, origin, work)
        _ray_denominator(floats[SHADE_FIELDS, :], normal, screen_rays[0, :], screen_rays[1, :], work)
        _ray_denominator(floats[SHADE_FIELDS + 1, :], normal, screen_rays[2, :], screen_rays[1, :], work)
        _ray_denominator(floats[SHADE_FIELDS + 2, :], normal, screen_rays[0, :], screen_rays[3, :], work)

        a.bar_all()
        invalid_ray = a.cvt(0, a.i32)
        for lane in range(SHADE_BLOCK):
            d = a.load_scalar(terms, index=(3, lane))
            a.store_scalar(terms, d if d > 0.0 else 1.0, index=(5, lane))
            bad = False
            for ray in a.unroll(3):
                nr = a.load_scalar(floats, index=(SHADE_FIELDS + ray, lane))
                finite_nonzero = nr != 0.0 and nr >= -MAX_FP32 and nr <= MAX_FP32
                a.store_scalar(safe_rays, nr if finite_nonzero else 1.0, index=(ray, lane))
                bad = bad or not finite_nonzero
            if bad and a.load_scalar(integers, index=(3, lane)) != 0:
                invalid_ray = invalid_ray + 1
        a.bar_all()

        for ray in range(SHADE_RAYS):
            rx = 2 if ray == 1 else 0
            ry = 3 if ray == 2 else 1
            _weights(weights, screen_rays[rx, :], screen_rays[ry, :], safe_rays[ray, :], origin,
                     edge0, edge1, terms, delta, work, values, ray == 0)
            _dot3(floats[4 + 2 * ray, :], weights, material[:3, :], work)
            _dot3(floats[5 + 2 * ray, :], weights, material[3:6, :], work)
            if has_cube:
                _dot3(cube_z[ray, :], weights, material[6:, :], work)
        if has_cube:
            _cubemap(floats, integers, cube_z, tex_id, slots, cube_ratios)

        a.store_scalar(state, invalid_ray, index=(0, 0))
        a.store_scalar(state, invalid_index, index=(0, 1))
        a.bar_all()
        sf[:, base:base + SHADE_BLOCK] <<= floats
        si[:, base:base + SHADE_BLOCK] <<= integers
        status[group:group + 1, :] <<= state
        a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_prepare_shading(
    triangles: a.GM[a.i32, ("views", 'pixel_pitch',)],
    vertices: a.GM[a.f32, ("views", 'vertex_pitch',)],
    faces: a.GM[a.i64, ('face_count', 3)],
    rgba: a.GM[a.f32, ('attribute_count', 4)],
    mode: a.GM[a.i32, ('attribute_count',)],
    textures: a.GM[a.i32, ('attribute_count',)],
    uv: a.GM[a.f32, ('attribute_count', 6)],
    directions: a.GM[a.f32, ('attribute_count', 9)],
    slots: a.GM[a.i64, ('texture_count', 6)],
    rays: a.GM[a.f32, ("views", 'ray_count',)],
    light: a.GM[a.f32, (8,)],
    sf: a.GM[a.f32, ("views", SHADE_FIELDS + SHADE_RAYS, 'pitch')],
    si: a.GM[a.i64, ("views", SHADE_META, 'pitch')],
    status: a.GM[a.i32, ("views", 'blocks', 8)],
    pixels: a.i32,
    vertex_count: a.i32,
    face_count: a.i32,
    attribute_count: a.i32,
    texture_count: a.i32,
    ray_count: a.i32,
    pitch: a.i32,
    blocks: a.i32,
    width: a.i32,
    triangle_count: a.i32,
    triangle_base: a.i32,
    face_base: a.i32,
    attribute_base: a.i32,
    pixel_pitch: a.i32,
    vertex_pitch: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    vertices_view = vertices[view, :].reframe((vertex_count, 3), strides_elements=(3, 1))
    _prepare_shading(
        triangles[view, :pixels], vertices_view, faces, rgba, mode, textures, uv, directions, slots,
        rays[view, :], light, sf[view, :, :], si[view, :, :], status[view, :, :], pixels, texture_count, blocks,
        width, triangle_count, triangle_base, face_base, attribute_base, worker, workers,
    )
    return sf, si, status
