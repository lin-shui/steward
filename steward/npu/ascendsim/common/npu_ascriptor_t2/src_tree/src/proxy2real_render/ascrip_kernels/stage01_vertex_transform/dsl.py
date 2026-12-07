"""Transform FP32 entity-local vertices to the v23 camera-space layout."""

import ascriptor.a2 as a

from ..batch_dsl import view_worker
from ..layout import BATCH_MAX_VIEWS


VERTEX_BLOCK = 128
WORDS = 3 * VERTEX_BLOCK
REPEATS = WORDS // 64
POSE_CACHE_ROWS = 512


@a.func
def _two_sum(total, error, x, y, tmp_x, tmp_y):
    a.add(total, x, y, count=WORDS)
    a.bar_v()
    a.sub(tmp_y, total, x, count=WORDS)
    a.bar_v()
    a.sub(tmp_x, total, tmp_y, count=WORDS)
    a.sub(tmp_y, y, tmp_y, count=WORDS)
    a.bar_v()
    a.sub(tmp_x, x, tmp_x, count=WORDS)
    a.bar_v()
    a.add(error, tmp_x, tmp_y, count=WORDS)
    a.bar_v()


@a.func
def _two_product(product, error, x, y, work, planes):
    # Split the 24-bit FP32 significands so each partial product is exact.
    x_hi, x_lo = work[11:11 + planes, :], work[11 + planes:11 + 2 * planes, :]
    y_hi, y_lo = work[11 + 2 * planes:11 + 3 * planes, :], work[11 + 3 * planes:11 + 4 * planes, :]
    hi_hi, lo_hi = work[11 + 4 * planes:11 + 5 * planes, :], work[11 + 5 * planes:11 + 6 * planes, :]
    hi_lo, lo_lo = work[11 + 6 * planes:11 + 7 * planes, :], work[11 + 7 * planes:11 + 8 * planes, :]
    count = planes * WORDS
    a.mul(product, x, y, count=count)
    a.muls(x_hi, x, 4097.0, count=count)
    a.muls(y_hi, y, 4097.0, count=count)
    a.bar_v()
    a.sub(x_lo, x_hi, x, count=count)
    a.sub(y_lo, y_hi, y, count=count)
    a.bar_v()
    a.sub(x_hi, x_hi, x_lo, count=count)
    a.sub(y_hi, y_hi, y_lo, count=count)
    a.bar_v()
    a.sub(x_lo, x, x_hi, count=count)
    a.sub(y_lo, y, y_hi, count=count)
    a.bar_v()

    a.mul(hi_hi, x_hi, y_hi, count=count)
    a.mul(lo_hi, x_lo, y_hi, count=count)
    a.mul(hi_lo, x_hi, y_lo, count=count)
    a.mul(lo_lo, x_lo, y_lo, count=count)
    a.bar_v()
    a.sub(error, product, hi_hi, count=count)
    a.bar_v()
    a.sub(error, error, lo_hi, count=count)
    a.bar_v()
    a.sub(error, error, hi_lo, count=count)
    a.bar_v()
    a.sub(error, lo_lo, error, count=count)
    a.bar_v()


@a.func
def _dot3(out, coordinates, coefficients, work, batch_products=False):
    # Restore product and addition residuals before rounding the dot to FP32.
    if batch_products:
        _two_product(work[:3, :], work[3:6, :], coordinates, coefficients[:3, :], work, 3)
    else:
        for k in a.unroll(3):
            _two_product(work[k, :], work[3 + k, :], coordinates[k, :], coefficients[k, :], work, 1)

    tmp_x, tmp_y = work[9, :], work[10, :]
    _two_sum(work[6, :], work[7, :], work[0, :], work[1, :], tmp_x, tmp_y)
    _two_sum(out, work[8, :], work[6, :], work[2, :], tmp_x, tmp_y)
    correction = work[3, :]
    a.add(correction, correction, work[4, :], count=WORDS)
    a.add(work[7, :], work[7, :], work[8, :], count=WORDS)
    a.bar_v()
    a.add(correction, correction, work[5, :], count=WORDS)
    a.bar_v()
    a.add(correction, work[7, :], correction, count=WORDS)
    a.bar_v()
    a.add(out, out, correction, count=WORDS)
    a.bar_v()


@a.func
def _gather_coordinates(coordinates, packed, offsets):
    for k in a.unroll(3):
        a.gather(coordinates[k, :], packed, offsets, start_idx=k * 4, repeat=REPEATS)
    a.bar_v()


@a.func
def _set_pose_offsets(offsets, lane, row):
    base = row * 64
    for axis in a.unroll(3):
        a.store_scalar(offsets, a.cvt(base + axis * 16, a.u32), index=(0, 3 * lane + axis))


@a.func
def _transform_vertices(
    vertices, entities, poses, world_from_camera, camera_vertices, vertex_count, pose_count, worker, workers,
    camera_shift=None, world_vertices=None, views=None, robotwin=False,
):
    packed = a.alloc(a.f32, [1, WORDS], space=a.Position.UB)
    coordinate_offsets = a.alloc(a.u32, [1, WORDS], space=a.Position.UB)
    pose_offsets = a.alloc(a.u32, [1, WORDS], space=a.Position.UB)
    entity_ids = a.alloc(a.i64, [1, VERTEX_BLOCK], space=a.Position.UB)
    pose_cache = a.alloc(a.f32, [POSE_CACHE_ROWS, 16], space=a.Position.UB)
    camera_pose = a.alloc(a.f32, [1, 16], space=a.Position.UB)
    coordinates = a.alloc(a.f32, [3, WORDS], space=a.Position.UB)
    object_coefficients = a.alloc(a.f32, [4, WORDS], space=a.Position.UB)
    camera_coefficients = a.alloc(a.f32, [4 * BATCH_MAX_VIEWS if robotwin else 4, WORDS],
                                  space=a.Position.UB)
    work = a.alloc(a.f32, [35 if robotwin else 19, WORDS], space=a.Position.UB)

    if not robotwin:
        camera_pose <<= world_from_camera
    if pose_count <= POSE_CACHE_ROWS:
        pose_cache[:pose_count, :] <<= poses[:, :]
    for word in range(WORDS):
        a.store_scalar(coordinate_offsets, a.cvt((word // 3) * 12, a.u32), index=(0, word))
        a.store_scalar(pose_offsets, a.cvt((word % 3) * 4, a.u32), index=(0, word))
    a.bar_all()
    if robotwin:
        translation = a.alloc(a.f32, [1, 8], space=a.Position.UB)
        for view in range(views):
            camera_pose <<= world_from_camera[view, :, :]
            translation <<= camera_shift[view, :, :]
            a.bar_all()
            for k in a.unroll(3):
                a.gather(camera_coefficients[4 * view + k, :], camera_pose, pose_offsets,
                         start_idx=k * 16, repeat=REPEATS)
            a.gather(camera_coefficients[4 * view + 3, :], translation, pose_offsets, repeat=REPEATS)
            a.bar_all()
    else:
        for k in a.unroll(3):
            a.gather(camera_coefficients[k, :], camera_pose, pose_offsets, start_idx=k * 16, repeat=REPEATS)
        a.bar_all()
        for word in range(WORDS):
            a.store_scalar(pose_offsets, a.cvt((word % 3) * 16 + 12, a.u32), index=(0, word))
        a.bar_all()
        a.gather(camera_coefficients[3, :], camera_pose, pose_offsets, repeat=REPEATS)
    a.bar_all()

    if robotwin:
        entity_offsets = a.alloc(a.u32, [1, WORDS], space=a.Position.UB)
        axis_offsets = a.alloc(a.i32, [1, WORDS], space=a.Position.UB)
        entity_words = entity_ids.reinterpret(a.i32)
        row_offsets = pose_offsets.reinterpret(a.i32)
        for word in range(WORDS):
            a.store_scalar(entity_offsets, a.cvt((word // 3) * 8, a.u32), index=(0, word))
            a.store_scalar(axis_offsets, (word % 3) * 16, index=(0, word))
        a.bar_all()

    for base in range(worker * VERTEX_BLOCK, vertex_count, workers * VERTEX_BLOCK):
        valid = a.Min(VERTEX_BLOCK, vertex_count - base)
        start, length = 3 * base, 3 * valid
        if valid < VERTEX_BLOCK:
            a.dup(packed, 0.0, count=WORDS)
            if robotwin:
                a.dup(entity_words, 0, count=2 * VERTEX_BLOCK)
            a.bar_all()
        a.gm_to_ub_pad(packed, vertices[start:start + length], 1, length, 0, 0)
        a.gm_to_ub_pad(entity_ids, entities[base:base + valid], 1, valid, 0, 0)
        a.bar_all()
        if pose_count <= POSE_CACHE_ROWS:
            if robotwin:
                # Pose rows are 64 bytes. Gather each entity into its three component lanes.
                a.gather(row_offsets, entity_words, entity_offsets, repeat=REPEATS)
                a.bar_v()
                a.muls(row_offsets, row_offsets, 64, count=WORDS)
                a.bar_v()
                a.add(row_offsets, row_offsets, axis_offsets, count=WORDS)
            else:
                for lane in range(valid):
                    entity = a.cvt(a.load_scalar(entity_ids, index=(0, lane)), a.i32)
                    _set_pose_offsets(pose_offsets, lane, entity)
        else:
            # Load only the pose rows needed by this vertex block.
            cached = a.cvt(-1, a.i32)
            previous = a.cvt(-1, a.i32)
            for lane in range(valid):
                entity = a.cvt(a.load_scalar(entity_ids, index=(0, lane)), a.i32)
                if entity != previous:
                    cached = cached + 1
                    pose_cache[cached:cached + 1, :] <<= poses[entity:entity + 1, :]
                    previous = entity
                _set_pose_offsets(pose_offsets, lane, cached)
        if robotwin and valid < VERTEX_BLOCK:
            a.bar_all()
        for lane in range(valid, VERTEX_BLOCK):
            _set_pose_offsets(pose_offsets, lane, 0)
        a.bar_all()

        _gather_coordinates(coordinates, packed, coordinate_offsets)
        for k in a.unroll(4):
            a.gather(object_coefficients[k, :], pose_cache, pose_offsets, start_idx=k * 4, repeat=REPEATS)
        a.bar_v()
        _dot3(packed[0, :], coordinates, object_coefficients, work, robotwin)
        a.add(packed, packed, object_coefficients[3, :], count=WORDS)
        a.bar_v()
        if robotwin:
            a.bar_all()
            a.ub_to_gm_pad(world_vertices[start:start + length], packed, 1, length, 0, 0)
            a.bar_all()
            # Each core transforms a vertex block once and reuses it across the camera planes.
            _gather_coordinates(coordinates, packed, coordinate_offsets)
            for view in range(views):
                coefficients = camera_coefficients[4 * view:4 * view + 4, :]
                _dot3(packed[0, :], coordinates, coefficients, work, True)
                a.sub(packed, packed, coefficients[3, :], count=WORDS)
                a.bar_all()
                a.ub_to_gm_pad(camera_vertices[view, start:start + length], packed, 1, length, 0, 0)
                a.bar_all()
        else:
            a.sub(packed, packed, camera_coefficients[3, :], count=WORDS)
            a.bar_v()
            _gather_coordinates(coordinates, packed, coordinate_offsets)
            _dot3(packed[0, :], coordinates, camera_coefficients, work)
            a.bar_all()
            a.ub_to_gm_pad(camera_vertices[start:start + length], packed, 1, length, 0, 0)
            a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_transform_vertices(
    vertices: a.GM[a.f32, ('vertex_words',)],
    entities: a.GM[a.i64, ('vertex_count',)],
    poses: a.GM[a.f32, ('pose_count', 16)],
    world_from_camera: a.GM[a.f32, ("views", 1, 16)],
    camera_vertices: a.GM[a.f32, ("views", 'vertex_pitch',)],
    vertex_count: a.i32,
    vertex_words: a.i32,
    pose_count: a.i32,
    vertex_pitch: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    _transform_vertices(
        vertices, entities, poses, world_from_camera[view, :, :], camera_vertices[view, :vertex_words],
        vertex_count, pose_count, worker, workers,
    )
    return camera_vertices


@a.kernel(mode="vec")
def robo_twin_batch_transform_vertices(
    vertices: a.GM[a.f32, ("vertex_words",)],
    entities: a.GM[a.i64, ("vertex_count",)],
    poses: a.GM[a.f32, ("pose_count", 16)],
    world_from_camera: a.GM[a.f32, ("views", 1, 16)],
    camera_offsets: a.GM[a.f32, ("views", 1, 8)],
    camera_vertices: a.GM[a.f32, ("views", "vertex_pitch")],
    world_vertices: a.GM[a.f32, ("vertex_pitch",)],
    vertex_count: a.i32,
    vertex_words: a.i32,
    pose_count: a.i32,
    vertex_pitch: a.i32,
    views: a.i32,
):
    _transform_vertices(
        vertices, entities, poses, world_from_camera, camera_vertices,
        vertex_count, pose_count, a.vec_id(), a.vec_count(), camera_offsets, world_vertices, views, True,
    )
    return camera_vertices, world_vertices
