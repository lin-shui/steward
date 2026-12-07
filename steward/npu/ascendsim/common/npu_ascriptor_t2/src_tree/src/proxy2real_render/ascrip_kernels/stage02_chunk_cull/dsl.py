"""Frustum culling and dense chunk selection for a cold single view."""

import ascriptor.a2 as a

from ..batch_dsl import view_worker


from ..layout import CULL_GROUP


@a.func
def _world_component(poses, owner, row, x, y, z):
    return (
        a.load_scalar(poses, index=(owner, row * 4)) * x
        + a.load_scalar(poses, index=(owner, row * 4 + 1)) * y
        + a.load_scalar(poses, index=(owner, row * 4 + 2)) * z
        + a.load_scalar(poses, index=(owner, row * 4 + 3))
    )


@a.func
def _cull_chunks(
    owners, centers, radii, poses, world_from_camera, camera, scratch, counts, chunk_count, group_count, worker,
    workers,
):
    ids = a.alloc(a.i32, [1, CULL_GROUP], space=a.Position.UB)
    count_row = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    plane_norms = a.alloc(a.f32, [1, 8], space=a.Position.UB)
    fx = a.load_scalar(camera, index=(0, 0))
    fy = a.load_scalar(camera, index=(0, 1))
    cx = a.load_scalar(camera, index=(0, 2))
    cy = a.load_scalar(camera, index=(0, 3))
    near = a.load_scalar(camera, index=(0, 4))
    right = a.load_scalar(camera, index=(0, 6)) - cx
    bottom = a.load_scalar(camera, index=(0, 7)) - cy
    plane_squares = (fx * fx + cx * cx, fx * fx + right * right,
                     fy * fy + cy * cy, fy * fy + bottom * bottom)
    # Use the AIV square-root instruction for the four plane lengths.
    for lane in a.unroll(4):
        a.store_scalar(plane_norms, plane_squares[lane], index=(0, lane))
        a.store_scalar(plane_norms, 0.0, index=(0, lane + 4))
    a.bar_all()
    a.sqrt(plane_norms, plane_norms, count=8)
    a.bar_all()
    left_norm = a.load_scalar(plane_norms, index=(0, 0))
    right_norm = a.load_scalar(plane_norms, index=(0, 1))
    top_norm = a.load_scalar(plane_norms, index=(0, 2))
    bottom_norm = a.load_scalar(plane_norms, index=(0, 3))

    r00 = a.load_scalar(world_from_camera, index=(0, 0))
    r01 = a.load_scalar(world_from_camera, index=(0, 1))
    r02 = a.load_scalar(world_from_camera, index=(0, 2))
    tx = a.load_scalar(world_from_camera, index=(0, 3))
    r10 = a.load_scalar(world_from_camera, index=(0, 4))
    r11 = a.load_scalar(world_from_camera, index=(0, 5))
    r12 = a.load_scalar(world_from_camera, index=(0, 6))
    ty = a.load_scalar(world_from_camera, index=(0, 7))
    r20 = a.load_scalar(world_from_camera, index=(0, 8))
    r21 = a.load_scalar(world_from_camera, index=(0, 9))
    r22 = a.load_scalar(world_from_camera, index=(0, 10))
    tz = a.load_scalar(world_from_camera, index=(0, 11))

    a.dup(count_row, 0, count=8)
    a.bar_all()
    for group in range(worker, group_count, workers):
        first = group * CULL_GROUP
        end = a.Min(first + CULL_GROUP, chunk_count)
        count = a.cvt(0, a.i32)
        for chunk in range(first, end):
            owner = a.load_scalar(owners, index=chunk)
            visible = owner < 0
            if owner >= 0:
                x0 = a.load_scalar(centers, index=(chunk, 0))
                y0 = a.load_scalar(centers, index=(chunk, 1))
                z0 = a.load_scalar(centers, index=(chunk, 2))
                dx = _world_component(poses, owner, 0, x0, y0, z0) - tx
                dy = _world_component(poses, owner, 1, x0, y0, z0) - ty
                dz = _world_component(poses, owner, 2, x0, y0, z0) - tz
                x = (dx * r00 + dy * r10) + dz * r20
                y = (dx * r01 + dy * r11) + dz * r21
                z = (dx * r02 + dy * r12) + dz * r22
                radius = a.load_scalar(radii, index=chunk) * 1.0001 + 1e-6
                outside = ((z + radius < near)
                           | (fx * x + cx * z < -radius * left_norm)
                           | (right * z - fx * x < -radius * right_norm)
                           | (fy * y + cy * z < -radius * top_norm)
                           | (bottom * z - fy * y < -radius * bottom_norm))
                visible = not outside
            if visible:
                a.store_scalar(ids, chunk, index=(0, count))
                count = count + 1
        aligned = a.Align8(count)
        for lane in range(count, aligned):
            a.store_scalar(ids, -1, index=(0, lane))
        a.store_scalar(count_row, count, index=(0, 0))
        a.bar_all()
        if aligned > 0:
            scratch[group, :aligned] <<= ids[0, :aligned]
        counts[group:group + 1, :] <<= count_row
        a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_cull_chunks(
    owners: a.GM[a.i64, ('chunk_count',)],
    centers: a.GM[a.f32, ('chunk_count', 3)],
    radii: a.GM[a.f32, ('chunk_count',)],
    poses: a.GM[a.f32, ('pose_count', 16)],
    world_from_camera: a.GM[a.f32, ("views", 1, 16)],
    camera: a.GM[a.f32, ("views", 1, 8)],
    scratch: a.GM[a.i32, ("views", 'group_count', CULL_GROUP)],
    counts: a.GM[a.i32, ("views", 'group_count', 8)],
    chunk_count: a.i32,
    pose_count: a.i32,
    group_count: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    _cull_chunks(
        owners, centers, radii, poses, world_from_camera[view, :, :], camera[view, :, :], scratch[view, :, :],
        counts[view, :, :], chunk_count, group_count, worker, workers,
    )
    return scratch, counts


@a.func
def _compact_visible_chunks(scratch, counts, chunks, extent, group_count):
    incoming = a.alloc(a.i32, [1, CULL_GROUP], space=a.Position.UB)
    outgoing = a.alloc(a.i32, [1, CULL_GROUP], space=a.Position.UB)
    count_row = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    emitted = a.cvt(0, a.i32)
    used = a.cvt(0, a.i32)
    a.dup(count_row, 0, count=8)
    a.bar_all()
    for group in range(group_count):
        count = a.load_scalar(counts, index=(group, 0))
        if count > 0:
            aligned = a.Align8(count)
            incoming[0, :aligned] <<= scratch[group, :aligned]
            a.bar_all()
            for lane in range(count):
                chunk = a.load_scalar(incoming, index=(0, lane))
                a.store_scalar(outgoing, chunk, index=(0, used))
                used = used + 1
                if used == CULL_GROUP:
                    a.bar_all()
                    chunks[emitted:emitted + CULL_GROUP] <<= outgoing[0, :]
                    a.bar_all()
                    emitted = emitted + CULL_GROUP
                    used = a.cvt(0, a.i32)
    aligned = a.Align8(used)
    for lane in range(used, aligned):
        a.store_scalar(outgoing, -1, index=(0, lane))
    a.store_scalar(count_row, emitted + used, index=(0, 0))
    a.bar_all()
    if aligned > 0:
        chunks[emitted:emitted + aligned] <<= outgoing[0, :aligned]
    extent <<= count_row
    a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_compact_visible_chunks(
    scratch: a.GM[a.i32, ("views", 'group_count', CULL_GROUP)],
    counts: a.GM[a.i32, ("views", 'group_count', 8)],
    chunks: a.GM[a.i32, ("views", 'chunk_capacity',)],
    extent: a.GM[a.i32, ("views", 1, 8)],
    group_count: a.i32,
    chunk_capacity: a.i32,
    views: a.i32,
):
    view = a.vec_id()
    if view < views:
        _compact_visible_chunks(
            scratch[view, :, :], counts[view, :, :], chunks[view, :], extent[view, :, :], group_count,
        )
    return chunks, extent
