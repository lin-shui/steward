"""Check the batched A2 operators against small CPU fixtures."""

import argparse
import json
from pathlib import Path

from ascriptor.runtime import OpExec
import torch

from proxy2real_render.ascrip_kernels.layout import (
    BATCH_MAX_VIEWS, CHUNK_SIZE, Camera, INFINITE_DEPTH_BITS, NO_TRIANGLE, PROJECT_GROUP_CAPACITY,
    SHADE_BLOCK, SHADE_FIELDS, SHADE_META, SHADE_RAYS,
)
from proxy2real_render.ascrip_kernels.stage01_vertex_transform.dsl import (
    VERTEX_BLOCK, robocasa_batch_transform_vertices, robo_twin_batch_transform_vertices,
)
from proxy2real_render.ascrip_kernels.stage03_clip_project.dsl import robocasa_batch_clip_project_groups
from proxy2real_render.ascrip_kernels.stage03_clip_project.reference import clip_project
from proxy2real_render.ascrip_kernels.stage04_row_spans.reference import build_entries
from proxy2real_render.ascrip_kernels.stage05_tile_binning.reference import bin_tiles, pack_packets
from proxy2real_render.ascrip_kernels.stage06_tile_raster.dsl import (
    robocasa_batch_raster_tiles_linear, robo_twin_batch_raster_tiles_linear,
)
from proxy2real_render.ascrip_kernels.stage06_tile_raster.reference import raster_tiles
from proxy2real_render.ascrip_kernels.stage07_shade_prepare.reference import Shading
from proxy2real_render.ascrip_kernels.stage08_texture_lod.dsl import MIP_CACHE_ELEMENTS
from proxy2real_render.ascrip_kernels.stage08_texture_lod.reference import texture_lod
from proxy2real_render.ascrip_kernels.stage09_texture_sample.calvin import calvin_batch_shade
from proxy2real_render.ascrip_kernels.stage09_texture_sample.dsl import (
    robocasa_batch_collect_frame_status,
    robocasa_batch_lod_sample,
)
from proxy2real_render.ascrip_kernels.stage09_texture_sample.reference import sample_mode1
from proxy2real_render.ascrip_kernels.stage09_texture_sample.robotwin import robo_twin_batch_shade
from proxy2real_render.custom_op.aclnn import _AclBindings
from proxy2real_render.runtime.device import monitor_card


def vertex_reference(vertices, entities, poses, camera):
    selected = poses[entities]
    dot = torch.einsum("nij,nj->ni", selected[:, :3, :3].double(), vertices.double()).float()
    delta = (dot + selected[:, :3, 3]) - camera[:3, 3]
    return (delta.double() @ camera[:3, :3].double()).float()


def vertices():
    rng = torch.Generator().manual_seed(831)
    size, pose_count = VERTEX_BLOCK + 11, 5
    values = torch.randn((size, 3), generator=rng)
    owners = torch.randint(pose_count, (size,), generator=rng)
    poses = torch.randn((pose_count, 4, 4), generator=rng)
    cameras = torch.randn((BATCH_MAX_VIEWS, 4, 4), generator=rng)
    words = values.numel()
    pitch = (words + 7) // 8 * 8
    output = torch.full((BATCH_MAX_VIEWS, pitch), -765.)
    expected = output.clone()
    for i, camera in enumerate(cameras):
        expected[i, :words] = vertex_reference(values, owners, poses, camera).flatten()
    return ((values.flatten(), owners, poses.reshape(-1, 16), cameras.reshape(BATCH_MAX_VIEWS, 1, 16)),
            (output,), (size, words, pose_count, pitch, BATCH_MAX_VIEWS), (expected,))



def robotwin_vertices():
    inputs, (camera_vertices,), attrs, _ = vertices()
    values, owners, poses, cameras = inputs
    size, words, _, pitch, views = attrs
    selected = poses.view(-1, 4, 4)[owners]
    dots = torch.einsum("nij,nj->ni", selected[:, :3, :3].double(), values.view(-1, 3).double())
    world = dots.float() + selected[:, :3, 3]
    world_vertices = torch.full((pitch,), -765.)
    expected_world = world_vertices.clone()
    expected_world[:words] = world.flatten()
    camera_matrices = cameras.view(views, 4, 4).double()
    shifts = torch.zeros((views, 1, 8))
    expected_camera = camera_vertices.clone()
    for view, camera in enumerate(camera_matrices):
        offset = (camera[:3, 3] @ camera[:3, :3]).float()
        shifts[view, 0, :3] = offset
        expected_camera[view, :words] = ((world.double() @ camera[:3, :3]).float() - offset).flatten()
    return (*inputs, shifts), (camera_vertices, world_vertices), attrs, (expected_camera, expected_world)


def projection():
    front = [0, 1, 2]
    crossing = [3, 1, 2]
    outside = [3, 4, 5]
    face_chunks = [
        [front] * CHUNK_SIZE,
        [crossing] + [front] * (CHUNK_SIZE - 1),
        [crossing] * (CHUNK_SIZE - 1) + [[0, 2, 1]],
        [outside] * CHUNK_SIZE,
        [front] * CHUNK_SIZE,
        [front] * 3,
    ]
    local_faces = torch.tensor([face for chunk in face_chunks for face in chunk], dtype=torch.int64)
    faces = torch.cat((torch.tensor([outside], dtype=torch.int64), local_faces))
    points = torch.tensor([[0., 0., 2.], [16., 0., 2.], [0., 16., 2.],
                           [4., 4., 0.], [12., 4., 0.], [4., 12., 0.]])
    vertices = torch.zeros((3, 24), dtype=torch.float32)
    vertices[:, :points.numel()] = points.flatten()
    visible = [[0, 1, 2, 3, 4, 5], [5, 2, 4, 3, 1, 0], []]
    chunks = torch.zeros((3, 8), dtype=torch.int32)
    extent = torch.zeros((3, 1, 8), dtype=torch.int32)
    for view, ids in enumerate(visible):
        chunks[view, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
        extent[view, 0, 0] = len(ids)
    cam = Camera((1., 1., 0., 0.), 21, 21, 1.)
    params = (*cam.intrinsics, cam.near, cam.cull, cam.width, cam.height)
    cameras = torch.tensor(params).view(1, 1, 8).repeat(3, 1, 1)
    exempt = torch.ones(len(faces), dtype=torch.int8)
    exempt[10:13] = 0
    cameras[:2, 0, 5] = 1
    scratch_f = torch.full((3, 11, PROJECT_GROUP_CAPACITY), -765.)
    scratch_i = torch.full((3, 6, PROJECT_GROUP_CAPACITY), -765, dtype=torch.int32)
    counts = torch.full((3, 1, 8), -765, dtype=torch.int32)
    expected_f, expected_i, expected_counts = scratch_f.clone(), scratch_i.clone(), torch.zeros_like(counts)
    for view, ids in enumerate(visible):
        start = 0
        for chunk in ids:
            first, end = chunk * CHUNK_SIZE, min((chunk + 1) * CHUNK_SIZE, len(local_faces))
            face_ids = torch.arange(first, end)
            cull = Camera(cam.intrinsics, cam.width, cam.height, cam.near, float(cameras[view, 0, 5]))
            slots = clip_project(points, local_faces, face_ids, cull, exempt[1:] if view == 0 else None)
            order = torch.argsort(slots.triangle, stable=True)
            size = len(order)
            stop = start + size
            geometry = torch.cat((slots.screen.flatten(1), slots.depth, slots.area[:, None], slots.inv_area[:, None]),
                                 dim=1)
            triangle = slots.triangle[:, None]
            info = torch.cat((triangle, torch.zeros_like(triangle), slots.bounds), dim=1)
            expected_f[view, :, start:stop] = geometry[order].T
            expected_i[view, :, start:stop] = info[order].T
            start = stop
        aligned = (start + 7) // 8 * 8
        expected_f[view, :, start:aligned] = 0
        expected_i[view, :, start:aligned] = 0
        expected_counts[view, 0, 0] = start
    attrs = (8, len(faces), len(points), len(exempt), PROJECT_GROUP_CAPACITY, 1,
             1, len(local_faces), 0, 1, vertices.shape[1], 3, 0b001)
    return ((chunks, extent, faces, vertices, exempt, cameras), (scratch_f, scratch_i, counts),
            attrs, (expected_f, expected_i, expected_counts))


def raster(reciprocal_first=False):
    h, w = 17, 13
    camera = Camera((1., 1., 0., 0.), w, h, 1.)
    unit = torch.tensor([[0., 0., 1.], [16., 0., 1.], [0., 16., 1.]])
    front = unit * torch.tensor([[2.35], [1.37], [4.11]]) if reciprocal_first else 2 * unit
    vertices = torch.cat((2 * front, front, front))
    slots = clip_project(vertices, torch.arange(9).reshape(3, 3), torch.tensor([2, 0, 1]), camera)
    jobs = bin_tiles(build_entries(slots, camera), camera)
    # Bound covered pixels to an interior interval of the span.
    narrowed_spans = jobs.spans.clone()
    wide = narrowed_spans[:, 3] > 2
    narrowed_spans[wide, 2] += 1
    narrowed_spans[wide, 3] -= 2
    jobs = jobs._replace(spans=narrowed_spans)
    packed = pack_packets(slots, jobs, camera)
    ranges, geometry, spans, tiles_x = packed
    count, geom_rows, span_rows = len(ranges), len(geometry), len(spans)
    ref_depth, ref_id = raster_tiles(slots, jobs, camera, reciprocal_first=reciprocal_first)
    if reciprocal_first:
        division_depth, _ = raster_tiles(slots, jobs, camera)
        assert not torch.equal(ref_depth, division_depth)
    aligned_ranges = (count + 3) // 4 * 8
    packet_ranges = torch.zeros((3, 1, aligned_ranges), dtype=torch.int32)
    packet_ranges[:2, 0, :2 * count] = ranges.flatten()
    geometry = geometry.repeat(3, 1, 1)
    spans = spans.repeat(3, 1, 1)
    spans[1, 3::4] = torch.where(spans[1, 3::4] != NO_TRIANGLE, spans[1, 3::4] - 2, NO_TRIANGLE)

    pixels = w * h
    pitch = (pixels + 7) // 8 * 8
    depth = torch.full((3, pitch), -765, dtype=torch.int64)
    ids = torch.full((3, pitch), -765, dtype=torch.int32)
    expected_depth, expected_id = depth.clone(), ids.clone()
    expected_depth[:2, :pixels] = ref_depth.flatten()
    expected_depth[2, :pixels] = INFINITE_DEPTH_BITS
    expected_id[0, :pixels] = ref_id.flatten()
    expected_id[1, :pixels] = torch.where(ref_id != NO_TRIANGLE, ref_id - 2, NO_TRIANGLE).flatten()
    expected_id[2, :pixels] = NO_TRIANGLE
    return ((packet_ranges, geometry, spans), (depth, ids),
            (count, tiles_x, geom_rows, span_rows, h, w, aligned_ranges, pitch, 3),
            (expected_depth, expected_id))


def status():
    groups = 67
    flags = (77, 512, 8193, 19, 6, 1, 0, 0)
    extents = tuple(torch.tensor([value] + [0] * 7, dtype=torch.int32).view(1, 1, 8).repeat(3, 1, 1)
                    for value in flags[:4])
    shading = torch.zeros((3, groups, 8), dtype=torch.int32)
    sampling = torch.zeros_like(shading)
    shading[:, 0, 1], shading[:, -1, 0] = 4, 2
    sampling[:, 64, 0] = 1
    sampling[:, -1, 1] = 1  # Ignore the reserved status word.
    inputs = (*extents, shading, sampling)
    extents[0][1, 0, 0] = 500
    shading[0].zero_()
    sampling[1].zero_()
    output = torch.empty((3, 1, 8), dtype=torch.int32)
    expected = torch.tensor([[77, 512, 8193, 19, 0, 1, 0, 0],
                             [500, 512, 8193, 19, 6, 0, 0, 0], flags], dtype=torch.int32).reshape_as(output)
    return inputs, (output,), (groups, 3), (expected,)


def lod_sample(slots):
    pixels, views = 9, 3
    camera = Camera((1., 1., 0., 0.), pixels, 1, 1.)
    hit = pixels - 1
    mode = torch.tensor([0, 1, 2, 1, 2, 1, 1, 0], dtype=torch.int64)
    origins = torch.tensor([[.125, .125], [-.25, .75], [.5, 1.25], [-1.5, .5],
                            [.5, -.25], [.27, .56], [.75, .5], [.125, .25]])
    step = torch.tensor([[.5, 0], [0, .75]])
    uv = torch.cat((origins[:, None], origins[:, None] + step), dim=1)
    widths = torch.tensor([[4, 2, 1]], dtype=torch.int64).repeat(slots, 1)
    heights = widths.clone()
    offsets = torch.tensor([[0, 16, 20]], dtype=torch.int64).repeat(slots, 1)
    levels = torch.full((slots,), 3, dtype=torch.int64)
    albedo = torch.arange(hit * 3, dtype=torch.float32).reshape(hit, 3) / 32 + 0.2
    lights = torch.full((hit,), 0.85)
    atlas = ((torch.arange(63, dtype=torch.float32) % 13) / 12).reshape(21, 3)
    materials = dict(buf=atlas, lw=widths, lh=heights, loff=offsets, nlev=levels)

    sf = torch.zeros((views, SHADE_FIELDS + SHADE_RAYS, SHADE_BLOCK), dtype=torch.float32)
    si = torch.zeros((views, SHADE_META, SHADE_BLOCK), dtype=torch.int64)
    rgb_pitch = (pixels * 3 + 31) // 32 * 32
    rgb = torch.full((views, rgb_pitch), 231, dtype=torch.uint8)
    expected = rgb.clone()
    for view in range(views):
        shade = Shading(torch.arange(hit), albedo - view * 0.1, lights, uv,
                        torch.full((hit,), slots - 1 if view == 2 else 0, dtype=torch.int64), mode)
        sf[view, :3, :hit] = shade.albedo.T
        sf[view, 3, :hit] = lights
        sf[view, 4:10, :hit] = uv.reshape(hit, 6).T
        si[view, 0, :hit] = shade.slot
        si[view, 1, :hit] = mode > 0
        si[view, 2, :hit] = mode == 2
        si[view, 3, :hit] = 1
        expected[view, :pixels * 3] = sample_mode1(shade, texture_lod(shade, materials), materials, camera).flatten()
    flags = torch.empty((views, 1, 8), dtype=torch.int32)
    inputs = sf, si, widths.flatten(), heights.flatten(), offsets.flatten(), levels, atlas.flatten()
    attrs = pixels, SHADE_BLOCK, 1, widths.numel(), slots, widths.shape[1], atlas.numel(), 3 * pixels, rgb_pitch, views
    return inputs, (rgb, flags), attrs, (expected, torch.zeros_like(flags))



def robotwin_shading(width, *, uniform=False):
    height, views = 12 if uniform else 6, 2
    pixels = width * height
    pitch = (pixels + 7) // 8 * 8
    out_pixels = pixels // 4
    blocks = (out_pixels + SHADE_BLOCK - 1) // SHADE_BLOCK
    rgb_pitch = (out_pixels * 3 + 31) // 32 * 32
    ids = torch.full((views, pitch), NO_TRIANGLE, dtype=torch.int32)
    depth = torch.full((views, pitch), INFINITE_DEPTH_BITS, dtype=torch.int64)
    # Each 2×2 cell combines material color, wrapped mip 0, mip 1 and background.
    depth_1 = torch.tensor(1.).view(torch.int32)
    depth_2 = torch.tensor(2.).view(torch.int32)
    for view in range(views):
        mask = ids[view, :pixels].view(height, width)
        mask[::2, ::2] = 0
        mask[::2, 1::2] = 1
        mask[1::2, view::2] = 1
        bits = depth[view, :pixels].view(height, width)
        bits[::2, :] = depth_1
        bits[1::2, view::2] = depth_2
        if uniform:
            for group in range(height // 2):
                triangle = NO_TRIANGLE if group % 3 == view else 0
                mask[2 * group:2 * group + 2, :] = triangle
    world = torch.tensor([0., 0., 1., 1., 0., 1., 0., 1., 1.] + [0.] * 7)
    faces = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int64)
    materials = torch.tensor([[.64, .16, .04] + [0.] * 7, [1., 1., 1.] + [-.25, 1.25] * 3 + [2.]])
    tex_ids = torch.tensor([-1, 0], dtype=torch.int32)
    camera = torch.eye(4).reshape(1, 16).repeat(views, 1)
    intrinsics = torch.tensor([2., 2., 0., 0., .1, 0., width, height]).repeat(views, 1)
    ray_count = width + height + 2
    rays = torch.zeros((views, ray_count))
    light = torch.tensor([0., 0., 1., .5, 0., 0., 0., 0.])
    mip_size = torch.tensor([2, 1], dtype=torch.int64)
    offsets = torch.tensor([0, 4], dtype=torch.int64)
    levels = torch.tensor([2], dtype=torch.int64)
    atlas = torch.tensor([[0., 0., 0.], [.04, .64, .16], [.16, .04, .64], [1., 1., 1.], [.16, .04, .64]])
    rgb = torch.full((views, rgb_pitch), 231, dtype=torch.uint8)
    flags = torch.zeros((views, blocks, 8), dtype=torch.int32)
    expected = rgb.clone()
    draft = torch.cat((materials[:1, :3], atlas[[1, 4]])).sqrt() * 255
    expected_rgb = ((draft.sum(0) + 185.) * .25 + .5).to(torch.uint8)
    expected[:, :out_pixels * 3] = expected_rgb.repeat(out_pixels)
    if uniform:
        solid = (materials[0, :3].sqrt() * 255 + .5).to(torch.uint8)
        for view in range(views):
            groups = expected[view, :out_pixels * 3].view(height // 2, width // 2, 3)
            for group in range(height // 2):
                groups[group] = 185 if group % 3 == view else solid
    return ((ids, depth, world, faces, materials, tex_ids, camera, intrinsics, rays, light,
             mip_size, mip_size, offsets, levels, atlas.flatten()),
            (rgb, flags.clone(), flags.clone()),
            (out_pixels, width, pitch, 3, len(world), len(faces), ray_count, blocks, 2, 1, 2, atlas.numel(),
             rgb_pitch, 0, views),
            (expected, flags, flags))


def robotwin_aligned_raster():
    height, width, views = 8, 8, 2
    depths = (4., 2., 2., 2., 1.)
    face_ids = (0, 9, 5, -3, 12)
    packet_count = len(depths)
    ranges = torch.tensor([0, packet_count] + [0] * 6, dtype=torch.int32).reshape(1, 1, -1).repeat(views, 1, 1)
    geometry = torch.empty((views, packet_count, 10, 8))
    spans = torch.empty((views, packet_count, 4, 8), dtype=torch.int32)
    for packet, (z, tid) in enumerate(zip(depths, face_ids, strict=True)):
        geometry[:, packet] = torch.tensor([0., 0., 16., 0., 0., 16., z, z, z, 1 / 256]).view(10, 1)
        spans[:, packet, 0] = torch.arange(8)
        spans[:, packet, 1] = 2 if packet == packet_count - 1 else 0
        spans[:, packet, 2] = 6 if packet == packet_count - 1 else 8
        spans[:, packet, 3] = tid
    output = torch.empty((views, height * width), dtype=torch.int64)
    ids = torch.empty_like(output, dtype=torch.int32)
    expected_depth = torch.full((height, width), 2.).view(torch.int32).to(torch.int64)
    expected_depth[:, 2:6] = torch.tensor(1.).view(torch.int32)
    expected_ids = torch.full((height, width), -3, dtype=torch.int32)
    expected_ids[:, 2:6] = 12
    inputs = ranges, geometry.flatten(1, 2), spans.flatten(1, 2)
    attrs = 1, 1, packet_count * 10, packet_count * 4, height, width, 8, width * height, views
    return (inputs, (output, ids), attrs,
            (expected_depth.reshape(1, -1).repeat(views, 1), expected_ids.reshape(1, -1).repeat(views, 1)))


def calvin_shading():
    width, height, views = 23, 3, 2
    pixels = width * height
    pitch = (pixels + 7) // 8 * 8
    rgb_pitch = (3 * pixels + 31) // 32 * 32
    blocks = (pixels + SHADE_BLOCK - 1) // SHADE_BLOCK
    ids = torch.full((views, pitch), NO_TRIANGLE, dtype=torch.int32)
    z = torch.full((views, pitch), float("inf"))
    ids[:, [0, 1, 2, 65]] = torch.tensor([0, 1, 1, 1], dtype=torch.int32)
    just_beyond_far = torch.nextafter(torch.tensor(2.), torch.tensor(float("inf")))
    z[:, [0, 1, 2, 65]] = torch.tensor([1., 2., just_beyond_far, 2.])
    bits = z.view(torch.int32).to(torch.int64)
    vertices = torch.tensor([0., 0., 2., 1., 0., 2., 0., 1., 2.] + [0.] * 7).repeat(views, 1)
    faces = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int64)
    owners = torch.tensor([0, 1], dtype=torch.int32)
    uv = torch.tensor([[0.] * 6, [-.25, .25, .125, .25, -.25, .25]])
    slots = torch.tensor([-1, 0], dtype=torch.int32)
    entity_rgb = torch.tensor([[.5, .25, 1.], [1., .5, .75]])
    cameras = torch.tensor([[1., 1., 0., 0., .01, 1., width, height]]).repeat(views, 1)
    far = torch.zeros((views, 8))
    far[:, 0] = torch.tensor([2., 1.5])
    ray_count = width + height + 2
    rays = torch.zeros((views, ray_count))
    light = torch.tensor([0., 0., 1., 0., 0., 0., 0., 0.])
    sizes = torch.tensor([2, 1], dtype=torch.int64)
    offsets = torch.tensor([0, 4], dtype=torch.int64)
    levels = torch.tensor([2], dtype=torch.int64)
    atlas = torch.tensor([[0., 0., 0.]] * 3 + [[.5, .125, .75], [.25, .75, .5]])
    rgb = torch.full((views, rgb_pitch), 231, dtype=torch.uint8)
    visible_ids = torch.full_like(ids, -99)
    visible_bits = torch.full_like(bits, -99)
    flags = torch.zeros((views, blocks, 8), dtype=torch.int32)
    expected_ids, expected_bits, expected_rgb = visible_ids.clone(), visible_bits.clone(), rgb.clone()
    expected_ids[:, :pixels] = NO_TRIANGLE
    expected_bits[:, :pixels] = INFINITE_DEPTH_BITS
    expected_rgb[:, :3 * pixels] = 0
    expected_ids[:, 0], expected_bits[:, 0] = 0, bits[:, 0]
    expected_rgb[:, :3] = (entity_rgb[0] * 255 + .5).to(torch.uint8)
    weight = torch.log2(torch.tensor(1.5))
    color = ((atlas[3] * (1 - weight) + atlas[4] * weight) * entity_rgb[1] * 255 + .5).to(torch.uint8)
    for pixel in (1, 65):
        expected_ids[0, pixel], expected_bits[0, pixel] = 1, bits[0, pixel]
        expected_rgb[0, 3 * pixel:3 * pixel + 3] = color
    inputs = (ids, bits, vertices, faces, owners, uv, slots, entity_rgb, cameras, far, rays, light,
              sizes, sizes, offsets, levels, atlas.flatten())
    attrs = (pixels, width, pitch, 3, vertices.shape[1], len(faces), len(entity_rgb), ray_count,
             blocks, sizes.numel(), len(levels), len(sizes), atlas.numel(), rgb_pitch, views)
    return (inputs, (rgb, visible_ids, visible_bits, flags.clone(), flags.clone()), attrs,
            (expected_rgb, expected_ids, expected_bits, flags, flags))


def execute(args):
    hardware = args.launcher == "aclnn"
    bindings = _AclBindings(torch.device("npu:0"), args.cann_path, args.vendor) if hardware else None
    cases = ((robocasa_batch_transform_vertices, "RobocasaBatchTransformVertices", vertices, 6),
             (robo_twin_batch_transform_vertices, "RoboTwinBatchTransformVertices", robotwin_vertices, 6),
             (robocasa_batch_clip_project_groups, "RobocasaBatchClipProjectGroups", projection, 6),
             (robocasa_batch_raster_tiles_linear, "RobocasaBatchRasterTilesLinear", raster, 6),
             (robo_twin_batch_raster_tiles_linear, "RoboTwinBatchRasterTilesLinear", lambda: raster(True), 6),
             (robo_twin_batch_raster_tiles_linear, "RoboTwinBatchRasterTilesLinear", robotwin_aligned_raster, 6),
             (robocasa_batch_collect_frame_status, "RobocasaBatchCollectFrameStatus", status, 3),
             (robocasa_batch_lod_sample, "RobocasaBatchLodSample", lambda: lod_sample(2), 6),
             (robocasa_batch_lod_sample, "RobocasaBatchLodSample", lambda: lod_sample(MIP_CACHE_ELEMENTS // 3 + 1), 6),
             (robo_twin_batch_shade, "RoboTwinBatchShade", lambda: robotwin_shading(128), 6),
             (robo_twin_batch_shade, "RoboTwinBatchShade", lambda: robotwin_shading(6), 6),
             (robo_twin_batch_shade, "RoboTwinBatchShade", lambda: robotwin_shading(128, uniform=True), 6),
             (calvin_batch_shade, "CalvinBatchShade", calvin_shading, 6))
    results = {}
    try:
        for index, (kernel, name, fixture, blocks) in enumerate(cases):
            inputs, outputs, attrs, expected = fixture()
            if hardware:
                inputs, outputs = (tuple(t.npu() for t in group) for group in (inputs, outputs))
                op = bindings._bind(name, inputs, attrs, outputs)
                op.launch()
                actual = outputs
            else:
                op = OpExec(kernel, launcher=args.launcher, blocks=blocks, seed_outputs=True,
                            out_dir=args.output / str(index))
                actual = op(*inputs, *outputs, *attrs)
                if isinstance(actual, torch.Tensor):
                    actual = (actual,)
            max_depth_ulp = 0
            for field, (found, want) in enumerate(zip(actual, expected, strict=True)):
                actual_bits = found.cpu().view(torch.int32) if found.dtype == torch.float32 else found.cpu()
                expected_bits = want.view(torch.int32) if want.dtype == torch.float32 else want
                if hardware and name == "RoboTwinBatchRasterTilesLinear" and field == 0 and fixture != robotwin_aligned_raster:
                    # CANN vector division can round one bit away from the CPU fixture.
                    max_depth_ulp = int((actual_bits - expected_bits).abs().max())
                    assert max_depth_ulp <= 1, (name, max_depth_ulp)
                else:
                    assert torch.equal(actual_bits, expected_bits), name
            label = f"{name}_{attrs[4]}" if name == "RobocasaBatchLodSample" else name
            if name == "RoboTwinBatchShade":
                label = f"{name}_{attrs[1]}x{attrs[0] * 4 // attrs[1]}"
            if fixture == robotwin_aligned_raster:
                label = f"{name}_aligned"
            views = outputs[0].shape[0]
            results[label] = dict(views=views, exact=max_depth_ulp == 0)
            if max_depth_ulp:
                results[label]["max_depth_ulp"] = max_depth_ulp
        return results
    finally:
        if bindings is not None:
            bindings.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", required=True, choices=("sim", "pipesim", "aclnn"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vendor", type=Path)
    parser.add_argument("--cann-path", type=Path)
    parser.add_argument("--card", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.launcher == "aclnn":
        import torch_npu  # noqa: F401

        if args.card is None or args.cann_path is None or args.vendor is None:
            parser.error("ACLNN requires an installed vendor, CANN and physical card")
        with monitor_card(args.card, args.output / "device_processes.jsonl", Path(".runtime/cache")) as monitor:
            torch.npu.set_device(0)
            report = execute(args)
        report["device"] = dict(card=monitor.card, samples=monitor.samples,
                                worker_samples=monitor.worker_samples, pid=monitor.pid)
    else:
        report = execute(args)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
