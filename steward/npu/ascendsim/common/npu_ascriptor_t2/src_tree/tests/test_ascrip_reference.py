import unittest

import torch

from proxy2real_render.ascrip_kernels.layout import Camera, INFINITE_DEPTH_BITS, NO_TRIANGLE
from proxy2real_render.ascrip_kernels.reference import render
from proxy2real_render.ascrip_kernels.stage02_chunk_cull.reference import cull_chunks
from proxy2real_render.ascrip_kernels.stage03_clip_project.reference import Slots, clip_project
from proxy2real_render.ascrip_kernels.stage04_row_spans.reference import Entries, build_entries
from proxy2real_render.ascrip_kernels.stage05_tile_binning.reference import bin_tiles
from proxy2real_render.ascrip_kernels.stage06_tile_raster.reference import raster_tiles
from proxy2real_render.ascrip_kernels.stage07_shade_prepare.reference import Shading, prepare_shading
from proxy2real_render.ascrip_kernels.stage08_texture_lod.reference import Mips, texture_lod
from proxy2real_render.ascrip_kernels.stage09_texture_sample.reference import sample_mode1


def materials(count):
    return {
        "rgba": torch.tensor([[0.5, 0.5, 0.5, 1.0]]).repeat(count, 1),
        "uv": torch.zeros(count, 3, 2),
        "dir": torch.zeros(count, 3, 3),
        "mode": torch.zeros(count, dtype=torch.int64),
        "tex": torch.full((count,), -1),
        "slots": torch.zeros((1, 6), dtype=torch.int64),
        "lw": torch.tensor([[2, 1]]),
        "lh": torch.tensor([[2, 1]]),
        "loff": torch.tensor([[0, 4]]),
        "nlev": torch.tensor([2]),
        "buf": torch.tensor([[0.25] * 3] * 4 + [[0.75] * 3]),
    }


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.camera = Camera((1.0, 1.0, 0.0, 0.0), 11, 11, 1.0)

    def test_chunk_cull_keeps_mixed_entities(self):
        centers = torch.tensor([[0.0, 0.0, 0.25], [1.0, 1.0, 2.0], [100.0, 1.0, 2.0]])
        radii = torch.full((3,), 0.1)
        visible = cull_chunks(centers, radii, torch.tensor([0, 0, -1]),
                              torch.eye(4)[None], torch.eye(4), self.camera)
        self.assertEqual(visible.tolist(), [False, True, True])

    def test_clip_one_outside_emits_two_slots_with_same_id(self):
        vertices = torch.tensor([[0.0, 0.0, 0.5], [8.0, 0.0, 2.0], [0.0, 8.0, 2.0]])
        faces = torch.tensor([[0, 1, 2], [0, 0, 0]])
        slots = clip_project(vertices, faces, torch.arange(2), self.camera)
        self.assertEqual(slots.triangle.tolist(), [0, 0])
        self.assertEqual(slots.depth.tolist(), [[1.0, 2.0, 2.0], [1.0, 2.0, 1.0]])
        cull = Camera(self.camera.intrinsics, 11, 11, 1.0, cull=1.0)
        self.assertEqual(clip_project(vertices, faces, torch.arange(2), cull).triangle.numel(), 0)
        self.assertEqual(clip_project(vertices, faces, torch.arange(2), cull,
                                      exempt=torch.tensor([True, False])).triangle.tolist(), [0, 0])

    def test_span_bound_at_pixel_center_uses_direct_division(self):
        # The FP32 lower bound is exactly 184.5 with division. Multiplication
        # by a rounded reciprocal puts it above the one-pixel bounding box.
        screen = torch.tensor([[[183.726272583, 74.141830444],
                                [183.864868164, 72.007354736],
                                [184.620330811, 71.403923035]]])
        area = torch.tensor([1.528883696])
        slots = Slots(screen, torch.ones((1, 3)), area, area.reciprocal(),
                      torch.tensor([0], dtype=torch.int32),
                      torch.tensor([[184, 71, 1, 3]], dtype=torch.int32))
        entries = build_entries(slots, Camera(self.camera.intrinsics, 256, 256, 1.0))
        self.assertEqual(entries.row.tolist(), [71])
        self.assertEqual(entries.start_x.tolist(), [[184, 0, 0, 0]])
        self.assertEqual(entries.width.tolist(), [[1, 0, 0, 0]])

    def test_spans_split_across_x_and_y_tile_boundaries(self):
        entries = Entries(torch.tensor([3]), torch.tensor([7]), torch.tensor([[6, 8, 0, 0]]),
                          torch.tensor([[5, 1, 0, 0]]))
        jobs = bin_tiles(entries, self.camera)
        self.assertEqual(jobs.offsets.tolist(), [0, 1, 2, 2, 3])
        self.assertEqual(jobs.spans.tolist(), [[3, 7, 6, 2], [3, 7, 8, 3], [3, 8, 8, 1]])

    def test_raster_depth_then_triangle_id_and_background(self):
        unit = torch.tensor([[0.0, 0.0, 1.0], [16.0, 0.0, 1.0], [0.0, 16.0, 1.0]])
        vertices = torch.cat((4 * unit, 2 * unit, 2 * unit))
        faces = torch.arange(9).reshape(3, 3)
        slots = clip_project(vertices, faces, torch.tensor([2, 0, 1]), self.camera)
        entries = build_entries(slots, self.camera)
        depth, triangle = raster_tiles(slots, bin_tiles(entries, self.camera), self.camera)
        self.assertEqual(triangle[0, 8].item(), 1)
        self.assertEqual(depth[0, 8].item(), 0x40000000)
        self.assertEqual(triangle[8, 8].item(), NO_TRIANGLE)
        self.assertEqual(depth[8, 8].item(), INFINITE_DEPTH_BITS)
        image = render(vertices, faces, torch.zeros(9, dtype=torch.int64), torch.eye(4)[None],
                       torch.eye(4), self.camera, materials(3))
        self.assertTrue(torch.equal(image.triangle_raw, triangle))
        self.assertTrue(torch.equal(image.depth_raw_bits, depth))
        self.assertEqual(image.rgb[8, 8].tolist(), [0, 0, 0])

    def test_perspective_depth_is_reciprocal_barycentric(self):
        vertices = torch.tensor([[0.0, 0.0, 1.0], [8.0, 0.0, 2.0], [0.0, 16.0, 4.0]])
        slots = clip_project(vertices, torch.tensor([[0, 1, 2]]), torch.tensor([0]), self.camera)
        jobs = bin_tiles(build_entries(slots, self.camera), self.camera)
        depth, triangle = raster_tiles(slots, jobs, self.camera)
        expected_bits = torch.tensor(32.0 / 27.0, dtype=torch.float32).view(torch.int32).item()
        self.assertEqual(triangle[0, 0].item(), 0)
        self.assertEqual(depth[0, 0].item(), expected_bits)

    def test_mip_lod_and_mode1_quantization(self):
        shade = Shading(torch.tensor([0]), torch.ones((1, 3)), torch.tensor([0.74]),
                        torch.tensor([[[-0.75, 0.25], [-0.25, 0.75], [-0.75, 0.25]]]),
                        torch.tensor([0]), torch.tensor([1]))
        texture = materials(1)
        mips = texture_lod(shade, texture)
        self.assertEqual(mips.levels.tolist(), [[0, 1]])
        self.assertEqual(mips.uv.tolist(), [[0.25, 0.25]])
        self.assertAlmostEqual(mips.blend.item(), 0.5)
        exact = Mips(mips.uv, mips.levels, torch.tensor([0.5]))
        self.assertEqual(sample_mode1(shade, exact, texture, self.camera)[0, 0].tolist(), [95] * 3)

    def test_shade_rejects_zero_ray_plane_denominator(self):
        vertices = torch.tensor([[1.0, 0.0, 2.0], [1.0, 2.0, 2.0], [2.0, 0.0, 4.0]])
        with self.assertRaisesRegex(RuntimeError, "ray-plane denominator"):
            prepare_shading(vertices, torch.tensor([[0, 1, 2]]),
                            torch.tensor([[0]]), self.camera, materials(1))


if __name__ == "__main__":
    unittest.main()
