import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from proxy2real_render.cli import draw
from proxy2real_render.loaders.guava import Snapshot
from proxy2real_render.loaders.mujoco import Episode
from proxy2real_render.loaders.mujoco_materials import prepare_scene
from proxy2real_render.scene import CameraView, Frame


def write_episode(root, benchmark, *, nested_texture):
    episode_id = "suite/task/episode_0"
    episode = root / episode_id
    episode.mkdir(parents=True)
    (episode / "meta.json").write_text(json.dumps(dict(
        format="bench_pairs-v1", bench=benchmark, suite="suite",
        task="task", demo="episode_0", pack="geometry.npz",
        pack_info={"hash": "fixture"}, H=2, W=2, cams={"top": {}}, num_frames=1,
    )))
    np.save(episode / "ent_pose.npy", np.array([[[0, 0, 0, 1.0, 0, 0, 0.5]]]))
    np.savez(episode / "cams.npz", **{"top/K": np.eye(3), "top/Twc_cv": np.eye(4)[None]})
    np.savez(root / "geometry.npz", V=[[0, 0, 1], [1, 0, 1], [0, 1, 1]],
             F=[[0, 1, 2]], vobj=[0, 0, 0], ent_cls=[0], near=0.1)
    folder = root / "suite/task" if nested_texture else root
    texture = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 0], [255, 255, 0]]], np.uint8)
    np.savez(folder / "texpack_fixture.npz", tri_rgba=[[1, 1, 1, 0.5]],
             tri_mode=[1], tri_tex=[0], tri_uv=np.zeros((1, 3, 2)), tri_dir=np.zeros((1, 3, 3)),
             tex_meta=json.dumps({"n_images": 1, "textures": [{"slots": [0]}]}), tex_0=texture)
    return Episode(root, root, episode_id, benchmark=benchmark)


class EmbeddedMaterialsTest(unittest.TestCase):
    def test_aloha_replays_poses_and_prepares_embedded_mips(self):
        with TemporaryDirectory() as directory:
            saved = write_episode(Path(directory), "aloha_sim", nested_texture=False)
            frame = saved.frame(0, ("top",))
            np.testing.assert_array_equal(frame.poses[0, :2, :2], [[0.5, -1.0], [1.0, 0.5]])
            self.assertEqual(len(saved.input_files()), 5)
            self.assertEqual(frame.views[0].cull, 0.0)
            scene, near = prepare_scene(saved, torch.device("cpu"))

        self.assertEqual(near, 0.1)
        self.assertEqual(scene["mode"].tolist(), [1])
        self.assertEqual(scene["ex"].tolist(), [0])
        self.assertEqual(scene["slots"].tolist(), [[0] * 6])
        self.assertEqual(scene["loff"].tolist(), [[0, 4]])
        self.assertEqual(scene["nlev"].tolist(), [2])
        torch.testing.assert_close(scene["buf"][4], torch.tensor([0.5, 0.5, 0.0]))

    def test_libero_family_uses_nested_texpack_and_keeps_translucent_faces(self):
        for benchmark in ("libero", "libero_plus", "libero_pro"):
            with self.subTest(benchmark=benchmark), TemporaryDirectory() as directory:
                root = Path(directory)
                saved = write_episode(root, benchmark, nested_texture=True)
                frame = saved.frame(0, ("top",))
                np.testing.assert_allclose(frame.poses[0, :2, :2], [[0.6, -0.8], [0.8, 0.6]])
                self.assertEqual(frame.views[0].cull, 1.0)
                self.assertIn(root / "suite/task/texpack_fixture.npz", saved.input_files())
                scene, _ = prepare_scene(saved, torch.device("cpu"))
                self.assertEqual(scene["ex"].tolist(), [1])


class ArchivedViewsTest(unittest.TestCase):
    def test_vlabench_and_metaworld_use_the_original_pose_conversion(self):
        for benchmark, expected in (
            ("vlabench", [[0.5, -1.0], [1.0, 0.5]]),
            ("metaworld", [[0.6, -0.8], [0.8, 0.6]]),
        ):
            with self.subTest(benchmark=benchmark), TemporaryDirectory() as directory:
                episode = write_episode(Path(directory), benchmark, nested_texture=False)
                frame = episode.frame(0, ("top",))
                np.testing.assert_allclose(frame.poses[0, :2, :2], expected)
                self.assertEqual(frame.views[0].cull, 0.0)

    def test_guava_snapshot_preserves_the_camera_and_pose_matrices(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "saved"
            snapshot.mkdir()
            (snapshot / "export_provenance.json").write_text('{"scene": "scenes/test"}')
            (snapshot / "completed.json").write_text('{"camera": "frontview"}')
            poses = np.eye(4)[None]
            poses[0, 0, 3] = 0.123456789
            camera_matrix = np.eye(4)
            camera_matrix[1, 3] = 0.789123456
            intrinsics = (123.0, 124.0, 11.0, 10.0)
            np.savez(snapshot / "render_input.npz", poses=poses, Twc=camera_matrix, K=intrinsics,
                     H=20, W=22)
            episode = Snapshot(root, "saved")
            frame = episode.frame(0, ("frontview",))
            self.assertEqual(episode.geometry, snapshot / "scenes/test/pack.npz")
            self.assertEqual(episode.scene, snapshot / "scenes/test/texpack.npz")
            self.assertEqual(len(episode.input_files()), 5)
            np.testing.assert_array_equal(frame.poses, poses)
            view = frame.views[0]
            np.testing.assert_array_equal(view.world_from_camera, camera_matrix)
            self.assertEqual((view.intrinsics, view.height, view.width), (intrinsics, 20, 22))
            with self.assertRaises(ValueError):
                episode.frame(1, ("frontview",))

    def test_four_cameras_are_submitted_in_order_in_two_batches(self):
        names = ("right", "left", "forward", "franka/Franka_wrist_cam")
        views = tuple(CameraView(name, (1.0, 1.0, 0.0, 0.0), np.eye(4), 2, 2) for name in names)
        episode = Mock()
        episode.frame.return_value = Frame(1, np.eye(4)[None], views)
        renderer = Mock()
        renderer.prepare_views.side_effect = lambda frame: tuple(view.name for view in frame.views)
        renderer.render.side_effect = lambda batch: batch
        timing, images = draw(episode, renderer, 1, names)
        self.assertEqual(timing["step"], 1)
        self.assertEqual(images, names)
        self.assertEqual([call.args[0] for call in renderer.render.call_args_list],
                         [names[:3], names[3:]])
