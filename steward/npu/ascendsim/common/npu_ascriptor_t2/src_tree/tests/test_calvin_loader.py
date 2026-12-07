import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from proxy2real_render.cli import _camera_batches
from proxy2real_render.loaders.calvin import Episode
from proxy2real_render.loaders.calvin_materials import prepare_scene


class CalvinEpisodeTest(unittest.TestCase):
    def test_camera_sizes_saved_rotations_and_per_frame_lamp_color(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pairs, scenes = root / "pairs", root / "scenes"
            episode_id = "task_D_D/turn_on_led/ann"
            episode_path = pairs / episode_id
            episode_path.mkdir(parents=True)
            geometry = pairs / "geom/task_D_D/calvin_scene_D/pack_test.npz"
            geometry.parent.mkdir(parents=True)
            texture_pack = scenes / "calvin_scene_D/texpack.npz"
            texture_pack.parent.mkdir(parents=True)
            names = ["table", "led"]
            meta = dict(format="bench_pairs-v1", bench="calvin", suite="task_D_D", task="turn_on_led",
                        demo="ann", num_frames=2, entities=[{"name": name} for name in names],
                        pack=geometry.relative_to(pairs).as_posix(),
                        cams={"static": dict(H=200, W=200, near=.01, far=10),
                              "gripper": dict(H=84, W=84, near=.01, far=2)})
            meta["lights"] = [dict(ent=1, color_on=[0, 1, 0, 1], color_off=[1, 1, 1, 1])]
            (episode_path / "meta.json").write_text(json.dumps(meta))
            matrices = np.repeat(np.eye(4)[None], 2, axis=0)
            matrices[1, :3, 3] = [1, 2, 3]
            intrinsics = np.diag([10., 12., 1.])
            np.savez(episode_path / "cams.npz", **{
                f"{camera}/{field}": value for camera in meta["cams"]
                for field, value in (("K", intrinsics), ("Twc_cv", matrices))
            })
            poses = np.tile([0, 0, 0, 1, 0, 0, .5], (2, 2, 1))
            np.save(episode_path / "ent_pose.npy", poses)
            np.save(episode_path / "light_state.npy", [[0], [1]])
            np.savez(geometry, V=[[0, 0, 1], [1, 0, 1], [0, 1, 1]], F=[[0, 1, 2]] * 3,
                     vobj=[0, 0, 0], tri_obj=[0, 0, 1], ent_cls=[0, 0], ent_names=names, near=.01)
            np.savez(texture_pack, uv=np.zeros((3, 3, 2), dtype=np.float32), tri_tex=[0, -1, -1],
                     tri_rgba=[[.5, .25, .125, 1], [0, 0, 0, 1], [1, 1, 1, 1]],
                     ntex=1, tex0=np.full((3, 5, 3), 128, dtype=np.uint8))

            episode = Episode(pairs, scenes, episode_id)
            self.assertEqual(tuple(episode.cameras), ("static", "gripper"))
            frame = episode.frame(1, ("gripper", "static"))
            gripper, static = frame.views
            self.assertEqual((gripper.far, static.far), (2., 10.))
            self.assertEqual(gripper.cull, 1.)
            self.assertEqual(gripper.intrinsics, (10., 12., 0., 0.))
            np.testing.assert_array_equal(gripper.world_from_camera, matrices[1])
            np.testing.assert_array_equal(frame.poses[0, :2, :2], [[.5, -1], [1, .5]])
            np.testing.assert_array_equal(frame.entity_rgb, [[.5, .25, .125], [0, 1, 0]])
            np.testing.assert_array_equal(episode.frame(0, ("static",)).entity_rgb[1], [1, 1, 1])
            self.assertIn(episode_path / "light_state.npy", episode.input_files())

            static_views = tuple(replace(static, name=str(i)) for i in range(5))
            views = static_views[:4] + (gripper,) + static_views[4:]
            batches = tuple(_camera_batches(views))
            self.assertEqual(tuple(map(len, batches)), (3, 1, 1, 1))
            self.assertEqual(tuple(view.name for batch in batches for view in batch),
                             ("0", "1", "2", "3", "gripper", "4"))

            scene, near = prepare_scene(episode, "cpu")
            self.assertEqual(near, .01)
            self.assertEqual(scene["triangle_entities"].tolist(), [0, 0, 1])
            self.assertEqual(scene["tex_ids"].tolist(), [0, -1, -1])
            self.assertEqual(scene["lw"].tolist(), [[5, 2, 1]])
            self.assertEqual(scene["lh"].tolist(), [[3, 1, 1]])
            torch.testing.assert_close(scene["buf"][0], torch.full((3,), 128 / 255))
