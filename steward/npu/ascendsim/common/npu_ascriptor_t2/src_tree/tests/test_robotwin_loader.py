import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from proxy2real_render.loaders.robotwin import CAMERAS, Episode
from proxy2real_render.loaders.robotwin_materials import prepare_scene


class RoboTwinEpisodeTest(unittest.TestCase):
    def test_saved_mip_atlas_and_camera_specific_raster_rules(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            episode_id = "lift_pot/lift_pot_expert_0"
            scene = root / episode_id
            scene.mkdir(parents=True)
            camera_pose = np.eye(4)
            camera_pose[:3, 3] = [1, 2, 3]
            basis = np.diag([1., -1., -1., 1.])
            calibration = dict(height=6, width=8, K=[[20, 0, 4], [0, 21, 3], [0, 0, 1]])
            meta = dict(format="rt_pairs-v1", task="lift_pot", entities=[{"name": "pot"}], num_frames=1,
                        cams={name: calibration for name in CAMERAS},
                        frames=[{"cams": {name: {"cam2world_gl": camera_pose.tolist()} for name in CAMERAS}}])
            texture = dict(uv=np.zeros((2, 3, 2)), base=np.ones((2, 3)), tid=[0, -1], dens=[12., 0.],
                           buf=np.full((5, 3), .25, dtype=np.float32), lw=[[2, 1]], lh=[[2, 1]],
                           loff=[[0, 4]], nlev=[2])
            arrays = dict(Mall=np.eye(4).reshape(1, 1, 4, 4), cv=basis, V=[[0, 0, 1], [1, 0, 1], [0, 1, 1]],
                          F=[[0, 1, 2], [0, 2, 1]], vobj=[0, 0, 0], head_cull_t=[0, 1])
            fields = {key: {"array": key} for key in arrays}
            fields.update(n=1, meta=meta, near=.1, wrist_cull=1.0,
                          tex={key: {"array": key} for key in texture})
            (scene / "robotwin_sample_manifest.json").write_text(json.dumps(
                dict(benchmark="robotwin2", trajectory="lift_pot_expert_0", fields=fields)
            ))
            np.savez(scene / "robotwin_scene_arrays.npz", **arrays, **texture)

            episode = Episode(root, episode_id)
            self.assertEqual(tuple(episode.cameras), CAMERAS)
            self.assertEqual((episode.height, episode.width), (3, 4))
            wrist, head = episode.frame(0, ("rwrist", "head")).views
            self.assertEqual((head.height, head.width), (6, 8))
            self.assertEqual(wrist.intrinsics, (20, 21, 4, 3))
            self.assertEqual((wrist.near, head.near), (.01, .1))
            self.assertEqual((wrist.cull_exempt, head.cull_exempt), (False, True))
            np.testing.assert_array_equal(wrist.world_from_camera, camera_pose @ basis)
            self.assertEqual(Episode(scene, episode_id).input_files(), episode.input_files())

            assets, near = prepare_scene(episode, torch.device("cpu"))
            self.assertEqual(near, .1)
            self.assertEqual(assets["ex"].tolist(), [1, 0])
            self.assertEqual(assets["tex_ids"].tolist(), [0, -1])
            self.assertEqual(assets["loff"].tolist(), [[0, 4]])
            torch.testing.assert_close(assets["buf"], torch.full((5, 3), .25))
