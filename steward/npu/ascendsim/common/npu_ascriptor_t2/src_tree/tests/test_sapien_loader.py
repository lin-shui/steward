import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from proxy2real_render.loaders.sapien import Episode
from proxy2real_render.loaders.sapien_materials import prepare_scene


def write_episode(root, benchmark):
    episode_id = "suite/task/episode" if benchmark == "simplerenv" else "task/episode"
    pairs = root / "pairs" / episode_id
    pairs.mkdir(parents=True)
    entities = [{"name": "ground", "tris": 1}]
    transform = np.eye(4)
    transform[:3, 3] = [1, 2, 3]
    frames = []
    for fx in (21, 24):
        frames.append({"cam2world_gl": transform.tolist(), "K": [[fx, 0, 2], [0, 20, 3], [0, 0, 1]]})
    meta = dict(format=f"bench_pairs-{benchmark}-1", name="episode", task="task", entities=entities,
                num_frames=2, cam=dict(name="camera", height=6, width=4), frames=frames)
    (pairs / "meta.json").write_text(json.dumps(meta))
    np.save(pairs / "ent_pose.npy", [[[0, 0, 0, 1, 0, 0, 0]], [[0, 0, 0, 1, 0, 0, 0.5]]])
    np.savez(pairs / "pack.npz", V=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], F=[[0, 1, 2]],
             vobj=[0, 0, 0], obj_inst=[0], near=0.02)
    return episode_id, entities


class SapienEpisodeTest(unittest.TestCase):
    def test_sapien2_uses_resolved_materials_and_raw_camera_conventions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            name, _ = write_episode(root, "simplerenv")
            scene = root / "scenes" / name
            scene.mkdir(parents=True)
            texture = np.full((2, 2, 3), 128, dtype=np.uint8)
            Image.fromarray(texture).save(root / "texture.png")
            mapping = root / "texture_map.json"
            mapping.write_text(json.dumps({"assets": {"/source/texture.png": "texture.png"}}))
            material = dict(diffuse={"file": "/source/texture.png"}, base_color=[1, 0, 0, 1],
                            emission=[0.125, 0.25, 0.5, 1])
            (scene / "materials.json").write_text("{}")
            (scene / "materials_resolved2.json").write_text(json.dumps({
                "entities": ["ground"], "materials": [material],
            }))
            np.savez(scene / "texpack.npz", uv=[[0, 0], [1, 0], [0, 1]], tri_mat=[-1])
            np.save(scene / "tri_mat_resolved2.npy", [0])

            episode = Episode(root / "pairs", root / "scenes", name, benchmark="simplerenv", texture_map=mapping)
            frame = episode.frame(1, ("camera",))
            self.assertEqual(frame.views[0].intrinsics, (24, 20, 2, 3))
            self.assertEqual(frame.views[0].cull, 1.0)
            np.testing.assert_array_equal(frame.views[0].world_from_camera[:3, 3], [1, 2, 3])
            np.testing.assert_array_equal(frame.views[0].world_from_camera.diagonal(), [1, -1, -1, 1])
            np.testing.assert_array_equal(frame.poses[0, :2, :2], [[0.5, -1], [1, 0.5]])
            self.assertIn(root / "texture.png", episode.input_files())
            self.assertNotIn(scene / "materials.json", episode.input_files())
            geometry, near = prepare_scene(episode, torch.device("cpu"))
            self.assertEqual(near, 0.02)
            self.assertEqual(geometry["tex_ids"].tolist(), [[0, -1]])
            self.assertEqual(geometry["nlev"].tolist(), [2])
            self.assertAlmostEqual(float(geometry["buf"][0, 0]), 0.2158605, places=6)
            self.assertEqual(geometry["attributes"][0, 3:6].tolist(), [0.125, 0.25, 0.5])
            self.assertEqual(float(geometry["attributes"][0, 12]), 1.0)

    def test_sapien3_loads_the_task_template_and_checks_triangle_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            name, entities = write_episode(root, "maniskill3")
            scene = root / "scenes" / "task"
            scene.mkdir(parents=True)
            materials = dict(task="task", entities=entities, textures=[{"srgb": False}, {"srgb": False}])
            path = scene / "template.json"
            path.write_text(json.dumps(materials))
            np.savez(scene / "template.npz", base=[[1, 0, 0, 1]], uv=[[[0, 0], [1, 0], [0, 1]]], tb=[1],
                     tex_1=np.full((3, 5, 3), 204, dtype=np.uint8))

            episode = Episode(root / "pairs", root / "scenes", name, benchmark="maniskill3")
            geometry, _ = prepare_scene(episode, torch.device("cpu"))
            self.assertEqual(geometry["tex_ids"].tolist(), [[0, -1]])
            self.assertEqual(geometry["nlev"].tolist(), [1])
            self.assertAlmostEqual(float(geometry["buf"][0, 0]), 0.8, places=6)
            self.assertEqual(len(episode.input_files()), 5)

            materials["entities"][0]["tris"] = 2
            path.write_text(json.dumps(materials))
            with self.assertRaisesRegex(ValueError, "Template triangles disagree"):
                Episode(root / "pairs", root / "scenes", name, benchmark="maniskill3")
