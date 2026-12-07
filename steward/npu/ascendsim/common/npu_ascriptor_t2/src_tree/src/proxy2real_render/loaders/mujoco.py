"""Read geometry, poses and camera views from a MuJoCo bench_pairs-v1 episode."""

import json
from pathlib import Path

import numpy as np

from ..scene import CameraView, Frame, pose7_to_mat


LIBERO_FAMILY = ("libero", "libero_plus", "libero_pro")
ROBOCASA_FAMILY = ("robocasa", "robocasa_gr1")
BENCHMARKS = ("aloha_sim", *LIBERO_FAMILY, "metaworld", *ROBOCASA_FAMILY, "vlabench")


class Episode:
    def __init__(self, pairs_root: Path, scenes_root: Path, episode_id: str, *, benchmark: str):
        if benchmark not in BENCHMARKS:
            raise ValueError(f'Unsupported benchmark {benchmark!r}')
        self.benchmark = benchmark
        episode = Path(episode_id)
        if episode.is_absolute() or '..' in episode.parts or len(episode.parts) != 3:
            raise ValueError('Episode must have the form suite/task/episode_id')
        root = pairs_root / episode
        self.id = episode.as_posix()
        self.meta_path = root / 'meta.json'
        self.cameras_path = root / 'cams.npz'
        self.poses_path = root / 'ent_pose.npy'
        meta = json.loads(self.meta_path.read_text())
        if meta['format'] != 'bench_pairs-v1' or meta['bench'] != benchmark:
            raise ValueError(f'Expected {benchmark} bench_pairs-v1 metadata in {self.meta_path}')
        if tuple(episode.parts) != (meta['suite'], meta['task'], meta['demo']):
            raise ValueError(f'Episode ID disagrees with {self.meta_path}')
        self.geometry = pairs_root / meta['pack']
        pack_hash = meta['pack_info']['hash']
        if benchmark in ROBOCASA_FAMILY:
            self.scene = scenes_root / meta['suite'] / meta['task'] / f'scene_{pack_hash}.npz'
            self.texture_store = scenes_root / '_texstore'
        else:
            if benchmark in LIBERO_FAMILY:
                scenes_root = scenes_root / meta['suite'] / meta['task']
            self.scene = scenes_root / f'texpack_{pack_hash}.npz'
            self.texture_store = None
        self.height, self.width = int(meta['H']), int(meta['W'])
        self.poses = np.load(self.poses_path, mmap_mode='r')
        self.steps = int(meta['num_frames'])
        if self.poses.ndim != 3 or self.poses.shape[0] != self.steps or self.poses.shape[2] != 7:
            raise ValueError(f'Unexpected pose shape {self.poses.shape} in {self.poses_path}')
        self.cameras = {}
        with np.load(self.cameras_path) as camera_data:
            for name in meta['cams']:
                intrinsics = camera_data[f'{name}/K']
                transforms = camera_data[f'{name}/Twc_cv']
                if intrinsics.shape != (3, 3) or transforms.shape != (self.steps, 4, 4):
                    raise ValueError(f'Unexpected camera array shapes for {name}')
                k = tuple(float(intrinsics[i, j]) for i, j in ((0, 0), (1, 1), (0, 2), (1, 2)))
                self.cameras[name] = (k, transforms)

    def frame(self, step: int, cameras: tuple[str, ...]) -> Frame:
        if not 0 <= step < self.steps:
            raise ValueError(f'Frame {step} is outside the saved range 0–{self.steps - 1}')
        cull = 1.0 if self.benchmark in LIBERO_FAMILY else 0.0
        views = []
        for name in cameras:
            k, transforms = self.cameras[name]
            views.append(CameraView(name, k, transforms[step], self.height, self.width, cull=cull))
        # ALOHA and VLABench replay the saved quaternion components directly.
        poses = pose7_to_mat(self.poses[step], normalize=self.benchmark not in ('aloha_sim', 'vlabench'))
        return Frame(step, poses, tuple(views))

    def input_files(self) -> tuple[Path, ...]:
        files = self.meta_path, self.cameras_path, self.poses_path, self.geometry, self.scene
        if self.texture_store is None:
            return files
        with np.load(self.scene) as scene:
            texture_ids = sorted(set(scene['tex_sha'].tolist()))
        return (*files, *(self.texture_store / f'{texture}.npy' for texture in texture_ids))
