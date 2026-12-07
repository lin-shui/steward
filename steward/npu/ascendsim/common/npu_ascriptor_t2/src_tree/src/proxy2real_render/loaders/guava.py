"""Read a frozen Guava camera observation and its exported scene."""

import json
from pathlib import Path

import numpy as np

from ..scene import CameraView, Frame


class Snapshot:
    benchmark = "guava"
    texture_store = None
    steps = 1

    def __init__(self, pairs_root: Path, episode_id: str):
        episode = Path(episode_id)
        if episode.is_absolute() or not episode.parts or ".." in episode.parts:
            raise ValueError("Guava episode must be a snapshot directory relative to --pairs-root")
        root = pairs_root / episode
        self.id = episode.as_posix()
        self.provenance_path = root / "export_provenance.json"
        self.completed_path = root / "completed.json"
        self.frame_path = root / "render_input.npz"
        scene = Path(json.loads(self.provenance_path.read_text())["scene"])
        if scene.is_absolute() or not scene.parts or ".." in scene.parts:
            raise ValueError(f"Invalid scene directory in {self.provenance_path}")
        self.geometry = root / scene / "pack.npz"
        self.scene = root / scene / "texpack.npz"
        camera = json.loads(self.completed_path.read_text())["camera"]
        with np.load(self.frame_path) as data:
            poses, transform, intrinsics = data["poses"], data["Twc"], data["K"]
            self.height, self.width = int(data["H"]), int(data["W"])
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(f"Expected entity pose matrices in {self.frame_path}")
        if transform.shape != (4, 4) or intrinsics.shape != (4,):
            raise ValueError(f"Unexpected camera arrays in {self.frame_path}")
        self.poses = poses[None]
        self.cameras = {
            camera: CameraView(camera, tuple(map(float, intrinsics)), transform, self.height, self.width)
        }

    def frame(self, step: int, cameras: tuple[str, ...]) -> Frame:
        if step != 0:
            raise ValueError("A Guava snapshot contains frame 0")
        return Frame(step, self.poses[0], tuple(self.cameras[camera] for camera in cameras))

    def input_files(self) -> tuple[Path, ...]:
        return self.provenance_path, self.completed_path, self.frame_path, self.geometry, self.scene
