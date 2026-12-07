"""Load the offline RoboTwin 2.0 RTfast scene archive."""

import json
import math
from pathlib import Path

import numpy as np

from ..scene import CameraView, Frame


BENCHMARK = "robotwin"
CAMERAS = ("head", "lwrist", "rwrist")
SUPERSAMPLE = 2


class Episode:
    benchmark = BENCHMARK
    render_mode = "ROBOTWIN_RTFAST"

    def __init__(self, pairs_root: Path, episode_id: str):
        episode = Path(episode_id)
        if episode.is_absolute() or ".." in episode.parts or len(episode.parts) != 2:
            raise ValueError("RoboTwin episode must have the form task/episode_id")
        self.id = episode.as_posix()
        root = pairs_root / episode
        if not root.is_dir():
            root = pairs_root
        self.meta_path = root / "robotwin_sample_manifest.json"
        self.scene = root / "robotwin_scene_arrays.npz"
        manifest = json.loads(self.meta_path.read_text())
        self.fields = manifest["fields"]
        meta = self.fields["meta"]
        if (manifest["benchmark"], meta["format"], meta["task"], manifest["trajectory"]) != (
            "robotwin2", "rt_pairs-v1", *episode.parts,
        ):
            raise ValueError(f"Episode ID or format disagrees with {self.meta_path}")
        self.steps = int(self.fields["n"])
        if self.steps <= 0 or self.steps != meta["num_frames"] or self.steps != len(meta["frames"]):
            raise ValueError(f"Unexpected frame count in {self.meta_path}")

        with np.load(self.scene) as data:
            self.poses = self.array(data, "Mall")
            camera_basis = self.array(data, "cv")
        if (self.poses.shape != (self.steps, len(meta["entities"]), 4, 4)
                or camera_basis.shape != (4, 4) or not np.isfinite(self.poses).all()
                or not np.isfinite(camera_basis).all()):
            raise ValueError(f"Invalid saved pose matrices in {self.scene}")
        self.near = float(self.fields["near"])
        self.wrist_cull = float(self.fields["wrist_cull"])
        if not (math.isfinite(self.near) and self.near > 0 and math.isfinite(self.wrist_cull)):
            raise ValueError(f"Invalid raster parameters in {self.meta_path}")

        self.raster_height, self.raster_width = (int(meta["cams"]["head"][key]) for key in ("height", "width"))
        if any(size <= 0 or size % SUPERSAMPLE for size in (self.raster_height, self.raster_width)):
            raise ValueError("RTfast expects even camera dimensions for 2×2 averaging")
        self.height = self.raster_height // SUPERSAMPLE
        self.width = self.raster_width // SUPERSAMPLE
        self.cameras = {}
        for name in CAMERAS:
            camera = meta["cams"][name]
            intrinsics = np.asarray(camera["K"], dtype=np.float64)
            transforms = np.asarray([frame["cams"][name]["cam2world_gl"] for frame in meta["frames"]],
                                    dtype=np.float64)
            if ((camera["height"], camera["width"]) != (self.raster_height, self.raster_width)
                    or intrinsics.shape != (3, 3) or transforms.shape != (self.steps, 4, 4)
                    or not np.isfinite(intrinsics).all() or not np.isfinite(transforms).all()
                    or (intrinsics[[0, 1], [0, 1]] <= 0).any()):
                raise ValueError(f"Invalid calibration for {name} in {self.meta_path}")
            fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
            self.cameras[name] = ((fx, fy, cx, cy), transforms @ camera_basis)

    def array(self, data, name, *, texture=False):
        fields = self.fields["tex"] if texture else self.fields
        return data[fields[name]["array"]]

    def frame(self, step: int, cameras: tuple[str, ...]) -> Frame:
        if not 0 <= step < self.steps:
            raise ValueError(f"Frame {step} is outside the saved range 0–{self.steps - 1}")
        views = []
        for name in cameras:
            intrinsics, transforms = self.cameras[name]
            head = name == "head"
            views.append(CameraView(
                name, intrinsics, transforms[step], self.raster_height, self.raster_width,
                cull=1.0 if head else self.wrist_cull, near=self.near if head else 0.01, cull_exempt=head,
            ))
        return Frame(step, self.poses[step], tuple(views))

    def input_files(self) -> tuple[Path, Path]:
        return self.meta_path, self.scene
