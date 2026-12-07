"""Read offline CALVIN trajectories, camera calibration and entity colors."""

import json
from pathlib import Path

import numpy as np

from ..scene import CameraView, Frame, pose7_to_mat


BENCHMARK = "calvin"


class Episode:
    benchmark = BENCHMARK
    render_mode = "CALVIN_TEXCLAY"

    def __init__(self, pairs_root: Path, scenes_root: Path, episode_id: str):
        episode = Path(episode_id)
        if episode.is_absolute() or ".." in episode.parts or len(episode.parts) != 3:
            raise ValueError("CALVIN episode must have the form suite/task/episode_id")
        self.id = episode.as_posix()
        root = pairs_root / episode
        self.meta_path = root / "meta.json"
        self.cameras_path = root / "cams.npz"
        self.poses_path = root / "ent_pose.npy"
        meta = json.loads(self.meta_path.read_text())
        if ((meta["format"], meta["bench"]) != ("bench_pairs-v1", self.benchmark)
                or episode.parts != (meta["suite"], meta["task"], meta["demo"])):
            raise ValueError(f"Episode ID or format disagrees with {self.meta_path}")

        pack = Path(meta["pack"])
        if pack.is_absolute() or ".." in pack.parts or len(pack.parts) < 2:
            raise ValueError(f"Invalid CALVIN geometry path in {self.meta_path}")
        self.geometry = pairs_root / pack
        self.scene = scenes_root / pack.parent.name / "texpack.npz"
        entities = [entry["name"] for entry in meta["entities"]]
        self.steps = int(meta["num_frames"])
        self.poses = np.load(self.poses_path, mmap_mode="r")
        if self.steps <= 0 or self.poses.shape != (self.steps, len(entities), 7):
            raise ValueError(f"Unexpected pose shape {self.poses.shape} in {self.poses_path}")

        self.cameras = {}
        with np.load(self.cameras_path) as data:
            for name, camera in meta["cams"].items():
                intrinsics = data[f"{name}/K"]
                transforms = data[f"{name}/Twc_cv"]
                height, width = int(camera["H"]), int(camera["W"])
                near, far = float(camera["near"]), float(camera["far"])
                if (intrinsics.shape != (3, 3) or transforms.shape != (self.steps, 4, 4)
                        or not np.isfinite(intrinsics).all() or not np.isfinite(transforms).all()
                        or (intrinsics[[0, 1], [0, 1]] <= 0).any()
                        or min(height, width) <= 0 or not 0 < near < far < np.inf):
                    raise ValueError(f"Invalid CALVIN calibration for {name} in {self.cameras_path}")
                k = tuple(float(intrinsics[i, j]) for i, j in ((0, 0), (1, 1), (0, 2), (1, 2)))
                self.cameras[name] = (k, transforms, height, width, near, far)

        lights = meta.get("lights", [])
        self.light_path = root / "light_state.npy" if any(light["ent"] >= 0 for light in lights) else None
        self.entity_rgb = self._entity_palette(entities, lights)

    def _entity_palette(self, entities, lights):
        with np.load(self.geometry) as geometry, np.load(self.scene) as materials:
            triangle_entities = geometry["tri_obj"]
            rgba = materials["tri_rgba"]
            if (geometry["ent_names"].tolist() != entities
                    or triangle_entities.shape != (len(geometry["F"]),)
                    or triangle_entities.dtype.kind not in "iu"
                    or np.any((triangle_entities < 0) | (triangle_entities >= len(entities)))
                    or rgba.shape != (len(triangle_entities), 4) or not np.isfinite(rgba).all()):
                raise ValueError(f"CALVIN material and geometry entity tables disagree in {self.scene}")
        base = np.ones((len(entities), 3), dtype=np.float32)
        owners, first = np.unique(triangle_entities, return_index=True)
        base[owners] = rgba[first, :3]
        colors = np.broadcast_to(base, (self.steps, *base.shape))
        if self.light_path is not None:
            states = np.load(self.light_path)
            if states.shape != (self.steps, len(lights)) or not np.isin(states, (0, 1)).all():
                raise ValueError(f"Invalid light states in {self.light_path}")
            colors = colors.copy()
            for i, light in enumerate(lights):
                entity = int(light["ent"])
                if entity < 0:
                    continue
                on = np.asarray(light["color_on"][:3], dtype=np.float32)
                off = np.asarray(light["color_off"][:3], dtype=np.float32)
                if (entity >= len(entities) or on.shape != (3,) or off.shape != (3,)
                        or not np.isfinite(on).all() or not np.isfinite(off).all()):
                    raise ValueError(f"Invalid light material in {self.meta_path}")
                colors[:, entity] = np.where(states[:, i, None], on, off)
        return colors

    def frame(self, step: int, cameras: tuple[str, ...]) -> Frame:
        if not 0 <= step < self.steps:
            raise ValueError(f"Frame {step} is outside the saved range 0–{self.steps - 1}")
        views = []
        for name in cameras:
            k, transforms, height, width, near, far = self.cameras[name]
            views.append(CameraView(name, k, transforms[step], height, width, cull=1.0, near=near, far=far))
        poses = pose7_to_mat(self.poses[step], normalize=False)
        return Frame(step, poses, tuple(views), entity_rgb=self.entity_rgb[step])

    def input_files(self) -> tuple[Path, ...]:
        paths = self.meta_path, self.cameras_path, self.poses_path, self.geometry, self.scene
        return paths if self.light_path is None else (*paths, self.light_path)
