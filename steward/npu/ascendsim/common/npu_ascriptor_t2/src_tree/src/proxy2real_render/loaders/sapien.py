"""Read saved SAPIEN trajectories and their matching material exports."""

import json
from pathlib import Path

import numpy as np

from ..ascrip_kernels.layout import SAPIEN2, SAPIEN3
from ..scene import CameraView, Frame, pose7_to_mat


SAPIEN2_BENCHMARKS = ("maniskill2", "simplerenv")
BENCHMARKS = (*SAPIEN2_BENCHMARKS, "maniskill3")
CAMERA_GL_TO_CV = np.array([1.0, -1.0, -1.0, 1.0])


class Episode:
    def __init__(self, pairs_root: Path, scenes_root: Path, episode_id: str, *,
                 benchmark: str, texture_map: Path | None = None):
        if benchmark not in BENCHMARKS:
            raise ValueError(f"Unsupported SAPIEN benchmark {benchmark!r}")
        episode = Path(episode_id)
        depth = 3 if benchmark == "simplerenv" else 2
        if episode.is_absolute() or ".." in episode.parts or len(episode.parts) != depth:
            form = "suite/task/episode_id" if depth == 3 else "task/episode_id"
            raise ValueError(f"Episode must have the form {form} for {benchmark}")
        self.id = episode.as_posix()
        self.benchmark = benchmark
        self.sapien_version = SAPIEN2 if benchmark in SAPIEN2_BENCHMARKS else SAPIEN3
        self.render_mode = f"SAPIEN{self.sapien_version}_TEXCLAY"
        root = pairs_root / episode
        self.meta_path = root / "meta.json"
        self.poses_path = root / "ent_pose.npy"
        self.geometry = root / "pack.npz"
        meta = json.loads(self.meta_path.read_text())
        if (meta["format"] != f"bench_pairs-{benchmark}-1"
                or (meta["task"], meta["name"]) != episode.parts[-2:]):
            raise ValueError(f"Episode ID or format disagrees with {self.meta_path}")

        self.entities = [(entity["name"], entity["tris"]) for entity in meta["entities"]]
        self.steps = int(meta["num_frames"])
        self.poses = np.load(self.poses_path, mmap_mode="r")
        if self.poses.shape != (self.steps, len(self.entities), 7):
            raise ValueError(f"Unexpected pose shape {self.poses.shape} in {self.poses_path}")

        camera = meta["cam"]
        self.height, self.width = int(camera["height"]), int(camera["width"])
        transforms = np.asarray([frame["cam2world_gl"] for frame in meta["frames"]], dtype=np.float64)
        intrinsics = np.asarray([frame["K"] for frame in meta["frames"]], dtype=np.float64)
        if (transforms.shape != (self.steps, 4, 4) or intrinsics.shape != (self.steps, 3, 3)
                or not np.isfinite(transforms).all() or not np.isfinite(intrinsics).all()
                or (intrinsics[:, [0, 1], [0, 1]] <= 0).any()):
            raise ValueError(f"Unexpected camera arrays in {self.meta_path}")
        self.cameras = {camera["name"]: (intrinsics, transforms * CAMERA_GL_TO_CV)}

        self.texture_map = texture_map
        self.triangle_materials = None
        self.material_textures = ()
        if self.sapien_version == SAPIEN3:
            self.scene = scenes_root / meta["task"] / "template.npz"
            self.material_path = self.scene.with_suffix(".json")
            self.materials = json.loads(self.material_path.read_text())
            template_entities = [(entity["name"], entity["tris"]) for entity in self.materials["entities"]]
            if self.materials["task"] != meta["task"] or template_entities != self.entities:
                raise ValueError(f"Template triangles disagree with {self.meta_path}")
        else:
            scene_root = scenes_root / episode
            self.scene = scene_root / "texpack.npz"
            self.material_path = self._first_existing(
                scene_root, "materials_resolved2.json", "materials_resolved.json", "materials.json",
            )
            self.triangle_materials = self._first_existing(
                scene_root, "tri_mat_resolved2.npy", "tri_mat_resolved.npy",
            )
            if self.material_path is None:
                raise ValueError(f"No materials JSON in {scene_root}")
            self.materials = json.loads(self.material_path.read_text())
            if self.materials["entities"] != [entity["name"] for entity in meta["entities"]]:
                raise ValueError(f"Material entities disagree with {self.meta_path}")
            relocations = json.loads(texture_map.read_text())["assets"] if texture_map is not None else {}
            self.material_textures = tuple(
                tuple(self._texture_file(material.get(slot), scene_root, relocations)
                      for slot in ("diffuse", "emis_tex"))
                for material in self.materials["materials"]
            )

    @staticmethod
    def _first_existing(root, *names):
        return next((root / name for name in names if (root / name).is_file()), None)

    def _texture_file(self, texture, root, relocations):
        if texture is None:
            return None
        filename = texture["file"]
        if not filename:
            raise ValueError(f"Missing texture filename in {self.material_path}")
        if filename in relocations:
            path = self.texture_map.parent / relocations[filename]
        else:
            path = root / filename
        if not path.is_file():
            raise ValueError(f"Missing texture {path} for {self.id}")
        return path.resolve()

    def frame(self, step: int, cameras: tuple[str, ...]) -> Frame:
        if not 0 <= step < self.steps:
            raise ValueError(f"Frame {step} is outside the saved range 0–{self.steps - 1}")
        views = []
        for name in cameras:
            intrinsics, transforms = self.cameras[name]
            k = intrinsics[step]
            view = CameraView(name, (k[0, 0], k[1, 1], k[0, 2], k[1, 2]),
                              transforms[step], self.height, self.width, cull=1.0)
            views.append(view)
        return Frame(step, pose7_to_mat(self.poses[step], normalize=False), tuple(views))

    def input_files(self) -> tuple[Path, ...]:
        files = [self.meta_path, self.poses_path, self.geometry, self.scene, self.material_path]
        files.extend(path for path in (self.triangle_materials, self.texture_map) if path is not None)
        files.extend(path for pair in self.material_textures for path in pair if path is not None)
        return tuple(dict.fromkeys(files))
