"""Build the CALVIN texture mip atlas and upload static scene data."""

import numpy as np
import torch

from .mujoco_materials import _tensor, _texture_atlas, prepare_geometry


def prepare_scene(episode, device):
    with np.load(episode.geometry) as pack, np.load(episode.scene) as scene:
        geometry, near = prepare_geometry(pack, episode, device, "ent_cls")
        faces = len(geometry["Fg"])
        uv, slots = scene["uv"], scene["tri_tex"]
        texture_count = int(scene["ntex"])
        if (uv.shape != (faces, 3, 2) or not np.isfinite(uv).all() or slots.shape != (faces,)
                or slots.dtype.kind not in "iu" or texture_count < 0
                or np.any((slots < -1) | (slots >= texture_count))):
            raise ValueError(f"Invalid CALVIN triangle textures in {episode.scene}")
        images = []
        for i in range(texture_count):
            image = scene[f"tex{i}"]
            if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
                raise ValueError(f"Invalid CALVIN texture tex{i} in {episode.scene}")
            images.append(_tensor(image, torch.float32, device).div_(255.0))
        triangle_entities = _tensor(pack["tri_obj"], torch.int32, device)

    atlas = _texture_atlas(images, [], device, max_levels=12)
    return dict(
        **geometry, **atlas,
        ex=torch.zeros(faces, dtype=torch.int8, device=device),
        triangle_entities=triangle_entities,
        uv=_tensor(uv.reshape(faces, 6), torch.float32, device),
        tex_ids=_tensor(slots, torch.int32, device),
    ), near
