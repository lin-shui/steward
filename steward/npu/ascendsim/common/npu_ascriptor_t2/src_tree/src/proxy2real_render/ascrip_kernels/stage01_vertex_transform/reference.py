"""Transform body vertices to camera coordinates."""

import torch


def transform_vertices(vertices, vertex_entity, poses, world_from_camera):
    """Body-frame vertices -> world -> CV camera frame."""
    pose = poses[vertex_entity]
    world = torch.einsum("nij,nj->ni", pose[:, :3, :3], vertices) + pose[:, :3, 3]
    return (world - world_from_camera[:3, 3]) @ world_from_camera[:3, :3]
