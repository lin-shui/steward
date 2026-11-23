"""Locate parts from the robot's own RGB-D frames with the remote SAM 3.1 service.

This is the real perception path: the frame comes from the robot's camera, the mask comes from an
open-vocabulary segmentation model over the network, and the position comes from the masked depth,
back-projected through the camera's intrinsics and mounted in the world by its own pose. Nothing
here reads World State.

SAM's vocabulary does not know "toy airplane wing", so a caller passes the phrase that does find
the part on these renders (``"red object"`` for the wing, ``"yellow object"`` for the fuselage).
The reading carries the centroid's standard error plus a bias floor: a mask sees the top face of a
part, so the centroid sits high by roughly half the part's thickness.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from steward.ego.segmenter import Sam3Client
from steward.math3d import pose_compose
from steward.perception_services import load

WIDTH = 960
"""Width the frame is reduced to before it is sent; the mask is mapped back to the depth grid."""

BIAS_FLOOR_M = 0.015
"""How far a masked centroid can sit from a part's root: the mask shows its top face, not its base."""


@dataclass(frozen=True)
class SamSighting:
    """One part as SAM found it in the robot's frame: world position, extent and spread."""

    prompt: str
    world: dict
    extent: list[float]
    sigma_m: float
    pixels: int
    score: float
    camera: str

    def to_dict(self) -> dict:
        """JSON-safe form for a report or a transcript."""
        return {"prompt": self.prompt,
                "position": [round(float(value), 4) for value in self.world["p"]],
                "extent": [round(float(value), 4) for value in self.extent],
                "sigmaM": round(self.sigma_m, 4), "pixels": self.pixels,
                "score": round(self.score, 4), "camera": self.camera}


def sight(sim, robot: str, prompt: str, *, camera: str = 'head_camera', threshold: float = 0.3,
          width: int = WIDTH, largest: bool = False) -> SamSighting | None:
    """Segment ``prompt`` in one fresh frame of ``camera`` and return its world position.

    :param sim: a running WorldSim; its RGB-D frame is the only input.
    :param robot: robot entity id whose camera is read.
    :param prompt: open-vocabulary phrase for the part, for example ``"red object"``.
    :param camera: camera id to read.
    :param threshold: SAM's score threshold.
    :param width: width the frame is reduced to before it is sent.
    :param largest: take the largest mask instead of the most confident one, which separates a big
        part from the small ones sharing its material (a metal gear from steel screws).
    :returns: the sighting, or None when SAM finds nothing for that prompt.
    """
    frame = np.load(io.BytesIO(sim.rgbd(robot, camera)))
    rgb = frame['rgb']
    depth = frame['depth']
    fovy = float(frame['fovy'])
    height, full_width = depth.shape
    scale = width / float(full_width)
    small = Image.fromarray(rgb).resize((width, max(1, int(round(height * scale)))))
    buffer = io.BytesIO()
    small.save(buffer, format='PNG')
    results = Sam3Client(load()['sam3']).segment(buffer.getvalue(), [prompt], threshold)
    if not results:
        return None
    if largest:
        _, score, mask = max(results, key=lambda item: int(item[2].sum()))
    else:
        _, score, mask = max(results, key=lambda item: item[1])
    mask_full = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                           .resize((full_width, height), Image.NEAREST)) > 127
    rows, columns = np.nonzero(mask_full & (depth > 0))
    if len(rows) < 40:
        return None
    metres = depth[rows, columns].astype(float) / 1000.0
    focal = (height / 2.0) / math.tan(math.radians(fovy) / 2.0)
    points = np.stack([metres,
                       -(columns - (full_width - 1) / 2.0) / focal * metres,
                       -(rows - (height - 1) / 2.0) / focal * metres], axis=1)
    centre = np.median(points, axis=0)
    camera_pose, _ = sim.camera_pose(robot, camera)
    world = pose_compose(camera_pose, {'p': centre.tolist(), 'q': [1.0, 0.0, 0.0, 0.0]})
    spread = np.percentile(points, 90, axis=0) - np.percentile(points, 10, axis=0)
    error = float(np.linalg.norm(np.std(points, axis=0))) / math.sqrt(len(rows))
    return SamSighting(prompt=prompt, world=world, extent=spread.tolist(),
                       sigma_m=max(BIAS_FLOOR_M, error), pixels=int(len(rows)),
                       score=float(score), camera=camera)
