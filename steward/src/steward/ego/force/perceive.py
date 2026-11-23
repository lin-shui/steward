"""Locate parts from what the robot's cameras report, with the uncertainty of that reading.

The arm's assembly script reads World State directly, which is ground truth no robot has. This
module is the perception channel instead: it takes the Phase 0 detections (category, box and size
in a camera frame, already noisy), projects them into the world through that camera's mount pose,
and reports the pose with the position spread the perception model assigns to that reading.

Nothing here touches World State: a caller that uses :func:`locate` sees only what a camera saw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from steward.math3d import matrix_from_quat, pose_compose


@dataclass(frozen=True)
class Sighting:
    """One part as a camera reported it: world pose, size, spread and the camera that saw it."""

    category: str
    world: dict
    size: list[float]
    sigma_m: float
    camera: str
    confidence: float
    holes: list[dict]

    def to_dict(self) -> dict:
        """JSON-safe form for a report or a transcript."""
        return {"category": self.category,
                "position": [round(float(value), 4) for value in self.world["p"]],
                "size": [round(float(value), 4) for value in self.size],
                "sigmaM": round(self.sigma_m, 4), "camera": self.camera,
                "confidence": self.confidence, "holes": self.holes}


ENTRY_PROBE_M = 0.0025
"""How far a hole's entry stands out of its marker, the same convention the fastener inventory uses."""


def holes_world(sighting: Sighting, *, depth: float | None = None) -> list[dict]:
    """Screw holes of a sighted part in world coordinates: id, entry point and axis.

    The detector reports each hole in the part's own frame; rotating it by the sighted pose is how
    a robot turns "I saw the part here" into "its holes are there".
    """
    rotation = matrix_from_quat(sighting.world["q"])
    origin = np.asarray(sighting.world["p"], float)
    out = []
    for hole in sighting.holes:
        local = np.asarray(hole["p"], float)
        normal = np.asarray(hole.get("n") or [0.0, 0.0, 1.0], float)
        entry = origin + rotation @ (local + normal * ENTRY_PROBE_M)
        out.append({"id": str(hole["id"]), "entry": entry.tolist(),
                    "axis": (rotation @ normal).tolist(), "depth": depth})
    return out


def locate(sim, robot: str, category: str, *, colour: str | None = None,
           camera: str | None = None) -> Sighting | None:
    """The most confident sighting of ``category`` in the robot's current camera frame.

    :param sim: a running WorldSim.
    :param robot: robot entity id whose cameras are read.
    :param category: category label to match (the detector may misname; pass its usual label).
    :param colour: optional colour filter, as the detector reports it.
    :param camera: optional camera id to restrict the reading to.
    :returns: the sighting, or None when no camera reports that category now.
    """
    frame = sim.sensors(robot)
    best: Sighting | None = None
    for detection in frame.get("detections", []):
        if detection["category"] != category:
            continue
        if colour is not None and detection.get("color") != colour:
            continue
        if camera is not None and detection.get("camera") != camera:
            continue
        camera_pose, _ = sim.camera_pose(robot, detection["camera"])
        world = pose_compose(camera_pose, detection["pose"])
        sigma = (sim.perception.pos_sigma_base
                 + sim.perception.pos_sigma_per_m * float(detection.get("range", 0.0)))
        sighting = Sighting(category=category, world=world,
                            size=[float(value) for value in detection.get("size", [])],
                            sigma_m=float(sigma), camera=detection["camera"],
                            confidence=float(detection.get("confidence", 0.0)),
                            holes=list(detection.get("screwHoles", [])))
        if best is None or sighting.confidence > best.confidence:
            best = sighting
    return best
