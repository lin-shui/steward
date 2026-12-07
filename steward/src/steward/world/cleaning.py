"""Track marks wiped by a physically held pad at the surface height."""

from __future__ import annotations

from math import dist
from typing import TYPE_CHECKING

from steward.math3d import pose_compose, pose_inverse, quat_rotate
from steward.scene.schema import pose

if TYPE_CHECKING:
    from steward.world.sim import WorldSim


class SurfaceCleaning:
    """Mark coverage belongs to the simulation episode and is visible in its render."""

    def __init__(self, sim: WorldSim, hidden_group: int):
        self.sim = sim
        self.hidden_group = hidden_group
        self._previous: dict[tuple[str, str], list[float]] = {}
        self._coverage: dict[tuple[str, int], float] = {}
        self.rebind()

    def rebind(self) -> None:
        """Resolve visual marks after compiling the model, retaining cleaned state in the scene."""
        self.surfaces = {}
        for entity in self.sim.template.entities:
            state = entity.state_vars.get("surfaceStains")
            if state is None:
                continue
            body = next(iter(self.sim.build.names[entity.id].bodies.values()))
            marks = state.value["marks"]
            first = len(entity.rigid.links[0].geometry["visual"]) - len(marks)
            geom_ids = [self.sim.model.geom(f"{body}::v{index}").id
                        for index, _ in enumerate(marks, first)]
            self.surfaces[entity.id] = (state.value, geom_ids)
            for mark, geom in zip(state.value["marks"], geom_ids, strict=True):
                if mark["clean"]:
                    self.sim.model.geom_group[geom] = self.hidden_group
        self._previous.clear()

    def clean(self, surface: str) -> bool:
        """Whether every mark on a dirty-authored surface has been removed in this episode."""
        return all(mark["clean"] for mark in self.surfaces[surface][0]["marks"])

    def step(self) -> None:
        """Accumulate lateral pad travel over each mark while the pad is held flat at the surface."""
        if not self.surfaces:
            return
        sim = self.sim
        current = {}
        for robot in sim.robots.values():
            for grip in robot.grippers.values():
                if grip.attached is None:
                    continue
                pad = sim.template.entity(grip.attached)
                if pad.category.value != "cloth":
                    continue
                pad_pose = sim._entity_pose(pad.id)
                width, depth, _ = pad.rigid.links[0].geometry["collision"][0]["size"]
                pad_inverse = pose_inverse(pad_pose)
                for surface, (state, geom_ids) in self.surfaces.items():
                    surface_pose = sim._entity_pose(surface)
                    local = pose_compose(pose_inverse(surface_pose), pad_pose)
                    height = state["heightM"]
                    flat = quat_rotate(local["q"], [0.0, 0.0, 1.0])[2] >= 0.96
                    if not flat or not -0.012 <= local["p"][2] - height <= 0.028:
                        continue
                    key = (pad.id, surface)
                    xy = current[key] = local["p"][:2]
                    previous = self._previous.get(key)
                    if previous is None:
                        continue
                    distance = dist(previous, xy)
                    for index, (mark, geom) in enumerate(zip(state["marks"], geom_ids, strict=True)):
                        if mark["clean"]:
                            continue
                        world_mark = pose_compose(surface_pose, pose([*mark["xy"], height]))
                        x, y, _ = pose_compose(pad_inverse, world_mark)["p"]
                        if abs(x) > width / 2 or abs(y) > depth / 2:
                            continue
                        coverage_key = (surface, index)
                        coverage = self._coverage.get(coverage_key, 0.0) + distance
                        self._coverage[coverage_key] = coverage
                        if coverage >= 0.035:
                            mark["clean"] = True
                            sim.model.geom_group[geom] = self.hidden_group
        self._previous = current
