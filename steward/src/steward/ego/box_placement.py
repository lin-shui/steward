"""Plan placements into a box or onto its rim with the planar gripper."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from steward.ego.esim import PredictionError
from steward.ego.planner import entity_box

if TYPE_CHECKING:
    from steward.ego.esim import Esim
    from steward.scene.schema import Entity, SceneState


def predict(planner: Esim, scene: SceneState, params: dict, held: Entity, box: Entity) -> dict:
    """Check clearance from the rim and contents before issuing an ordinary place receipt."""
    if box.existence < planner.config.min_target_existence:
        raise PredictionError(f"observe {box.id} again before placing into it")
    if params.get("flip") or params.get("roll") is not None or params.get("alignTo"):
        raise PredictionError("box placement requires a level held object and no mating part")
    covering = [obj for obj in planner._covering(scene, box) if obj != held.id]
    if covering:
        raise PredictionError(f"remove the cover {', '.join(covering)} from {box.id} before placing")
    bounds, bottom, rim = entity_box(box)
    load, low, high = entity_box(held)
    thickness = high - low
    hold_height = thickness / 2 + planner._hold_dz(scene, held)
    cover = held.category.value == "lid"
    offset = params.get("offset", [0.0, 0.0])
    yaw = float(params.get("yaw", bounds.yaw if cover else load.yaw))
    if cover:
        dims = planner._turned_half(load, yaw, bounds.yaw)
        if math.hypot(*offset) > 0.02 or any(h < b for h, b in zip(dims, (bounds.hx, bounds.hy), strict=True)):
            raise PredictionError("centre the lid with both edges spanning the box")
        spot, issues = planner._choose_spot(scene, box, bounds, held, load, offset, yaw,
                                             clearance=0.0, edge_keep=0.0)
        limit = rim + hold_height + 0.008
        approach_lift = None
    else:
        inner = replace(bounds, hx=bounds.hx - 0.012, hy=bounds.hy - 0.012)
        spot, issues = planner._choose_spot(scene, box, inner, held, load, offset, yaw)
        if issues:
            raise PredictionError(f"requested box position is occupied: {issues[0]}")
        limit = bottom + hold_height + 0.040
        approach_lift = max(limit, rim + hold_height + planner.config.rim_clearance)

    current_yaw = planner._arm_joints(scene).get("wrist_yaw", 0.0)
    aim_yaw = cover or params.get("yaw") is not None

    def turn(dock_yaw: float) -> float:
        return planner._wrist_for(scene, held, yaw, dock_yaw, False) - current_yaw if aim_yaw else 0.0

    def heading_issue(dock_yaw: float) -> str | None:
        try:
            turn(dock_yaw)
        except PredictionError as exc:
            return str(exc)
        return None

    approach, grip = planner._grip_approach(scene, planner._anchor(scene, box), held, spot, limit, turn,
                                            False, heading_issue, lifts=[approach_lift, limit] if approach_lift else None)
    plan = {**approach, "object": held.id, "support": box.id, "spot": list(spot), "gripSpot": list(grip),
            "lift": limit, "gentle": True, "heldHalf": max(load.hx, load.hy),
            "supportBox": {"cx": bounds.cx, "cy": bounds.cy, "yaw": bounds.yaw, "hx": bounds.hx, "hy": bounds.hy}}
    if aim_yaw:
        plan["wristYaw"] = turn(approach["yaw"]) + current_yaw
    if cover:
        plan["mate"] = True
    if approach_lift is not None:
        plan["approachLift"] = approach_lift
    return planner._receipt(scene, "place", params, 0.10, issues, plan)
