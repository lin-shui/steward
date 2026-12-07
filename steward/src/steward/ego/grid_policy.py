"""Body facts of a generated body with a tabulated arm (``steward.ego.grid_arm.GridArm``), read from its profile.

The built-in defaults (``MotionConfig``, ``EsimConfig``) are tuned to the kitchen robot. A generated body takes the
facts below from its own model instead (``steward.ego.bodies._generated_body_config``):

- travel (stow) pose: the generator's ``arms[0].travel`` cell (inside the footprint, lowest arm top);
- floor obstacle height: the top of every part standing on the base (``base.standing``) and of the arm at its travel
  pose, plus ``EsimConfig.standing_clearance``.
"""
from __future__ import annotations


def standing_top(profile: dict) -> float | None:
    """Top of every part standing on the base and of the arm at its travel pose, in the base frame; None when the
    profile lists neither."""
    tops = [float(p["max"][2]) for p in profile["base"].get("standing") or []]
    travel = profile["arms"][0].get("travel")
    if travel:
        tops.append(float(travel["max"][2]))
    return max(tops) if tops else None
