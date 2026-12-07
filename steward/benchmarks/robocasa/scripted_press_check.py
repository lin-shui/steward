"""Positive control for the RoboCasa port: a scripted button press at the button's true position, scored by the
official check.

It shows that the port's own translations (base target, planar arm targets, step counting) are enough to finish an
official episode inside the official horizon, independently of Steward's perception and skills. The script reads
the button's position from the simulator, which a robot port never serves; this is an evaluator-side check and no
part of the robot interface.

Sequence, through the same ``command`` / ``wait_until`` the HTTP routes call: slide the base sideways until the arm's
plane passes through the microwave's start button, bring the tool to the button's height in front of it, push
forward with the fingertips leading until the official state reports the microwave on, retract. Then the official ``_check_success``.

Usage: python scripted_press_check.py [--task TurnOnMicrowave] [--seeds 0,1] [--out ./press_check_out]
Exit code 0 = every listed episode ended with official success.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robocasa_port as P  # noqa: E402

STANDOFF_M = 0.12  # distance in front of the button at which the tool arrives before it pushes
PUSH_PAST_M = 0.06  # the push target lies this far past the button's centre
PUSH_WAIT_S = 4.0  # the push is given this long to switch the official state
RETRACT_M = 0.25  # the official check also wants the gripper more than 0.15 m from the button


def _settle(bot, seconds: float) -> None:
    bot.wait_until(None, seconds, 600.0)


def run(task: str, seed: int, out: str, pitch: float) -> dict:
    bot = P.RoboCasaPort(task, "target", seed, out, 0.0)
    env = bot.env
    fixture = env.microwave
    button = np.array(env.sim.data.geom_xpos[env.sim.model.geom_name2id(f"{fixture.naming_prefix}start_button")])
    p0, R0 = bot._base_frame()
    local = R0.T @ (button - p0)  # the button in the base frame: forward, left, up
    x, y, yaw = bot.base_pose()
    side = float(local[1]) - P.LATERAL
    bot.command({"base": [x - math.sin(yaw) * side, y + math.cos(yaw) * side, yaw]})
    _settle(bot, 4.0)
    p0, R0 = bot._base_frame()
    local = R0.T @ (button - p0)
    reach_at = float(local[0]) - P.TOOL_OFFSET + P.SHIFT  # reach that puts the grip site on the button
    lift = float(button[2]) - bot.floor_z
    bot.command({"gripper": "close"})
    bot.command({"joints": {"reach": reach_at - STANDOFF_M, "lift": lift, "wrist_pitch": pitch, "wrist_roll": 0.0,
                            "wrist_yaw": 0.0}})
    _settle(bot, 5.0)
    bot.command({"joints": {"reach": reach_at + PUSH_PAST_M}})  # one push: the fingertips arrive at speed
    pressed_step = None
    for _ in range(int(PUSH_WAIT_S / bot.dt)):
        _settle(bot, bot.dt)
        if fixture.get_state()["turned_on"]:
            pressed_step = bot.steps
            break
    p0, R0 = bot._base_frame()
    at_push = [round(float(v), 3) for v in R0.T @ (bot.d.site_xpos[bot.site] - button)]  # forward, left, up
    try:
        bot.command({"joints": {"reach": reach_at - RETRACT_M}})
        _settle(bot, 4.0)
    except P.EpisodeOver:  # the port ends the episode at the first official success, as RoboCasa's rollout does
        pass
    site = bot.d.site_xpos[bot.site]
    rec = {"task": task, "seed": seed, "wrist_pitch": pitch, "lang": bot.instruction, "base_side_shift_m": round(side, 3),
           "lateral_error_m": round(float(local[1]) - P.LATERAL, 3), "pressed_step": pressed_step,
           "tool_minus_button_at_push_m": at_push, "button_height_m": round(lift, 3),
           "layout_id": bot.scene["layout_id"], "style_id": bot.scene["style_id"], "turned_on": bool(fixture.get_state()["turned_on"]),
           "tool_to_button_m": round(float(np.linalg.norm(site - button)), 3), "steps": bot.steps,
           "horizon_steps": bot.horizon_steps, "success": bot.success_step is not None,
           "success_step": bot.success_step}
    try:
        env.close()
    except Exception:  # noqa: BLE001 - closing the simulator is best effort; the record is already complete
        pass
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="TurnOnMicrowave")
    ap.add_argument("--seeds", default="0", help="comma-separated episode seeds of the target split")
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "press_check_out"))
    ap.add_argument("--pitch", type=float, default=1.4, help="wrist pitch of the tool during the push (rad); 1.4 points the fingertips forward")
    a = ap.parse_args()
    rows = [run(a.task, int(s), os.path.join(a.out, f"{a.task}_s{int(s)}"), a.pitch) for s in a.seeds.split(",")]
    for r in rows:
        print(json.dumps(r), flush=True)
    with open(os.path.join(a.out, "press_check.json"), "w") as f:
        json.dump(rows, f, indent=1)
    ok = sum(r["success"] for r in rows)
    print(f"official success {ok}/{len(rows)}")
    raise SystemExit(0 if ok == len(rows) else 1)


if __name__ == "__main__":
    main()
