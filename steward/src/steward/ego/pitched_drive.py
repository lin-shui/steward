"""Drive a screw with a held screwdriver on a pitched wrist.

Opt-in with ``STEWARD_DRIVE_PITCHED=1``; only for arms that tilt the tool (``wrist_pitch_max`` > 0,
the Cobot Magic's Piper).

The stock drive stands a laterally held driver bit-down by rolling a quarter turn about the tool's
reach axis with the tool pointing down. The Piper does not reach that posture anywhere near a
table (measured with its IK at 0.85-1.15 m and 0.15-0.60 m out: no endpoint, no continuous ramp).
It does reach the same bit-down shaft another way: tilt the tool forward ~72-77 deg and roll a
quarter turn about the tool axis. The shaft, gripped across the fingers, then lies along the tilted
tool's x axis, 13-18 deg off vertical (the World welds a driver within 25 deg of the screw axis),
with the gripper held 0.55-0.65 m out at 0.85-0.95 m.

``predict`` plans that posture: the tool tilt and roll that put the bit nearest straight down,
the gripper spot that puts the bit tip on the screw head, and a dock from which the arm moves
continuously from its retracted reach to that posture (reach and tilt together, then the roll),
down to the press and back. ``execute`` follows the same sequence. The geometry's tilt cap
(1.05 rad, sized for carrying and pouring) is raised to ``PITCH_CAP`` only while this plans.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import time

import numpy as np

from steward.math3d import matrix_from_quat, quat_from_axis_angle, quat_mul, quat_rotate

PITCHES = (1.25, 1.32)
PITCH_CAP = 1.40
MIN_REACH = (0.58, 0.61)
# Planning holds the runtime busy; give up on further candidates past this many seconds.
PLAN_BUDGET_S = 12.0
MAX_BIT_TILT_DEG = 20.0
HOVER_M = 0.08
TOOL_DOWN = [0.0, 1.0, 0.0, 0.0]
# Reach offsets in metres for additional presses; negative offsets move toward the robot.
SWEEP_M = (-0.015, 0.015, -0.03, 0.03)


def enabled(planner) -> bool:
    return (os.environ.get("STEWARD_DRIVE_PITCHED") == "1"
            and float(getattr(planner.arm.geometry, "wrist_pitch_max", 0.0) or 0.0) > 0.0
            and hasattr(planner.arm, "_ik"))


@contextlib.contextmanager
def pitch_cap(arm, cap: float = PITCH_CAP):
    """Raise the arm geometry's tilt cap while planning a pitched drive."""
    old = arm.geometry
    if old.wrist_pitch_max >= cap:
        yield
        return
    arm.geometry = dataclasses.replace(old, wrist_pitch_max=cap)
    try:
        yield
    finally:
        arm.geometry = old


def tool_matrix(arm, yaw: float, roll: float, pitch: float) -> np.ndarray:
    """Tool rotation in the base frame for virtual joints, exactly as the Piper IK targets it."""
    pitched = quat_mul(quat_from_axis_angle([0.0, 1.0, 0.0], -pitch), TOOL_DOWN)
    if arm._roll_about_tool_x(pitch, roll):
        rolled = quat_mul(pitched, quat_from_axis_angle([1.0, 0.0, 0.0], -roll))
    else:
        rolled = quat_mul(pitched, quat_from_axis_angle([0.0, 0.0, 1.0], roll))
    return matrix_from_quat(quat_mul(quat_from_axis_angle([0.0, 0.0, 1.0], yaw), rolled))


def _base(planner, es, p) -> np.ndarray:
    rx, ry, ryaw = planner._robot_xy_yaw(es)
    c, s = math.cos(-ryaw), math.sin(-ryaw)
    dx, dy = float(p[0]) - rx, float(p[1]) - ry
    return np.array([c * dx - s * dy, s * dx + c * dy, float(p[2])])


def held_in_tool(planner, es, held, long_half: float) -> tuple[np.ndarray, np.ndarray]:
    """The held driver's bit tip offset from the pinch point and its bit axis, in the tool frame."""
    _, _, ryaw = planner._robot_xy_yaw(es)
    jj = planner._arm_joints(es)
    r0 = tool_matrix(planner.arm, float(jj.get("wrist_yaw", 0.0)), float(jj.get("wrist_roll", 0.0)),
                     float(jj.get("wrist_pitch", 0.0)))
    pinch = np.array([planner.tool_offset + float(jj.get("reach", 0.0)), planner.lateral, float(jj.get("lift", 0.0))])
    bit_w = np.asarray(quat_rotate(held.pose.value["q"], [1.0, 0.0, 0.0]), float)
    tip_w = np.asarray(held.pose.value["p"], float) + long_half * bit_w
    c, s = math.cos(-ryaw), math.sin(-ryaw)
    bit_b = np.array([c * bit_w[0] - s * bit_w[1], s * bit_w[0] + c * bit_w[1], bit_w[2]])
    tip_b = _base(planner, es, tip_w)
    return r0.T @ (tip_b - pinch), r0.T @ bit_b


def postures(arm, bit_t: np.ndarray):
    """(pitch, roll, bit tilt deg) candidates with the bit nearest straight down, yaw 0."""
    out = []
    for pitch in PITCHES:
        best = None
        for roll in np.linspace(-math.pi, math.pi, 73):
            if arm._roll_about_tool_x(pitch, float(roll)):
                continue
            bit = tool_matrix(arm, 0.0, float(roll), pitch) @ bit_t
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(bit[2])))))
            if best is None or tilt < best[2]:
                best = (pitch, float(roll), tilt)
        if best is not None and best[2] <= MAX_BIT_TILT_DEG:
            out.append(best)
    return out


def path_ok(arm, start_joints: dict, legs: list[dict], hold: dict) -> bool:
    """Continuous IK through ``legs`` (each a dict of virtual joints to reach linearly from the
    previous one) starting at ``hold`` (virtual joints the arm holds after docking)."""
    at = {"wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0, **hold}
    targets = [dict(at)]
    for leg in legs:
        end = {**at, **leg}
        steps = max(1, *(math.ceil(abs(end[k] - at[k]) / (0.03 if k in ("lift", "reach") else 0.12)) for k in leg))
        targets += [{k: at[k] + (end[k] - at[k]) * i / steps for k in at} for i in range(1, steps + 1)]
        at = end
    return arm.reachable_path(targets, start_joints=start_joints)


def predict(planner, es, params: dict, held, target, support, seat_issues: list[str]) -> dict:
    from steward.ego.esim import PredictionError, entity_box

    _, _, screw_top = entity_box(target)
    held_box, _, _ = entity_box(held)
    long_half = max(held_box.hx, held_box.hy)
    off_t, bit_t = held_in_tool(planner, es, held, long_half)
    fix_notes: list[str] = []
    if os.environ.get("STEWARD_PITCHED_TIP_LENGTH_FIX") == "1" or os.environ.get("STEWARD_PITCHED_FLAT_BIT_FIX") == "1":
        off_t, bit_t, fix_notes = _refine_held(held, long_half, off_t, bit_t)
    if abs(float(bit_t[2])) > 0.5:
        raise PredictionError(
            f"{held.id} shaft points along the tool axis; put it down and take it from the side "
            "so the shaft crosses the fingers, then drive_screw again")
    cands = postures(planner.arm, bit_t)
    # Measured: the Piper reaches the tilted tool rolled -90 deg, not +90 deg. A bit on the gripper's
    # right needs +90: say how to lay the driver so the next grasp has it on the left.
    if cands and all(roll > 0.0 for _p, roll, _t in cands):
        raise PredictionError(
            f"{held.id} bit lies on the gripper's right; this arm only stands a bit that lies on the "
            "gripper's left. Put the driver down flat with its bit pointing 90 deg left of the heading "
            "the robot drives from (shaft along the table edge it works at), take it again, then drive_screw")
    cands = [c for c in cands if c[1] <= 0.0]
    if not cands:
        raise PredictionError(f"no tool tilt and roll stand {held.id} within {MAX_BIT_TILT_DEG:.0f} deg of bit-down")
    depth = float(params.get("aimTipDepth", 0.005))
    spot = [float(target.pose.value["p"][0]), float(target.pose.value["p"][1])]
    anchor = planner._anchor(es, support) if planner._affords(support, "support-surface") else support
    if not planner._affords(anchor, "support-surface"):
        under = planner._support_of(es, support)
        anchor = under if under is not None and planner._affords(under, "support-surface") else planner._self(es)
    start_joints = {j.id: j.q.value[0] for j in planner._self(es).rigid.joints if j.q.value}
    reasons = []
    started = time.monotonic()
    rx, ry, _ = planner._robot_xy_yaw(es)
    toward = math.atan2(spot[1] - ry, spot[0] - rx)

    def facing(heading: float) -> str | None:
        # Only the side the robot already faces the screw from: every other side costs the arm
        # solver seconds per check while the runtime waits (measured ~10 s per full search).
        if abs(math.atan2(math.sin(heading - toward), math.cos(heading - toward))) > math.radians(60):
            return "pitched drive works from the side facing the robot"
        return None
    retract = float(planner.config.retract_floor) if hasattr(planner.config, "retract_floor") else 0.28
    retract = max(retract, 0.28)
    # First only the side the robot faces the screw from; every side only if that finds nothing.
    for side_issue in (facing, None):
        for pitch, roll, tilt in cands:
            r1 = tool_matrix(planner.arm, 0.0, roll, pitch)
            off_b = r1 @ off_t
            press = screw_top - depth - float(off_b[2])
            hover = press + HOVER_M
            roll_side = -1.0 if roll < 0 else 1.0

            def grip_at(heading: float, off_b=off_b) -> tuple[float, float]:
                c, s = math.cos(heading), math.sin(heading)
                return (spot[0] - (c * off_b[0] - s * off_b[1]), spot[1] - (s * off_b[0] + c * off_b[1]))

            memo: dict = {}

            def approach_path(heading: float, reach: float, near: float, pitch=pitch, roll=roll,
                              hover=hover, press=press, memo=memo) -> bool:
                # The retract search calls this for every candidate retracted reach; the checked motion
                # does not depend on it, so solve each (heading, reach) once.
                key = (round(heading, 2), round(reach, 3))
                if key not in memo:
                    hold = {"lift": hover, "reach": retract}
                    legs = [{"reach": reach, "wrist_pitch": pitch}, {"wrist_roll": roll}, {"lift": press}, {"lift": hover}]
                    memo[key] = path_ok(planner.arm, start_joints, [{"lift": hover, "reach": retract}] + legs, hold)
                return memo[key]

            for min_reach in MIN_REACH:
                if time.monotonic() - started > PLAN_BUDGET_S:
                    reasons.append(f"planning budget {PLAN_BUDGET_S:.0f} s spent")
                    break
                try:
                    with pitch_cap(planner.arm):
                        approach = planner._approach(
                            es, anchor, grip_at, hover, {held.id}, heading_issue=side_issue, pitches=(pitch,), lifts=[hover, press],
                            wrist=lambda _h, roll=roll: (0.0, roll), approach_path=approach_path,
                            min_reach=min_reach)
                except PredictionError as exc:
                    reasons.append(f"pitch {pitch:.2f} roll {roll:.2f} reach>={min_reach:.2f}: {str(exc)[:160]}")
                    continue
                grip = grip_at(approach["yaw"])
                # The dock must not tilt or hold a long reach on the way in: the executor tilts after
                # docking, from the retracted reach (``_dock`` reads these two keys).
                approach.pop("wristPitch", None)
                approach.pop("retractReach", None)
                issues = seat_issues + fix_notes + [
                    f"pitched drive: tilt the tool {math.degrees(pitch):.0f} deg forward and roll "
                    f"{math.degrees(roll):.0f} deg so the bit stands {tilt:.0f} deg off vertical; press "
                    f"{planner.config.drive_hold_s:.1f}s on {target.id}; screwdriver stays in the gripper",
                    f"bit tip aimed at screw (grip [{grip[0]:.3f}, {grip[1]:.3f}] -> spot "
                    f"[{spot[0]:.3f}, {spot[1]:.3f}], tip {off_b.round(3).tolist()} from the pinch)",
                ]
                plan = {
                    **approach,
                    "object": held.id,
                    "target": target.id,
                    "support": support.id,
                    "spot": list(spot),
                    "gripSpot": list(grip),
                    "lift": hover,
                    "pressLift": press,
                    "driveS": planner.config.drive_hold_s,
                    "gentle": True,
                    "bitDown": True,
                    "pitchedDrive": {"pitch": pitch, "roll": roll, "bitTiltDeg": round(tilt, 1),
                                     "retractReach": retract, "side": roll_side,
                                     "planS": round(time.monotonic() - started, 2)},
                }
                return planner._receipt(es, "drive_screw", params, 0.08, issues, plan)
    raise PredictionError("no pitched drive posture: " + "; ".join(reasons[:4]))


def execute(ex, job, plan: dict) -> None:
    """Dock, tilt and reach out together, roll the bit down, press, hold, and undo it in reverse."""
    pd = plan["pitchedDrive"]
    ex._dock(job, plan)
    grip = plan.get("gripSpot", plan["spot"])
    ex._align_lateral(grip)
    ex._restore_planned_reach(plan, grip)
    turn = ex.config.wrist_turn_s
    ex._set_joint("reach", pd["retractReach"])
    ex._set_joint("lift", plan["lift"])
    if abs(float(ex._state()["joints"].get("wrist_roll", 0.0))) > 0.05:
        ex._ramp_joint("wrist_roll", 0.0, turn)
    if abs(float(ex._state()["joints"].get("wrist_yaw", 0.0))) > 0.05:
        ex._ramp_joint("wrist_yaw", 0.0, turn)
    reach = ex._reach_to(grip)
    ex._ramp_joints({"reach": reach, "wrist_pitch": pd["pitch"]}, max(turn, 2.0 * pd["pitch"]))
    ex._ramp_joint("wrist_roll", pd["roll"], max(turn, 2.0 * abs(pd["roll"])))
    job.log.append(f"pitched drive: tool tilted {pd['pitch']:.2f} rad, rolled {pd['roll']:.2f} "
                   f"(bit {pd['bitTiltDeg']} deg off vertical)")
    ex._align_lateral(grip)
    ex._set_joint("reach", ex._reach_to(grip))
    ex._set_joint("lift", plan["pressLift"])
    ex._wait(float(plan.get("driveS", 1.5)))
    job.log.append(f"drove {plan['target']} with {plan['object']}")
    ex._set_joint("lift", plan["lift"])
    if os.environ.get("STEWARD_PITCHED_SWEEP_FIX") == "1":
        _sweep(ex, job, plan, grip)
    ex._ramp_joint("wrist_roll", 0.0, max(turn, 2.0 * abs(pd["roll"])))
    ex._ramp_joints({"reach": pd["retractReach"], "wrist_pitch": 0.0}, max(turn, 2.0 * pd["pitch"]))
    ex._backoff(plan)
    job.message = f"drove {plan['target']} with {plan['object']}"


def _sweep(ex, job, plan: dict, grip) -> None:
    """Press at each reachable offset and return to hover between presses. Restore the planned reach
    afterward."""
    from steward.ego.skills import SkillFailed

    reach0 = float(ex._reach_to(grip))
    pressed = []
    for off in SWEEP_M:
        try:
            ex._set_joint("reach", reach0 + off)
            ex._set_joint("lift", plan["pressLift"])
            ex._wait(float(plan.get("driveS", 1.5)))
            pressed.append(off)
        except SkillFailed as exc:
            job.log.append(f"[PITCHED_SWEEP] reach {off:+.3f} m skipped: {str(exc)[:80]}")
        finally:
            ex._set_joint("lift", plan["lift"])
    ex._set_joint("reach", reach0)
    job.log.append(f"[PITCHED_SWEEP] pressed again at reach offsets {pressed} m")


def _tool_length(held) -> float | None:
    """The held tool's shaft length from its tool feature (tip to head), if it reads like a driver's."""
    saved = held.state_vars.get("toolFeature") if getattr(held, "state_vars", None) else None
    feature = getattr(saved, "value", None)
    if not feature or "tip" not in feature or "head" not in feature:
        return None
    length = float(np.linalg.norm(np.asarray(feature["tip"], float) - np.asarray(feature["head"], float)))
    return length if 0.08 <= length <= 0.40 else None


def _refine_held(held, long_half: float, off_t: np.ndarray, bit_t: np.ndarray):
    """Refine the bit about the held centre. Shaft endpoints measure length without the box padding; a
    flat grasp constrains the shaft to the finger plane."""
    notes = []
    centre_t = np.asarray(off_t, float) - long_half * np.asarray(bit_t, float)
    bit = np.asarray(bit_t, float)
    half = long_half
    if os.environ.get("STEWARD_PITCHED_FLAT_BIT_FIX") == "1" and abs(float(bit[2])) <= 0.5:
        flat = np.array([bit[0], bit[1], 0.0])
        if float(np.linalg.norm(flat)) > 1e-6:
            notes.append(f"[PITCHED_FLAT_BIT] bit {bit.round(3).tolist()} taken flat across the fingers")
            bit = flat / float(np.linalg.norm(flat))
    if os.environ.get("STEWARD_PITCHED_TIP_LENGTH_FIX") == "1":
        length = _tool_length(held)
        if length is not None:
            notes.append(f"[PITCHED_TIP_LENGTH] tip {length / 2:.3f} m from the centre (box half {long_half:.3f} m)")
            half = length / 2
    return centre_t + half * bit, bit, notes
