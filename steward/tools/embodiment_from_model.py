"""Generate a Steward body profile from a benchmark robot's own model files.

Writes ``steward/embodiments/generated/<id>.yaml`` (JSON text, which is also YAML): the base box about the point the
base turns about, the arm mount, the planar-arm workspace solved on the robot's real kinematics, the gripper opening,
and the path (relative to its package's root, never a host path) and sha256 of every file read. Steward builds the body from that file (``steward.assets.generated``);
the file is never edited by hand. A profile whose recorded source digests differ from the files read now is not
overwritten without ``--regenerate``.

Robots (each loader composes the model exactly as its benchmark does):
  robocasa-panda-omron  robosuite's PandaOmron (Panda arm, Omron mobile base, Panda gripper); needs robosuite on
                        PYTHONPATH as the benchmark lane sets it.
  simplerenv-google-robot  SimplerEnv's Google robot (ManiSkill2-real2sim URDF, SAPIEN 2); its own loader and
                        envelope solver on SAPIEN's Pinocchio model (embodiment_google_robot.py), run with the lane's
                        interpreter and paths.
  libero-mounted-panda  LIBERO's MountedPanda (Panda arm on robosuite's Rethink mount, Panda gripper), a fixed root;
                        needs LIBERO and its robosuite on PYTHONPATH as the benchmark sets them.

The workspace: for every cell (wrist yaw, wrist roll, wrist pitch, reach, lift) damped least squares on the compiled
MuJoCo model (torso joint and arm joints free, inside their limits) from deterministic seeds; a cell is reachable
when the grasp site is within ``POS_TOL`` and its axes within ``ROT_TOL`` of the cell's pose, and no robot geom
touches another one that it does not touch at the home posture. Cells next to a reachable cell are retried from
the neighbours' solutions. The same model files give the same bitmap.

Usage (on the machine holding the benchmark tree, CPU only):
  python embodiment_from_model.py robocasa-panda-omron --out DIR [--gripper-probe probe.json] [--workers 8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:  # the MJCF robots need MuJoCo; the SAPIEN robot (simplerenv-google-robot) runs without it
    import mujoco
except ImportError:  # noqa: F401 -- only the SAPIEN loader is usable then
    mujoco = None

GENERATOR_VERSION = 3
POS_TOL = 0.002  # m
ROT_TOL = math.radians(2.0)
GRID_STEP = 0.02  # m, lift and reach
YAWS = (-math.pi / 2, 0.0, math.pi / 2)
ROLLS = (-math.pi / 2, 0.0, math.pi / 2, math.pi)
PITCHES = (0.0,)
IK_ITERS = 200
N_RANDOM_SEEDS = 2


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_relative(path: str | Path, root: str | Path) -> str:
    """``path`` relative to the package root ``root``, with ``/`` separators. Profiles record no host path: the same
    package installed elsewhere gives the same profile. A path outside ``root`` is an error."""
    rel = Path(os.path.realpath(path)).relative_to(Path(os.path.realpath(root)))
    return rel.as_posix()


@dataclass
class RobotSpec:
    """What the generic steps need to know about one composed robot model.

    Frames: ``base_body`` is the body the port reports the base pose of (the port's base frame); the planar arm's lift
    is the grasp site's height above that body's origin, as the port measures it. ``tool_down`` is the grasp site's
    rotation in the base frame with the wrist at zero yaw, roll and pitch (the port's wrist-zero convention)."""

    id: str
    display: str
    xml: str
    base_body: str
    yaw_joint: str | None  # the base's yaw joint: its anchor is the pivot; None for a base that does not turn
    torso_joint: str | None
    arm_joints: list[str]
    mount_body: str
    tcp_site: str
    finger_joints: list[str]
    home: dict[str, float]
    tool_down: list[list[float]]
    sources: list[dict]
    package: dict
    cameras: list[dict] = field(default_factory=list)
    lateral_target: str = "mount"  # the grasp point's lateral position: the mount's
    fixed_root: bool = False  # the root never moves (a table-mounted arm): the base heading is the arm's plane about
    #                           the first arm joint's vertical axis, and the base never drives


# ---------------------------------------------------------------- loaders
def load_robocasa_panda_omron() -> RobotSpec:
    """PandaOmron composed with robosuite's own classes, as ``robosuite.robots.Robot.load_model`` composes it."""
    import robosuite
    from robosuite.models.bases import robot_base_factory
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.robots import create_robot
    from robosuite.utils.mjcf_utils import xml_path_completion

    robot = create_robot("PandaOmron", idn=0)
    robot.add_base(base=robot_base_factory(robot.default_base, idn=0))
    robot.update_joints()
    robot.update_actuators()
    for arm in robot.arms:
        robot.add_gripper(gripper_factory(robot.default_gripper[arm], idn="_".join(("0", arm))), robot.eef_name[arm])
    xml, camera_sources = robocasa_cameras(robot.get_xml(), robot.name)
    size = robocasa_image_size()
    files = {"arm": "robots/panda/robot.xml", "base": "bases/omron_mobile_base.xml",
             "gripper": "grippers/panda_gripper.xml"}
    root = Path(robosuite.__file__).parent
    sources = [{"role": role, "path": package_relative(xml_path_completion(rel), root),
                "sha256": sha256(xml_path_completion(rel))} for role, rel in files.items()]
    p = root / "models" / "robots" / "compositional.py"
    sources.append({"role": "composition", "path": package_relative(p, root), "sha256": sha256(p)})
    sources += camera_sources
    arm_joints = [f"robot0_joint{i}" for i in range(1, 8)]
    home = dict(zip(arm_joints, (float(v) for v in robot.init_qpos)))
    home["mobilebase0_joint_torso_height"] = float(robot.init_torso_qpos[0])
    return RobotSpec(
        id="robocasa-panda-omron", display="RoboCasa PandaOmron (generated from robosuite's model)", xml=xml,
        base_body="mobilebase0_base", yaw_joint="mobilebase0_joint_mobile_yaw",
        torso_joint="mobilebase0_joint_torso_height", arm_joints=arm_joints, mount_body="robot0_link0",
        tcp_site="gripper0_right_grip_site",
        finger_joints=["gripper0_right_finger_joint1", "gripper0_right_finger_joint2"], home=home,
        tool_down=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], sources=sources,
        package={"name": "robosuite", "version": robosuite.__version__},
        # RoboCasa's official observation cameras (``robocasa.utils.env_utils.create_env``'s default camera_names).
        cameras=[{"id": n, "model": n, **size[n]} for n in ("robot0_agentview_left", "robot0_agentview_right",
                                                             "robot0_eye_in_hand")])


def robocasa_cameras(xml: str, robot_name: str) -> tuple[str, list[dict]]:
    """``xml`` with the robot cameras RoboCasa's kitchen mounts on this robot, added the way
    ``Kitchen.edit_model_xml`` adds them (no camera randomisation, no co-training cameras: the lane's settings), and the
    sources that define them."""
    import xml.etree.ElementTree as ET

    import robocasa
    from robocasa.utils.camera_utils import get_robot_cam_configs

    root = ET.fromstring(xml)
    for name, cfg in get_robot_cam_configs(robot_name, use_cotraining_cameras=False).items():
        parent = cfg.get("parent_body")
        body = next((b for b in root.iter("body") if b.get("name") == parent), None) if parent else None
        if body is None:  # world cameras and cameras on bodies this robot lacks are not the robot's
            continue
        cam = next((c for c in body.findall("camera") if c.get("name") == name), None)
        if cam is None:
            cam = ET.SubElement(body, "camera", mode="fixed", name=name)
        if "sensorsize" in cfg.get("camera_attribs", {}) and "fovy" in cam.attrib:
            del cam.attrib["fovy"]
        cam.set("pos", " ".join(str(v) for v in cfg["pos"]))
        cam.set("quat", " ".join(str(v) for v in cfg["quat"]))
        for k, v in cfg.get("camera_attribs", {}).items():
            cam.set(k, v)
    rc_root = Path(robocasa.__file__).parent
    sources = [{"role": role, "path": package_relative(rc_root / rel, rc_root), "sha256": sha256(rc_root / rel)}
               for role, rel in (("cameras", "utils/camera_utils.py"),
                                 ("camera mounting", "environments/kitchen/kitchen.py"),
                                 ("camera image size", "wrappers/gym_wrapper.py"))]
    return ET.tostring(root, encoding="unicode"), sources


def robocasa_image_size() -> dict:
    """The image size RoboCasa's benchmark evaluation renders every camera at: ``RoboCasaGymEnv`` (the gym env the
    evaluation builds) passes ``PandaOmronKeyConverter.get_camera_config()``'s sizes to ``create_env``, whose own
    default (128x128) it overrides."""
    from robocasa.wrappers.gym_wrapper import PandaOmronKeyConverter

    names, cams, widths, heights = PandaOmronKeyConverter.get_camera_config()
    per = {c: (widths[k] if isinstance(widths, (list, tuple)) else widths,
               heights[k] if isinstance(heights, (list, tuple)) else heights) for k, c in enumerate(cams)}
    return {c: {"width": int(w), "height": int(h),
                "sizeSource": "robocasa/wrappers/gym_wrapper.py PandaOmronKeyConverter.get_camera_config "
                              "(RoboCasaGymEnv passes it to create_env; create_env's own default is 128x128)"}
            for c, (w, h) in per.items()}


def radian_angles(xml: str) -> str:
    """``xml`` compiled with angles in radians, as robosuite's world model (``MujocoWorldBase``) compiles every robot:
    a robot's own file carries no ``<compiler angle>`` and MuJoCo's default is degrees."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("angle", "radian")
    return ET.tostring(root, encoding="unicode")


def load_libero_mounted_panda() -> RobotSpec:
    """LIBERO's MountedPanda composed as ``robosuite.robots.SingleArm.load_model`` composes it (robot, default mount,
    default gripper), with its root where LIBERO's table scenes put it (``base_xpos_offset``: on the floor plane, the
    mount raising the arm). The base frame is the world frame of that composition: the floor under the arm's first
    joint, so lift is the grasp site's height above the floor."""
    import robosuite
    from libero.libero.envs.robots import mounted_panda
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.mounts import mount_factory
    from robosuite.utils.mjcf_utils import xml_path_completion

    robot = mounted_panda.MountedPanda(idn=0)
    robot.add_mount(mount=mount_factory(robot.default_mount, idn=0))
    robot.add_gripper(gripper_factory(robot.default_gripper, idn=0))
    robot.set_base_xpos((0.0, 0.0, 0.0))
    xml = radian_angles(robot.get_xml())
    files = {"arm": "robots/panda/robot.xml", "mount": "mounts/rethink_mount.xml",
             "gripper": "grippers/panda_gripper.xml"}
    sources = [{"role": role, "path": os.path.realpath(xml_path_completion(rel)),
                "sha256": sha256(xml_path_completion(rel))} for role, rel in files.items()]
    sources.append({"role": "robot class", "path": os.path.realpath(mounted_panda.__file__),
                    "sha256": sha256(mounted_panda.__file__)})
    p = Path(robosuite.__file__).parent / "models" / "robots" / "manipulators" / "manipulator_model.py"
    sources.append({"role": "composition", "path": os.path.realpath(p), "sha256": sha256(p)})
    arm_joints = [f"robot0_joint{i}" for i in range(1, 8)]
    return RobotSpec(
        id="libero-mounted-panda", display="LIBERO MountedPanda (generated from LIBERO's robot model)", xml=xml,
        base_body="world", yaw_joint=None, torso_joint=None, arm_joints=arm_joints, mount_body="robot0_link0",
        tcp_site="gripper0_grip_site", finger_joints=["gripper0_finger_joint1", "gripper0_finger_joint2"],
        home=dict(zip(arm_joints, (float(v) for v in robot.init_qpos))),
        tool_down=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], sources=sources,
        package={"name": "robosuite", "version": robosuite.__version__,
                 "root": os.path.realpath(Path(robosuite.__file__).parent)}, fixed_root=True)


LOADERS = {"robocasa-panda-omron": load_robocasa_panda_omron, "libero-mounted-panda": load_libero_mounted_panda}
SAPIEN_ROBOTS = {"simplerenv-google-robot": "embodiment_google_robot"}  # robot id -> loader module beside this file


# ---------------------------------------------------------------- model helpers
def encode_envelope(bitmap: np.ndarray) -> str:
    """Base64 of the packed ``[yaw, roll, pitch, reach, lift]`` bitmap (``steward.ego.grid_arm.decode_envelope``)."""
    import base64

    return base64.b64encode(np.packbits(np.asarray(bitmap, dtype=bool).ravel()).tobytes()).decode("ascii")


def compile_model(xml: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(xml)


def jid(m, name: str) -> int:
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    if i < 0:
        raise KeyError(f"model has no joint {name!r}")
    return i


def home_data(m, spec: RobotSpec) -> mujoco.MjData:
    d = mujoco.MjData(m)
    for name, q in spec.home.items():
        d.qpos[m.jnt_qposadr[jid(m, name)]] = q
    mujoco.mj_forward(m, d)
    return d


def base_frame(m, d, spec: RobotSpec) -> tuple[np.ndarray, np.ndarray]:
    b = m.body(spec.base_body).id
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def subtree(m, root: int) -> set[int]:
    out = {root}
    for b in range(m.nbody):
        a = b
        while a > 0 and a not in out:
            a = m.body_parentid[a]
        if a in out:
            out |= {b}
    return out


def moving_bodies(m, joints: list[str]) -> set[int]:
    """Bodies that move with any of ``joints``."""
    out: set[int] = set()
    for name in joints:
        out |= subtree(m, int(m.jnt_bodyid[jid(m, name)]))
    return out


def geom_box(m, d, g: int, p0: np.ndarray, R0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Min and max corner, in the base frame, of geom ``g``'s bounding box."""
    c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
    R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    world = corners @ R.T + p
    local = (world - p0) @ R0
    return local.min(axis=0), local.max(axis=0)


def base_geometry(m, d, spec: RobotSpec) -> dict:
    """Pivot and the AABB, in the base frame, of every collision geom that moves with neither the arm nor the torso
    lift (the column the arm rides on is the torso's, not the base's)."""
    p0, R0 = base_frame(m, d, spec)
    arm = moving_bodies(m, spec.arm_joints + ([spec.torso_joint] if spec.torso_joint else []))
    lo, hi, used = np.full(3, np.inf), np.full(3, -np.inf), []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in arm or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        a, b = geom_box(m, d, g, p0, R0)
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        used.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}")
    if spec.yaw_joint is not None:
        pivot = (d.xanchor[jid(m, spec.yaw_joint)] - p0) @ R0
    else:
        pivot = np.zeros(3)
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"pivot": [r(pivot[0]), r(pivot[1])], "footprint": [r(hi[0] - lo[0]), r(hi[1] - lo[1])],
            "centre": [r((hi[0] + lo[0]) / 2), r((hi[1] + lo[1]) / 2)], "height": r(hi[2] - max(lo[2], 0.0)),
            "groundClearance": r(max(lo[2], 0.0)), "mobile": spec.yaw_joint is not None, "collisionGeoms": sorted(used),
            **({"fixedRoot": True} if spec.fixed_root else {})}


def hand_box(m, spec: RobotSpec) -> dict:
    """The box, around the grasp site, of every collision geom that moves with the last arm joint (wrist flange, hand
    and fingers, the fingers fully open), with the tool pointing down at zero wrist angles: metres ahead of and
    behind the site along the arm's reach, to its left and right, and below and above it. A reach sweeps this box."""
    d = home_data(m, spec)
    for name in spec.finger_joints:
        lo, hi = m.jnt_range[jid(m, name)]
        d.qpos[m.jnt_qposadr[jid(m, name)]] = hi if abs(hi) >= abs(lo) else lo
    mujoco.mj_forward(m, d)
    site = m.site(spec.tcp_site).id
    sp, sR = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
    to_base = np.array(spec.tool_down)
    hand = subtree(m, int(m.jnt_bodyid[jid(m, spec.arm_joints[-1])]))
    lo, hi, used = np.full(3, np.inf), np.full(3, -np.inf), []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in hand or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h + c
        world = corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        local = ((world - sp) @ sR) @ to_base.T
        lo, hi = np.minimum(lo, local.min(axis=0)), np.maximum(hi, local.max(axis=0))
        used.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}")
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"ahead": r(hi[0]), "behind": r(-lo[0]), "left": r(hi[1]), "right": r(-lo[1]), "above": r(hi[2]),
            "below": r(-lo[2]), "frame": f"{spec.tcp_site}, tool down, zero wrist angles", "collisionGeoms": sorted(used)}


def arm_mount(m, d, spec: RobotSpec, pivot: list[float]) -> dict:
    p0, R0 = base_frame(m, d, spec)
    p = (d.xpos[m.body(spec.mount_body).id] - p0) @ R0
    return {"body": spec.mount_body, "p_in_base": [round(float(v), 4) for v in p],
            "tool_offset": round(float(p[0] - pivot[0]), 4), "lateral": round(float(p[1] - pivot[1]), 4)}


def home_tcp(m, d, spec: RobotSpec, mount: dict, pivot: list[float]) -> dict:
    """The grasp site at the home posture in planar-arm terms: reach ahead of the mount along the base heading,
    lift above the base frame origin (forward kinematics of ``spec.home``)."""
    p0, R0 = base_frame(m, d, spec)
    p = (d.site_xpos[m.site(spec.tcp_site).id] - p0) @ R0
    return {"reach": round(float(p[0] - pivot[0] - mount["tool_offset"]), 4), "lift": round(float(p[2]), 4),
            "joints": {n: spec.home[n] for n in spec.arm_joints if n in spec.home}}


def gripper_opening(m, spec: RobotSpec) -> float:
    """Full jaw opening: the sum of the prismatic finger joints' strokes."""
    total = 0.0
    for name in spec.finger_joints:
        j = jid(m, name)
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE:
            raise ValueError(f"finger joint {name} is not prismatic")
        total += float(m.jnt_range[j][1] - m.jnt_range[j][0])
    return round(total, 4)


def _rot(axis: str, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def cell_rotation(spec: RobotSpec, yaw: float, roll: float, pitch: float) -> np.ndarray:
    """Grasp-site rotation in the base frame at the wrist angles (the port's ``Rz(yaw) Rx(roll) tool_down``). ``pitch``
    tilts the tool forward with Steward's ``wrist_pitch`` sign (the tool tip moves toward +x, ``asin(m[2, 0]) = pitch``
    for ``m = R @ tool_down.T``), i.e. a rotation of ``-pitch`` about the base y axis."""
    return _rot("z", yaw) @ _rot("y", -pitch) @ _rot("x", roll) @ np.array(spec.tool_down)


# ---------------------------------------------------------------- IK worker
_W: dict = {}


def _init_worker(spec_dict: dict) -> None:
    spec = RobotSpec(**spec_dict)
    m = compile_model(spec.xml)
    d = home_data(m, spec)
    joints = ([spec.torso_joint] if spec.torso_joint else []) + spec.arm_joints
    ids = [jid(m, n) for n in joints]
    allowed = _contact_pairs(m, d)
    _W.update(spec=spec, m=m, d=d, home_qpos=d.qpos.copy(), qadr=[m.jnt_qposadr[j] for j in ids],
              dofs=[m.jnt_dofadr[j] for j in ids], rng=np.array([m.jnt_range[j] for j in ids]),
              site=m.site(spec.tcp_site).id, allowed=allowed, frame=base_frame(m, d, spec))


def _contact_pairs(m, d) -> set[tuple[int, int]]:
    mujoco.mj_forward(m, d)
    return {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in d.contact[:d.ncon]}


def _solve(target_p: np.ndarray, target_R: np.ndarray, seed: np.ndarray) -> np.ndarray | None:
    w = _W
    m, d, qadr, dofs, rng, site = w["m"], w["d"], w["qadr"], w["dofs"], w["rng"], w["site"]
    d.qpos[:] = w["home_qpos"]
    d.qpos[qadr] = np.clip(seed, rng[:, 0], rng[:, 1])
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    err = np.zeros(6)
    quat = np.zeros(4)
    for _ in range(IK_ITERS):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        err[:3] = target_p - d.site_xpos[site]
        dR = target_R @ d.site_xmat[site].reshape(3, 3).T
        mujoco.mju_mat2Quat(quat, dR.flatten())
        if quat[0] < 0:
            quat = -quat
        angle = 2.0 * math.acos(min(1.0, quat[0]))
        err[3:] = quat[1:] / max(np.linalg.norm(quat[1:]), 1e-12) * angle
        if np.linalg.norm(err[:3]) < POS_TOL * 0.5 and angle < ROT_TOL * 0.5:
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, site)
        J = np.vstack([jacp, jacr])[:, dofs]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        dq *= min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
        d.qpos[qadr] = np.clip(d.qpos[qadr] + dq, rng[:, 0], rng[:, 1])
    mujoco.mj_forward(m, d)  # FK re-check of the final posture, and its contacts
    pos_err = float(np.linalg.norm(target_p - d.site_xpos[site]))
    dR = target_R @ d.site_xmat[site].reshape(3, 3).T
    rot_err = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))
    if pos_err > POS_TOL or rot_err > ROT_TOL:
        return None
    for c in d.contact[:d.ncon]:
        if tuple(sorted((int(c.geom1), int(c.geom2)))) not in w["allowed"] and c.dist < 0:
            return None
    return d.qpos[qadr].copy()


def _target(cell: tuple[float, float, float, float, float], tool_offset: float, lateral: float,
            pivot: list[float]) -> tuple[np.ndarray, np.ndarray]:
    yaw, roll, pitch, reach, lift = cell
    p0, R0 = _W["frame"]
    local = np.array([pivot[0] + tool_offset + reach, pivot[1] + lateral, lift])
    return p0 + R0 @ local, R0 @ cell_rotation(_W["spec"], yaw, roll, pitch)


def _seeds(index: int, extra: list[np.ndarray]) -> list[np.ndarray]:
    rng = _W["rng"]
    home = np.array([_W["home_qpos"][a] for a in _W["qadr"]])
    gen = np.random.default_rng(index)
    return extra + [home] + [rng[:, 0] + gen.random(len(rng)) * (rng[:, 1] - rng[:, 0]) for _ in range(N_RANDOM_SEEDS)]


def _column(job: tuple) -> tuple[tuple[int, int, int, int], list[np.ndarray | None]]:
    """Every lift of one (yaw, roll, pitch, reach) column, bottom up, each cell seeded by the last solution."""
    key, angles, reach, lifts, geom, shoulder = job
    out: list[np.ndarray | None] = []
    last = None
    for k, lift in enumerate(lifts):
        if shoulder is not None and _beyond(shoulder, reach, lift):
            out.append(None)
            continue
        p, R = _target((*angles, reach, lift), *geom)
        q = None
        for seed in _seeds(hash_index(key, k), [last] if last is not None else []):
            q = _solve(p, R, seed)
            if q is not None:
                break
        out.append(q)
        if q is not None:
            last = q
    return key, out


def _retry(job: tuple) -> tuple[tuple, np.ndarray | None]:
    idx, cell, seeds, geom = job
    p, R = _target(cell, *geom)
    for seed in seeds:
        q = _solve(p, R, seed)
        if q is not None:
            return idx, q
    return idx, None


def hash_index(key: tuple, k: int) -> int:
    return int.from_bytes(hashlib.sha256(repr((key, k)).encode()).digest()[:8], "little")


def grid_axis(lo: float, hi: float, step: float) -> list[float]:
    lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
    return [round(lo + k * step, 6) for k in range(int(round((hi - lo) / step)) + 1)]


def solve_envelope(spec: RobotSpec, tool_offset: float, lateral: float, pivot: list[float],
                   lift_range: tuple[float, float], reach_range: tuple[float, float], workers: int,
                   step: float = GRID_STEP, shoulder: tuple | None = None) -> tuple[dict, np.ndarray, dict, dict]:
    """``(grid, bitmap, stats, solutions)``; ``solutions`` maps a reachable cell's index to its joint vector (torso
    first, then the arm joints)."""
    lifts, reaches = grid_axis(*lift_range, step), grid_axis(*reach_range, step)
    geom = (tool_offset, lateral, pivot)
    bitmap = np.zeros((len(YAWS), len(ROLLS), len(PITCHES), len(reaches), len(lifts)), dtype=bool)
    sol: dict[tuple[int, ...], np.ndarray] = {}
    jobs = [((a, b, c, r), (YAWS[a], ROLLS[b], PITCHES[c]), reaches[r], lifts, geom, shoulder)
            for a in range(len(YAWS)) for b in range(len(ROLLS)) for c in range(len(PITCHES)) for r in range(len(reaches))]
    spec_dict = spec.__dict__
    with multiprocessing.get_context("fork").Pool(workers, _init_worker, (spec_dict,)) as pool:
        for key, column in pool.imap(_column, jobs, chunksize=1):
            for k, q in enumerate(column):
                if q is not None:
                    bitmap[(*key, k)] = True
                    sol[(*key, k)] = q
        first = int(bitmap.sum())
        retried = 0
        for _round in range(3):  # cells next to reachable ones, seeded from the neighbours' solutions
            jobs, shape = [], bitmap.shape
            for idx in zip(*np.nonzero(~bitmap)):
                nbrs = []
                for axis in (3, 4):
                    for dlt in (-1, 1):
                        n = list(idx)
                        n[axis] += dlt
                        if 0 <= n[axis] < shape[axis] and tuple(n) in sol:
                            nbrs.append(sol[tuple(n)])
                a, b, c, r, k = idx
                if nbrs and not (shoulder is not None and _beyond(shoulder, reaches[r], lifts[k])):
                    jobs.append((tuple(idx), (YAWS[a], ROLLS[b], PITCHES[c], reaches[r], lifts[k]), nbrs, geom))
            found = 0
            for idx, q in pool.imap(_retry, jobs, chunksize=16):
                retried += 1
                if q is not None:
                    bitmap[idx] = True
                    sol[idx] = q
                    found += 1
            if not found:
                break
    grid = {"yaw": [round(v, 6) for v in YAWS], "roll": [round(v, 6) for v in ROLLS],
            "pitch": list(PITCHES), "lift": [lifts[0], lifts[-1], step], "reach": [reaches[0], reaches[-1], step]}
    stats = {"cells": int(bitmap.size), "reachable": int(bitmap.sum()), "first_pass": first, "retried": retried}
    return grid, bitmap, stats, sol


def columns_summary(grid: dict, bitmap: np.ndarray) -> list[list[float]]:
    """``[reach, lowest lift, highest lift]`` of the tool-down (yaw 0, roll 0, pitch 0) slice."""
    lifts = [grid["lift"][0] + k * grid["lift"][2] for k in range(bitmap.shape[4])]
    reaches = [grid["reach"][0] + k * grid["reach"][2] for k in range(bitmap.shape[3])]
    s = bitmap[grid["yaw"].index(0.0), grid["roll"].index(0.0), 0]
    out = []
    for r, row in enumerate(s):
        ks = np.nonzero(row)[0]
        if ks.size:
            out.append([round(reaches[r], 4), round(lifts[ks.min()], 4), round(lifts[ks.max()], 4)])
    return out


def kinematic_extent(spec: RobotSpec, tool_offset: float, pivot: list[float]) -> tuple:
    """Lift and reach intervals that bound the grasp site (grid bounds), and the shoulder test used to skip cells no
    posture reaches: ``(lift_range, reach_range, shoulder)`` where ``shoulder = (x, z_lo, z_hi, length)`` in pivot
    terms (reach, lift) is the first arm joint's anchor, swept by the torso, and the chain length beyond it."""
    m = compile_model(spec.xml)
    d = home_data(m, spec)
    p0, R0 = base_frame(m, d, spec)
    anchors = [(d.xanchor[jid(m, n)] - p0) @ R0 for n in spec.arm_joints]
    tcp = (d.site_xpos[m.site(spec.tcp_site).id] - p0) @ R0
    pts = anchors + [tcp]
    length = float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])))
    for n in spec.arm_joints:  # a slide's travel adds to the chain (bound, not exact)
        j = jid(m, n)
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
            length += float(np.abs(m.jnt_range[j]).max())
    rise = 0.0
    if spec.torso_joint:
        lo, hi = m.jnt_range[jid(m, spec.torso_joint)]
        home = spec.home.get(spec.torso_joint, 0.0)
        rise_lo, rise = float(lo - home), float(hi - home)
    else:
        rise_lo = 0.0
    sx, sz = float(anchors[0][0] - pivot[0] - tool_offset), float(anchors[0][2])
    shoulder = (sx, sz + rise_lo, sz + rise, length)
    return (0.0, sz + rise + length), (0.0, sx + length), shoulder


def _beyond(shoulder: tuple, reach: float, lift: float, lateral: float = 0.0) -> bool:
    sx, z_lo, z_hi, length = shoulder
    dz = 0.0 if z_lo <= lift <= z_hi else min(abs(lift - z_lo), abs(lift - z_hi))
    return math.hypot(reach - sx, dz) > length + 1e-6


# ---------------------------------------------------------------- profile
def _collision(m, g: int) -> bool:
    return not (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0)


def _box(lo: np.ndarray, hi: np.ndarray) -> dict:
    return {"min": [round(float(v), 4) for v in lo], "max": [round(float(v), 4) for v in hi]}


def standing_parts(m, d, spec: RobotSpec) -> list[dict]:
    """Every collision geom that moves with no arm joint (the base and what the torso carries: column, arm mount), as
    its bounding box in the base frame over the torso's whole range (a prismatic torso sweeps between its two ends)."""
    arm = moving_bodies(m, spec.arm_joints)
    torso = [] if spec.torso_joint is None else list(m.jnt_range[jid(m, spec.torso_joint)])
    p0, R0 = base_frame(m, d, spec)
    boxes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for q in torso or [None]:
        if q is not None:
            d.qpos[m.jnt_qposadr[jid(m, spec.torso_joint)]] = q
            mujoco.mj_forward(m, d)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in arm or not _collision(m, g):
                continue
            a, b = geom_box(m, d, g, p0, R0)
            lo, hi = boxes.get(g, (a, b))
            boxes[g] = (np.minimum(lo, a), np.maximum(hi, b))
    for name, q in spec.home.items():
        d.qpos[m.jnt_qposadr[jid(m, name)]] = q
    mujoco.mj_forward(m, d)
    return [{"geom": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}", **_box(*boxes[g])}
            for g in sorted(boxes)]


def travel_pose(m, spec: RobotSpec, base: dict, grid: dict, bitmap: np.ndarray, solutions: dict) -> dict | None:
    """The arm's travel (stow) pose: of the tool-down cells (wrist yaw 0, roll 0, pitch 0) whose solved posture keeps
    every collision geom of the arm and gripper, and the grasp site, inside the base footprint in plan, the one whose highest arm part is
    lowest (then the lower lift, then the shorter reach). Returns the cell, its posture and the arm's bounding box in
    the base frame, or None when no tool-down posture stays inside the footprint."""
    d = mujoco.MjData(m)
    joints = ([spec.torso_joint] if spec.torso_joint else []) + spec.arm_joints
    qadr = [m.jnt_qposadr[jid(m, n)] for n in joints]
    arm = moving_bodies(m, spec.arm_joints)
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm and _collision(m, g)]
    cx, cy = base["centre"]
    fx, fy = base["footprint"][0] / 2, base["footprint"][1] / 2
    lifts = [grid["lift"][0] + k * grid["lift"][2] for k in range(bitmap.shape[4])]
    reaches = [grid["reach"][0] + k * grid["reach"][2] for k in range(bitmap.shape[3])]
    a, b = grid["yaw"].index(0.0), grid["roll"].index(0.0)
    best = None
    for (ya, ro, pi, r, k), q in solutions.items():
        if (ya, ro, pi) != (a, b, 0):
            continue
        for name, v in spec.home.items():
            d.qpos[m.jnt_qposadr[jid(m, name)]] = v
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        p0, R0 = base_frame(m, d, spec)
        tcp = (d.site_xpos[m.site(spec.tcp_site).id] - p0) @ R0
        lo, hi = tcp.copy(), tcp.copy()
        for g in geoms:
            u, w = geom_box(m, d, g, p0, R0)
            lo, hi = np.minimum(lo, u), np.maximum(hi, w)
        if lo[0] < cx - fx or hi[0] > cx + fx or lo[1] < cy - fy or hi[1] > cy + fy:
            continue
        key = (round(float(hi[2]), 6), lifts[k], reaches[r])
        if best is None or key < best[0]:
            best = (key, r, k, q, lo, hi)
    if best is None:
        return None
    _, r, k, q, lo, hi = best
    return {"lift": round(lifts[k], 4), "reach": round(reaches[r], 4), "top_m": round(float(hi[2]), 4),
            "joints": {n: round(float(v), 6) for n, v in zip(joints, q)}, **_box(lo, hi),
            "rule": "tool-down cell whose arm stays inside the footprint in plan, lowest arm top"}


_JOINT_TYPES = ({int(mujoco.mjtJoint.mjJNT_HINGE): "revolute", int(mujoco.mjtJoint.mjJNT_SLIDE): "prismatic"}
                if mujoco else {})  # the SAPIEN and URDF loaders run without MuJoCo
MOUNT_TO_MJ = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # mount x forward; MuJoCo camera -z


def _quat(R: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).flatten())
    return [round(float(v), 6) for v in q]


def body_links(m, spec: RobotSpec, pivot: list[float]) -> list[dict]:
    """Every body of the robot from ``base_body`` down, for the self-mask: its parent, its frame on the parent at the
    model's zero posture (the base body's on the pivot frame), the joints it moves on and the box of each visual geom
    (what a camera sees of it) in its own frame. Each joint must be one the port reports (torso, arm, fingers)."""
    root = m.body(spec.base_body).id
    reported = set(([spec.torso_joint] if spec.torso_joint else []) + spec.arm_joints + spec.finger_joints)
    r = lambda v: [round(float(x), 5) for x in v]  # noqa: E731
    out = []
    for b in sorted(subtree(m, root)):
        joints = []  # in MuJoCo's order: each moves the body's frame as left by the ones before it
        for j in range(int(m.body_jntadr[b]), int(m.body_jntadr[b]) + int(m.body_jntnum[b])) if b != root else ():
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if name not in reported or int(m.jnt_type[j]) not in _JOINT_TYPES:
                raise ValueError(f"body {m.body(b).name} moves on joint {name}, which the port does not report")
            joints.append({"name": name, "type": _JOINT_TYPES[int(m.jnt_type[j])], "axis": r(m.jnt_axis[j]),
                           "anchor": r(m.jnt_pos[j])})
        if b == root:
            origin = {"p": r([-pivot[0], -pivot[1], 0.0]), "q": [1.0, 0.0, 0.0, 0.0]}
        else:
            origin = {"p": r(m.body_pos[b]), "q": r(m.body_quat[b])}
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        visual = [g for g in geoms if not _collision(m, g)] or geoms
        boxes = []
        for g in visual:
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            boxes.append({"geom": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}",
                          "p": r(m.geom_pos[g] + Rg.reshape(3, 3) @ c), "q": r(m.geom_quat[g]), "size": r(2 * h)})
        out.append({"body": m.body(b).name, "parent": None if b == root else m.body(int(m.body_parentid[b])).name,
                    "origin": origin, "joints": joints, "boxes": boxes})
    return out


def hull_vertices(v: np.ndarray) -> list[list[float]]:
    """The vertices of the convex hull of ``v`` (N x 3), all of them: the hull MuJoCo collides is the full one,
    so the collision geometry is the model mesh's own hull (rounded to 1e-6 m)."""
    from scipy.spatial import ConvexHull

    v = np.asarray(v, dtype=float)
    return [[round(float(x), 6) for x in p] for p in v[ConvexHull(v).vertices]]


_GEOM_TYPES = {2: "sphere", 3: "capsule", 5: "cylinder", 6: "box"}  # mjtGeom ids kept as primitives; others -> box


def mjcf_collision(m, bodies: set[int]) -> dict[str, list[dict]]:
    """Each body's collision geoms (contype or conaffinity set), in the body frame, MuJoCo size convention (half
    sizes; sphere [r], capsule/cylinder [r, half-length]). A mesh becomes its convex hull (``vertices`` in the body
    frame); an ellipsoid the box of its bounding box in the geom frame (MuJoCo's own ``geom_aabb``)."""
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    out: dict[str, list[dict]] = {}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in bodies or not _collision(m, g):
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        typ = int(m.geom_type[g])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        if typ in _GEOM_TYPES:
            n = {2: 1, 3: 2, 5: 2, 6: 3}[typ]
            prim = {"geom": name, "type": _GEOM_TYPES[typ], "size": r(m.geom_size[g][:n]), "p": r(m.geom_pos[g]),
                    "q": r(m.geom_quat[g])}
        elif typ == 7:  # mesh: its convex hull (MuJoCo collides a mesh as its hull), vertices in the body frame
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            vb = v @ R.reshape(3, 3).T + m.geom_pos[g]
            prim = {"geom": name, "type": "convex", "vertices": hull_vertices(vb),
                    "from": "mesh " + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid) or str(mid))}
        else:
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            prim = {"geom": name, "type": "box", "size": r(h), "p": r(m.geom_pos[g] + R.reshape(3, 3) @ c),
                    "q": r(m.geom_quat[g]), "from": f"mjtGeom {typ} bounding box"}
        out.setdefault(m.body(b).name, []).append(prim)
    return out


def mjcf_kinematics(m, spec: RobotSpec, pivot: list[float]) -> dict:
    """The ``kinematics`` section of an MJCF robot: every joint of the robot's bodies (type, position limits as the
    model states them, reference ``qpos0``, coupling by joint equalities), the planar base joints when the base
    turns (their anchors are the pivot), the joint groups Steward plans with, the grasp site as the TCP, collision
    geometry and the body pairs the model excludes from contact (``<contact><exclude>``; MuJoCo also never collides a
    body with its parent). Velocity limits are not in the model (``null``)."""
    root = m.body(spec.base_body).id
    bodies = subtree(m, root)
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    joints = {}
    for j in range(m.njnt):
        b = int(m.jnt_bodyid[j])
        if b not in bodies or int(m.jnt_type[j]) not in _JOINT_TYPES:
            continue
        name = m.joint(j).name
        limited = bool(m.jnt_limited[j])
        joints[name] = {"type": _JOINT_TYPES[int(m.jnt_type[j])],
                        "limits": r(m.jnt_range[j]) if limited else None,
                        "limitKind": "bounded" if limited else ("continuous" if int(m.jnt_type[j]) == 3 else "unbounded"),
                        "ref": round(float(m.qpos0[m.jnt_qposadr[j]]), 9), "velocity": None}
    for e in range(m.neq):
        if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT) and m.eq_active0[e]:
            a, b = m.joint(int(m.eq_obj1id[e])).name, m.joint(int(m.eq_obj2id[e])).name
            if a in joints and b in joints:
                c = m.eq_data[e]
                joints[a]["mimic"] = {"joint": b, "polycoef": r(c[:5])}
    base = None
    planar = [m.joint(j).name for j in range(int(m.body_jntadr[root]), int(m.body_jntadr[root]) + int(m.body_jntnum[root]))]
    kinds = [(int(m.jnt_type[jid(m, n)]), tuple(np.round(m.jnt_axis[jid(m, n)], 6))) for n in planar]
    # a base that only turns (its yaw hinge, no planar slides) keeps that hinge as an ordinary joint of the model
    if spec.yaw_joint and any(k[0] == int(mujoco.mjtJoint.mjJNT_SLIDE) for k in kinds):
        x = next(n for n, k in zip(planar, kinds) if k == (int(mujoco.mjtJoint.mjJNT_SLIDE), (1.0, 0.0, 0.0)))
        y = next(n for n, k in zip(planar, kinds) if k == (int(mujoco.mjtJoint.mjJNT_SLIDE), (0.0, 1.0, 0.0)))
        if planar != [x, y, spec.yaw_joint] or kinds[2] != (int(mujoco.mjtJoint.mjJNT_HINGE), (0.0, 0.0, 1.0)):
            raise ValueError(f"base joints {planar} are not slide x, slide y, yaw z in that order")
        for n in planar:
            if np.abs(m.jnt_pos[jid(m, n)][:2] - np.asarray(pivot)).max() > 1e-6:
                raise ValueError(f"base joint {n} is not anchored at the pivot {pivot}")
            joints[n] = {"type": _JOINT_TYPES[int(m.jnt_type[jid(m, n)])], "limits": None,
                         "limitKind": "continuous" if n == spec.yaw_joint else "unbounded",
                         "ref": round(float(m.qpos0[m.jnt_qposadr[jid(m, n)]]), 9), "velocity": None}
        base = {"planar": {"x": x, "y": y, "yaw": spec.yaw_joint},
                "frame": f"the frame {spec.base_body} hangs in, moved to the pivot (the planar joints' anchor); "
                         "x, y slide along its axes, yaw turns about its z through the pivot"}
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, spec.tcp_site)
    if site < 0:
        raise KeyError(f"model has no site {spec.tcp_site!r}")
    tcp = {"tcp": {"link": m.body(int(m.site_bodyid[site])).name, "p": r(m.site_pos[site]), "q": r(m.site_quat[site]),
                   "source": f"site {spec.tcp_site}"}}
    group = ([spec.torso_joint] if spec.torso_joint else []) + list(spec.arm_joints)
    groups = {"arm": {"joints": group, "tcp": "tcp", "base": bool(base), "fingers": list(spec.finger_joints)}}
    exclude = []
    for k in range(m.nexclude):
        sig = int(m.exclude_signature[k])
        a, b = sig >> 16, sig & 0xFFFF  # MuJoCo: (body1 << 16) + body2
        if a in bodies and b in bodies:
            exclude.append([m.body(a).name, m.body(b).name])
    return {"frame": "base: the profile's base frame (pivot on the floor)", "joints": joints, "base": base,
            "groups": groups, "tcp": tcp, "home": dict(spec.home), "collision": mjcf_collision(m, bodies),
            "collisionExclude": {"pairs": sorted(exclude), "source": "model <contact><exclude>",
                                 "implicit": "a body never collides with its parent (MuJoCo filterparent)"}}


def camera_mounts(m, spec: RobotSpec, links: list[dict]) -> list[dict]:
    """The robot's cameras Steward uses (``spec.cameras``): the body each rides, its mount on that body (x forward,
    z up) and its vertical field of view, read from the compiled model."""
    bodies = {link["body"] for link in links}
    out = []
    for cam in spec.cameras:
        c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam["model"])
        if c < 0:
            raise KeyError(f"model has no camera {cam['model']!r}")
        body = m.body(int(m.cam_bodyid[c])).name
        if body not in bodies:
            raise ValueError(f"camera {cam['model']} rides {body}, which is not a body of the robot")
        Rc = np.zeros(9)
        mujoco.mju_quat2Mat(Rc, m.cam_quat[c])
        out.append({"id": cam["id"], "model": cam["model"], "body": body,
                    "mount": {"p": [round(float(v), 5) for v in m.cam_pos[c]],
                              "q": _quat(Rc.reshape(3, 3) @ MOUNT_TO_MJ.T)},
                    "fovy": round(float(m.cam_fovy[c]), 4),
                    **{k: cam[k] for k in ("width", "height", "sizeSource") if k in cam}})
    return out


def build_profile(spec: RobotSpec, workers: int, gripper_probe: dict | None = None, step: float = GRID_STEP) -> dict:
    m = compile_model(spec.xml)
    d = home_data(m, spec)
    base = base_geometry(m, d, spec)
    links = body_links(m, spec, base["pivot"])
    mount = arm_mount(m, d, spec, base["pivot"])
    lift_range, reach_range, shoulder = kinematic_extent(spec, mount["tool_offset"], base["pivot"])
    grid, bitmap, stats, solutions = solve_envelope(spec, mount["tool_offset"], mount["lateral"], base["pivot"], lift_range,
                                         reach_range, workers, step, shoulder)
    composed = hashlib.sha256(spec.xml.encode()).hexdigest()
    joints = ([spec.torso_joint] if spec.torso_joint else []) + spec.arm_joints
    gripper = {"openingM": gripper_opening(m, spec), "openingSource": "finger joint ranges " + ", ".join(spec.finger_joints)}
    probe = None
    if gripper_probe:
        gripper.update(speedMps=gripper_probe["speedMps"], speedSource="probe")
        probe = {k: gripper_probe[k] for k in ("script", "sha256", "sim", "run") if k in gripper_probe}
    return {
        "id": spec.id, "display": spec.display,
        "generated": {"generator": "steward/tools/embodiment_from_model.py", "generator_version": GENERATOR_VERSION,
                      "sources": spec.sources, "package": spec.package, "composed_sha256": composed,
                      "mujoco": mujoco.__version__, "numpy": np.__version__,
                      "ik": {"pos_tol_m": POS_TOL, "rot_tol_rad": round(ROT_TOL, 6), "iters": IK_ITERS,
                             "random_seeds": N_RANDOM_SEEDS, **stats},
                      "gripper_probe": probe},
        "base": {**base, "frame": spec.base_body, "yaw_joint": spec.yaw_joint,
                 "standing": standing_parts(m, d, spec)},
        "torso": ({"joint": spec.torso_joint, "range_m": [round(float(v), 4) for v in m.jnt_range[jid(m, spec.torso_joint)]],
                   "home_m": spec.home.get(spec.torso_joint, 0.0)} if spec.torso_joint else None),
        "arms": [{"id": "arm", "model": "grid", "chain": spec.arm_joints,
                  "limits": {n: [round(float(v), 4) for v in m.jnt_range[jid(m, n)]] for n in joints},
                  "home": {n: spec.home[n] for n in joints if n in spec.home},
                  "mount": mount, "tcp": {"site": spec.tcp_site, "tool_down": spec.tool_down},
                  "tool_offset": mount["tool_offset"], "lateral": mount["lateral"],
                  **({"home_tcp": home_tcp(m, d, spec, mount, base["pivot"])} if spec.fixed_root else {}),
                  "lift_reference": f"grasp-site height above the {spec.base_body} origin",
                  "travel": travel_pose(m, spec, base, grid, bitmap, solutions),
                  "hand_box": hand_box(m, spec),
                  "envelope": {"grid": grid, "reachable": encode_envelope(bitmap),
                               "columns": columns_summary(grid, bitmap)}}],
        "gripper": gripper,
        "links": links,
        "cameras": camera_mounts(m, spec, links),
        "kinematics": mjcf_kinematics(m, spec, base["pivot"]),
    }


def write_profile(profile: dict, out_dir: Path, regenerate: bool) -> Path:
    out = Path(out_dir) / f"{profile['id']}.yaml"
    if out.exists():
        old = json.loads(out.read_text())
        old_src = {(s["path"], s["sha256"]) for s in old["generated"]["sources"]}
        new_src = {(s["path"], s["sha256"]) for s in profile["generated"]["sources"]}
        if old_src != new_src and not regenerate:
            raise SystemExit(f"{out}: its source digests differ from the files read now; pass --regenerate")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump(profile), encoding="utf-8")
    return out


def dump(profile: dict) -> str:
    return json.dumps(profile, indent=1, sort_keys=False) + "\n"


def refresh_kinematics(robot: str, profile: dict, model_root: str | None) -> dict:
    """``{"kinematics", "cameras", "sources", "addedSources"}`` of ``robot`` read from its model files now, for
    ``--kinematics-only``: ``sources`` are the files the existing profile must already record, ``addedSources`` new
    files this section reads (they are appended to the profile's sources)."""
    if robot in LOADERS:
        spec = LOADERS[robot]()
        recorded = {x["path"] for x in profile["generated"]["sources"]}
        m = compile_model(spec.xml)
        links = body_links(m, spec, profile["base"]["pivot"])
        return {"kinematics": mjcf_kinematics(m, spec, profile["base"]["pivot"]),
                "cameras": camera_mounts(m, spec, links),
                "sources": [x for x in spec.sources if x["path"] in recorded],
                "addedSources": [x for x in spec.sources if x["path"] not in recorded]}
    import importlib
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    return importlib.import_module(SAPIEN_ROBOTS[robot]).refresh_kinematics(sys.modules[__name__], profile)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("robot", choices=sorted({*LOADERS, *PROFILE_BUILDERS, *SAPIEN_ROBOTS}))
    ap.add_argument("--model-root", help="the benchmark tree the lane loads (robots built by PROFILE_BUILDERS)")
    ap.add_argument("--out", required=True, help="directory to write <id>.yaml into")
    ap.add_argument("--gripper-probe", help="JSON from the brain-free stroke probe (speedMps, script, sha256, sim, run)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--hand-box-only", action="store_true",
                    help="recompute only arms[0].hand_box of the existing profile (its sources must match)")
    ap.add_argument("--kinematics-only", action="store_true",
                    help="recompute only the kinematics and cameras sections of the existing profile from the model "
                         "files (every source it recorded must match the files read now)")
    args = ap.parse_args(argv)
    if args.kinematics_only:
        out = Path(args.out) / f"{args.robot}.yaml"
        profile = json.loads(out.read_text())
        fresh = refresh_kinematics(args.robot, profile, args.model_root)
        # digests, not paths: a loader may name the same file by a host path the profile stores package-relative
        recorded = {s["sha256"] for s in profile["generated"]["sources"]}
        stale = [s["path"] for s in fresh.pop("sources") if s["sha256"] not in recorded]
        if stale:
            raise SystemExit(f"{out}: {stale} differ from the files it records; regenerate it whole")
        profile["generated"]["sources"] += [s for s in fresh.pop("addedSources", []) if s["sha256"] not in recorded]
        profile["generated"]["kinematics_refresh"] = {"generator_version": GENERATOR_VERSION}
        profile["cameras"], profile["kinematics"] = fresh["cameras"], fresh["kinematics"]
        out.write_text(dump(profile), encoding="utf-8")
        print(out)
        return 0
    if args.hand_box_only:
        spec = LOADERS[args.robot]()
        out = Path(args.out) / f"{spec.id}.yaml"
        profile = json.loads(out.read_text())
        if {(s["path"], s["sha256"]) for s in profile["generated"]["sources"]} != \
                {(s["path"], s["sha256"]) for s in spec.sources}:
            raise SystemExit(f"{out}: its source digests differ from the files read now; regenerate it whole")
        arm = profile["arms"][0]
        box = hand_box(compile_model(spec.xml), spec)
        profile["arms"][0] = {**{k: v for k, v in arm.items() if k not in ("envelope", "hand_box")},
                              "hand_box": box, "envelope": arm["envelope"]}
        out.write_text(dump(profile), encoding="utf-8")
        print(out)
        return 0
    probe = json.loads(Path(args.gripper_probe).read_text()) if args.gripper_probe else None
    if args.robot in SAPIEN_ROBOTS:
        import importlib
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        profile = importlib.import_module(SAPIEN_ROBOTS[args.robot]).build_profile(sys.modules[__name__], GRID_STEP)
        if probe:
            profile["gripper"].update(speedMps=probe["speedMps"], speedSource="probe")
            profile["generated"]["gripper_probe"] = {k: probe[k] for k in ("script", "sha256", "sim", "run") if k in probe}
    else:
        profile = build_profile(LOADERS[args.robot](), args.workers, probe)
    print(write_profile(profile, Path(args.out), args.regenerate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
