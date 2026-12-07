"""The SimplerEnv Google robot for ``embodiment_from_model.py`` (``simplerenv-google-robot``).

SimplerEnv simulates the Google robot in SAPIEN 2 from ManiSkill2-real2sim's URDF; its robot port solves the
arm's inverse kinematics with SAPIEN's Pinocchio model of that same articulation. This loader composes the robot
exactly as the benchmark does (``GoogleRobotStaticBase``, the benchmark's agent class, loaded into a bare SAPIEN
scene with a ground plane) and tabulates the planar arm's workspace on that Pinocchio model, so the table, the port
and the simulator share one kinematic model. Run it with the lane's own interpreter and paths (``sx_guest.sh``,
``SX_EXTRA_PATH`` naming the lane's episode harness); it needs no MuJoCo.

Frames (all read from the model or the lane's episodes, nothing typed in):
  * pivot: the midpoint of the drive wheels' axles (``link_wheel_left`` / ``link_wheel_right``), the point a
    differential base turns about; the base frame is the robot root's frame lowered to the world floor (z = 0, the
    height the port measures lift from).
  * lift: grasp-point (``link_gripper_tcp``) height above that floor. The root's height above it comes from the
    lane's episodes (the environment places the robot); every episode key the lane runs must agree.
  * reach: distance of the grasp point ahead of the arm mount (the ``joint_torso`` axis, the arm's first joint).
  * tool down: the TCP's approach axis (gripper link to TCP) pointing down, its finger axis (right tip to left tip)
    along the base's lateral axis; wrist yaw / roll rotate that as the port does (``Rz(yaw) Rx(roll) tool_down``).

A cell is reachable when the port's IK (Pinocchio, joint-limit clamped, scored by forward kinematics) puts the TCP
within ``POS_TOL`` and ``ROT_TOL`` of the cell's pose from one of the deterministic seeds, and the posture makes no
robot-robot or robot-ground contact that the episode's start posture does not make (PhysX contacts of one step).

The profile also records every link of the articulation (``links``: parent, frame, joint, a box per visual mesh;
checked against the simulated link poses) and the benchmark camera's mount on its link (``cameras``), so Steward's
generated body moves the robot's own links on the port's real joint encoders.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np

ROBOT_ID = "simplerenv-google-robot"
ARM = ("joint_torso", "joint_shoulder", "joint_bicep", "joint_elbow", "joint_forearm", "joint_wrist", "joint_gripper")
TCP = "link_gripper_tcp"
GRIPPER_LINK = "link_gripper"
TIPS = ("link_finger_tip_right", "link_finger_tip_left")
FINGERS = ("joint_finger_right", "joint_finger_left")
WHEELS = ("link_wheel_left", "link_wheel_right")
CAMERA_LINK = "link_camera"
LANE_KEYS = ("coke_h", "coke_v", "coke_s", "move_near")  # the keys the SimplerEnv lane runs (its queue files)
IK_ITERS = 300
N_RANDOM_SEEDS = 2
WRIST = "joint_wrist"   # the joint that bends the tool about the lateral axis
PITCH_INTERVALS = 8      # resolution of the forward-tilt grid (pitch_axis)


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rot(axis: str, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def _quat2mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat2quat(R: np.ndarray) -> list[float]:
    from transforms3d.quaternions import mat2quat
    return [float(v) for v in mat2quat(R)]


def _version(dist: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:  # noqa: BLE001 -- not installed as a distribution
        return None


# ---------------------------------------------------------------- composition
class Robot:
    """The benchmark's agent in a bare scene (ground plane at the floor, root at the lane's height)."""

    def __init__(self, root_height: float, home: list[float]):
        import sapien.core as sapien
        from mani_skill2_real2sim.agents.robots.googlerobot import GoogleRobotStaticBase

        self.sapien = sapien
        self.engine = sapien.Engine()
        # a renderer gives the links their visual meshes (what a camera, and the benchmark's segmentation, sees)
        self.engine.set_renderer(sapien.SapienRenderer(offscreen_only=True))
        self.scene = self.engine.create_scene()
        self.scene.set_timestep(1 / 513)
        self.scene.add_ground(0.0)
        self.agent = GoogleRobotStaticBase(self.scene, control_freq=3)
        self.robot = self.agent.robot
        self.robot.set_pose(sapien.Pose([0.0, 0.0, root_height]))
        self.root_height = root_height
        self.names = [j.name for j in self.robot.get_active_joints()]
        self.arm_idx = [self.names.index(n) for n in ARM]
        self.qlim = np.array([j.get_limits()[0] for j in self.robot.get_active_joints()], dtype=float)
        self.mask = np.zeros(len(self.names), dtype=int)
        self.mask[self.arm_idx] = 1
        self.home = np.asarray(home, dtype=float)
        self.links = {l.name: l for l in self.robot.get_links()}
        self.link_index = {l.name: i for i, l in enumerate(self.robot.get_links())}
        self.pm = self.robot.create_pinocchio_model()
        self.tcp = self.link_index[TCP]
        self.set(self.home)
        self.allowed = self.contacts()

    def set(self, q: np.ndarray) -> None:
        self.robot.set_qpos(q)
        self.robot.set_qvel(np.zeros(len(q)))
        self.robot.set_drive_target(q)

    def contacts(self) -> set[tuple[str, str]]:
        """Penetrating contact pairs involving the robot after one physics step at the current posture."""
        self.scene.step()
        out = set()
        robot = set(self.links)
        for c in self.scene.get_contacts():
            a, b = c.actor0.name, c.actor1.name
            if (a in robot or b in robot) and c.points and min(p.separation for p in c.points) < 0:
                out.add(tuple(sorted((a, b))))
        return out

    def pose(self, link: str, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Link pose in the base frame (root frame lowered to the floor)."""
        if q is not None:
            self.pm.compute_forward_kinematics(q)
            p = self.pm.get_link_pose(self.link_index[link])
            return np.asarray(p.p, dtype=float) + [0.0, 0.0, self.root_height], _quat2mat(p.q)
        p = self.links[link].get_pose()
        return np.asarray(p.p, dtype=float), _quat2mat(p.q)

    def shapes_aabb(self, link: str) -> tuple[np.ndarray, np.ndarray] | None:
        """AABB, in the base frame at the current posture, of the link's collision shapes' vertices."""
        pl, Rl = self.pose(link)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for s in self.links[link].get_collision_shapes():
            g = s.geometry
            if not hasattr(g, "vertices"):
                raise ValueError(f"{link}: collision shape {type(g).__name__} has no vertices")
            v = np.asarray(g.vertices, dtype=float) * np.asarray(getattr(g, "scale", [1, 1, 1]), dtype=float)
            lp = s.get_local_pose()
            w = (Rl @ (_quat2mat(lp.q) @ v.T + np.asarray(lp.p)[:, None])).T + pl
            lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
        return (lo, hi) if np.isfinite(lo).all() else None

    def solve(self, p: np.ndarray, R: np.ndarray, seed_arm: np.ndarray, pos_tol: float, rot_tol: float):
        """The port's IK: Pinocchio from the seed, clamped to the joint limits, scored by forward kinematics."""
        target = self.sapien.Pose(p - [0.0, 0.0, self.root_height], _mat2quat(R))
        seed = self.home.copy()
        seed[self.arm_idx] = seed_arm
        q, _ok, _err = self.pm.compute_inverse_kinematics(self.tcp, target, initial_qpos=seed,
                                                          active_qmask=self.mask, max_iterations=IK_ITERS)
        q = np.clip(np.asarray(q, dtype=float), self.qlim[:, 0], self.qlim[:, 1])
        tp, tR = self.pose(TCP, q)
        pos_err = float(np.linalg.norm(tp - p))
        rot_err = math.acos(max(-1.0, min(1.0, (np.trace(R @ tR.T) - 1) / 2)))
        if pos_err > pos_tol or rot_err > rot_tol:
            return None
        self.set(q)
        bad = self.contacts() - self.allowed
        self.set(self.home)
        return None if bad else q[self.arm_idx].copy()


def _lane_camera(U, uid: str) -> dict:
    """The benchmark's own camera ``uid`` in a live episode: its config (mount link, mount pose in that link, size,
    intrinsic matrix), the agent config class that declares it, and the camera's live pose in the base frame (the
    robot root lowered to the floor) with the live renderer's intrinsic matrix."""
    cam = U._cameras[uid]
    cfg = cam.camera_cfg
    root = U.agent.robot.get_pose()
    Rb = _quat2mat(root.q)
    pc = cam.camera.get_pose()
    p = Rb.T @ (np.asarray(pc.p, dtype=float) - np.array([root.p[0], root.p[1], 0.0]))
    R = Rb.T @ _quat2mat(pc.q)
    return {"uid": uid, "agent_config": type(U.agent.config).__name__, "actor_uid": cfg.actor_uid,
            "mount_in_link": {"p": [float(v) for v in cfg.p], "q": [float(v) for v in cfg.q]},
            "width": int(cfg.width), "height": int(cfg.height),
            "intrinsic_config": None if cfg.intrinsic is None else np.asarray(cfg.intrinsic, dtype=float).tolist(),
            "intrinsic_live": np.asarray(cam.camera.get_intrinsic_matrix(), dtype=float).tolist(),
            "p_in_base": [float(v) for v in p], "R_in_base": R.tolist()}


def camera_profile(robot: "Robot", cams: dict) -> list[dict]:
    """The robot's own camera, as the benchmark mounts it, in Steward's sensor convention (SAPIEN's: +x along the
    optical axis, +z up). Every lane key must use the same camera at the same pose; the pose composed from the
    model (mount link at the start posture, then the config's mount pose) must match the live camera's."""
    first = next(iter(cams.values()))
    for key, c in cams.items():
        same = (c["uid"], c["actor_uid"], c["agent_config"], c["width"], c["height"]) == \
               (first["uid"], first["actor_uid"], first["agent_config"], first["width"], first["height"])
        if not same or not np.allclose(c["intrinsic_live"], first["intrinsic_live"], atol=1e-6) \
                or not np.allclose(c["p_in_base"], first["p_in_base"], atol=1e-4) \
                or not np.allclose(c["R_in_base"], first["R_in_base"], atol=1e-4):
            raise SystemExit(f"the lane's episodes differ in their camera: {key} {c} vs {first}")
    if first["actor_uid"] not in robot.links:
        raise SystemExit(f"camera {first['uid']} mounts on {first['actor_uid']}, not a link of the robot")
    lp, lR = robot.pose(first["actor_uid"])
    m = first["mount_in_link"]
    p = lp + lR @ np.asarray(m["p"], dtype=float)
    R = lR @ _quat2mat(m["q"])
    dp = float(np.linalg.norm(p - np.asarray(first["p_in_base"])))
    dR = math.acos(max(-1.0, min(1.0, (np.trace(R @ np.asarray(first["R_in_base"]).T) - 1) / 2)))
    if dp > 1e-3 or dR > 1e-3:
        raise SystemExit(f"camera pose from the model differs from the live camera's by {dp:.4f} m / {dR:.4f} rad")
    K = np.asarray(first["intrinsic_live"], dtype=float)
    w, h = first["width"], first["height"]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    # Steward's cameras are ideal pinholes given by fovy (square pixels, centred principal point)
    if abs(fx - fy) > 1e-6 * fx or abs(cx - w / 2) > 1e-6 or abs(cy - h / 2) > 1e-6:
        raise SystemExit(f"camera {first['uid']} is not a centred square-pixel pinhole: fx {fx} fy {fy} cx {cx} cy {cy}")
    fovy = math.degrees(2 * math.atan((h / 2) / fy))
    return [{"id": first["uid"], "model": first["uid"], "body": first["actor_uid"],
             # the mount on the body that carries the camera: SAPIEN's camera frame is Steward's (x forward, z up)
             "mount": {"p": [round(float(v), 6) for v in m["p"]], "q": [round(float(v), 8) for v in m["q"]]},
             "fovy": round(fovy, 6), "width": w, "height": h, "link": first["actor_uid"],
             "p_in_base": [round(float(v), 6) for v in p], "q": [round(v, 8) for v in _mat2quat(R)],
             "intrinsics": {"width": w, "height": h, "fovy": round(fovy, 6), "fx": fx, "fy": fy, "cx": cx, "cy": cy},
             "source": {"benchmark_camera": first["uid"], "agent_config": first["agent_config"],
                        "mount_link": first["actor_uid"], "mount_in_link": m,
                        "intrinsic": "the config's intrinsic matrix, as the live renderer reports it",
                        "pose": "mount link at the lane's start posture, then the config's mount pose; checked "
                                "against the live camera of every lane key",
                        "lane_keys": sorted(cams), "check_m_rad": [round(dp, 7), round(dR, 7)]},
             "convention": "+x optical axis, +z up (SAPIEN camera frame)", "used": True}]


def lane_root(keys=LANE_KEYS) -> dict:
    """Root pose and start posture of the robot in the lane's episodes (idx 0 of each key), via the lane's harness."""
    import episodes_simplerenv as ES  # the lane's episode harness (SX_EXTRA_PATH)
    if os.environ.get("SX_INP"):
        ES.INP = os.environ["SX_INP"].rstrip("/") + "/"
    out = {}
    for key in keys:
        ep = ES.manifest(key)[0]
        env, cam_uid = ES.build(ep)
        ES.reset(env, ep)
        U = env.unwrapped
        r = U.agent.robot.get_pose()
        out[key] = {"root_z": round(float(r.p[2]), 6), "qpos": [round(float(v), 6) for v in U.agent.robot.get_qpos()],
                    "urdf": str(U.agent.urdf_path if hasattr(U.agent, "urdf_path") else U.agent.config.urdf_path),
                    "agent": type(U.agent).__name__, "camera": _lane_camera(U, cam_uid)}
        env.close()
    return {"keys": out, "harness": {"path": os.path.realpath(ES.__file__), "sha256": _sha(ES.__file__)}}


def sources(robot: Robot) -> tuple[list[dict], dict]:
    import mani_skill2_real2sim as M
    import sapien

    from mani_skill2_real2sim import PACKAGE_ASSET_DIR
    urdf = str(robot.agent.config.urdf_path).format(PACKAGE_ASSET_DIR=PACKAGE_ASSET_DIR)
    urdf = os.path.realpath(urdf)
    out = [{"role": "urdf", "path": urdf, "sha256": _sha(urdf)}]
    text = Path(urdf).read_text()
    meshes = sorted(set(re.findall(r"<collision>.*?filename=\"([^\"]+)\"", text, flags=re.S)))
    digest = hashlib.sha256()
    for rel in meshes:
        f = os.path.realpath(os.path.join(os.path.dirname(urdf), rel.replace("package://", "")))
        digest.update(rel.encode() + b"\0" + _sha(f).encode() + b"\n")
    out.append({"role": "collision meshes", "path": os.path.dirname(urdf), "count": len(meshes),
                "sha256": digest.hexdigest()})
    visual = sorted({f for files in _urdf_visuals(urdf).values() for f in files})
    digest = hashlib.sha256()
    for rel in visual:
        digest.update(rel.encode() + b"\0" + _sha(_mesh_path(urdf, rel)).encode() + b"\n")
    out.append({"role": "visual meshes (links boxes)", "path": os.path.dirname(urdf), "count": len(visual),
                "sha256": digest.hexdigest()})
    pkg = Path(M.__file__).parent
    for role, rel in (("agent", "agents/robots/googlerobot.py"), ("agent config", "agents/configs/google_robot/defaults.py"),
                      ("agent loader", "agents/base_agent.py"), ("scene placement", "envs/custom_scenes/base_env.py")):
        out.append({"role": role, "path": os.path.realpath(pkg / rel), "sha256": _sha(pkg / rel)})
    package = {"name": "mani_skill2_real2sim", "version": getattr(M, "__version__", None) or _version("mani_skill2_real2sim"),
               "root": os.path.realpath(pkg), "sapien": getattr(sapien, "__version__", None),
               "sapien_root": os.path.realpath(Path(sapien.__file__).parent)}
    return out, package


# ---------------------------------------------------------------- geometry
def base_geometry(robot: Robot) -> dict:
    """Pivot and the AABB (base frame, start posture) of every collision shape that moves with no arm joint."""
    moving = set()
    for j in robot.robot.get_joints():
        if j.name in ARM or j.name in FINGERS:
            moving.add(j.get_child_link().name)
    changed = True
    while changed:  # descendants of arm links
        changed = False
        for j in robot.robot.get_joints():
            p, c = j.get_parent_link(), j.get_child_link()
            if p is not None and p.name in moving and c.name not in moving:
                moving.add(c.name)
                changed = True
    lo, hi, used = np.full(3, np.inf), np.full(3, -np.inf), []
    for name in robot.links:
        if name in moving:
            continue
        box = robot.shapes_aabb(name)
        if box is None:
            continue
        lo, hi = np.minimum(lo, box[0]), np.maximum(hi, box[1])
        used.append(name)
    wl, wr = (robot.pose(w)[0] for w in WHEELS)
    pivot = (wl + wr) / 2
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"pivot": [r(pivot[0]), r(pivot[1])], "footprint": [r(hi[0] - lo[0]), r(hi[1] - lo[1])],
            "centre": [r((hi[0] + lo[0]) / 2), r((hi[1] + lo[1]) / 2)], "height": r(hi[2] - max(lo[2], 0.0)),
            "groundClearance": r(max(lo[2], 0.0)), "mobile": False, "collisionLinks": sorted(used),
            "pivotSource": "midpoint of " + " and ".join(WHEELS),
            "note": "google_robot_static: the simulated root is fixed; the port moves a virtual base frame"}


def tool_down(robot: Robot) -> tuple[np.ndarray, dict]:
    """Rotation of the TCP in the base frame with the tool pointing down and the fingers across the base."""
    tp, tR = robot.pose(TCP)
    gp, _ = robot.pose(GRIPPER_LINK)
    a = tR.T @ (tp - gp)
    a /= np.linalg.norm(a)
    rp, lp = (robot.pose(t)[0] for t in TIPS)
    c = tR.T @ (lp - rp)
    c -= a * (a @ c)
    c /= np.linalg.norm(c)
    A = np.column_stack([a, c, np.cross(a, c)])
    B = np.column_stack([[0, 0, -1.0], [0, 1.0, 0], np.cross([0, 0, -1.0], [0, 1.0, 0])])
    R = B @ A.T
    # snap to the TCP's axes (the model's frames are axis-aligned to the tool); refuse a skewed tool frame
    S = np.round(R)
    if np.abs(R - S).max() > math.sin(math.radians(10)) or abs(abs(np.linalg.det(S)) - 1) > 1e-6:
        raise ValueError(f"TCP axes are not aligned with its approach / finger axes: {np.round(R, 3).tolist()}")
    return S, {"approach_in_tcp": np.round(a, 4).tolist(), "fingers_in_tcp": np.round(c, 4).tolist()}


def _urdf_visuals(urdf: str) -> dict[str, list[str]]:
    """Mesh file of each ``<visual>`` of each URDF link, in document order (SAPIEN's visual body order)."""
    import xml.etree.ElementTree as ET

    out = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        out[link.get("name")] = [m.get("filename") for v in link.findall("visual") for m in v.iter("mesh")]
    return out


def _mesh_path(urdf: str, rel: str) -> str:
    return os.path.realpath(os.path.join(os.path.dirname(urdf), rel.replace("package://", "")))


def _urdf_path(robot: Robot) -> str:
    from mani_skill2_real2sim import PACKAGE_ASSET_DIR
    return os.path.realpath(str(robot.agent.config.urdf_path).format(PACKAGE_ASSET_DIR=PACKAGE_ASSET_DIR))


def _tight_box(v: np.ndarray, frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smallest-volume box of points ``v`` (link frame) among boxes aligned with ``frames`` and with the points'
    principal axes (as MuJoCo aligns a mesh geom's box): ``(centre, size, rotation)`` in the link frame."""
    w, vec = np.linalg.eigh(np.cov((v - v.mean(0)).T))
    pca = vec[:, ::-1] * np.array([1.0, 1.0, np.sign(np.linalg.det(vec[:, ::-1]))])
    best = None
    for R in frames + [pca]:
        local = v @ R
        lo, hi = local.min(0), local.max(0)
        vol = float(np.prod(hi - lo))
        if best is None or vol < best[0] - 1e-12:
            best = (vol, R @ ((lo + hi) / 2), hi - lo, R)
    return best[1], best[2], best[3]


def _pose_mat(p, q) -> np.ndarray:
    """4x4 transform of a pose; ``q`` is normalised first (the URDF's sensor mounts carry rounded quaternions)."""
    q = np.asarray(q, dtype=float)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _quat2mat(q / np.linalg.norm(q)), np.asarray(p, dtype=float)
    return T


def body_links(robot: Robot, pivot: list[float]) -> list[dict]:
    """Every link of the articulation, for the self-mask, in the generator's ``links`` fields: parent, its frame on
    the parent at zero joint angles (the root's on the pivot frame: base frame shifted to the pivot), the joint it
    moves on (name, type, axis and anchor in its own frame, limits) and one box per visual mesh in its own frame (the
    visual geometry the benchmark renders). Every moving joint must be an active joint of the articulation (the port
    reports every active joint)."""
    urdf = _urdf_path(robot)
    files = _urdf_visuals(urdf)
    active = set(robot.names)
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    joint_of = {j.get_child_link().name: j for j in robot.robot.get_joints() if j.get_parent_link() is not None}
    root = robot.robot.get_links()[0]
    out = []
    order, queue = [], [root.name]
    children: dict[str, list[str]] = {}
    for child, j in joint_of.items():
        children.setdefault(j.get_parent_link().name, []).append(child)
    while queue:
        name = queue.pop(0)
        order.append(name)
        queue += [c for c in children.get(name, [])]
    if sorted(order) != sorted(robot.links):
        raise ValueError(f"links outside the tree from {root.name}: {sorted(set(robot.links) - set(order))}")
    for name in order:
        link = robot.links[name]
        joints = []
        if name == root.name:
            p, R = robot.pose(name)
            origin = {"p": r(p - np.array([pivot[0], pivot[1], 0.0])), "q": r(_mat2quat(R))}
            parent = None
        else:
            j = joint_of[name]
            parent = j.get_parent_link().name
            pip, pic = j.get_pose_in_parent(), j.get_pose_in_child()
            O = _pose_mat(pip.p, pip.q) @ np.linalg.inv(_pose_mat(pic.p, pic.q))
            origin = {"p": r(O[:3, 3]), "q": r(_mat2quat(O[:3, :3]))}
            if j.type != "fixed":
                if j.name not in active or j.type not in ("revolute", "prismatic"):
                    raise ValueError(f"link {name} moves on joint {j.name} ({j.type}), which the port does not report")
                lo, hi = j.get_limits()[0]
                joints.append({"name": j.name, "type": j.type, "axis": r(_quat2mat(pic.q) @ [1.0, 0.0, 0.0]),
                               "anchor": r(pic.p), "limits": [round(float(lo), 6), round(float(hi), 6)]})
        boxes = []
        bodies = link.get_visual_bodies()
        names = files.get(name, [])
        if len(names) != len(bodies):
            raise ValueError(f"link {name}: {len(bodies)} visual bodies, URDF lists {len(names)} visual meshes")
        for vb, mesh in zip(bodies, names):
            lp = vb.local_pose
            Rl = _quat2mat(lp.q)
            v = np.concatenate([np.asarray(s.mesh.vertices, dtype=float) for s in vb.get_render_shapes()])
            v = (Rl @ (v * np.asarray(vb.scale, dtype=float)).T).T + np.asarray(lp.p, dtype=float)
            c, size, Rb = _tight_box(v, [np.eye(3), Rl])
            boxes.append({"geom": mesh, "p": r(c), "q": r(_mat2quat(Rb)), "size": r(size)})
        out.append({"body": name, "parent": parent, "origin": origin, "joints": joints, "boxes": boxes})
    return out


def _chain_poses(links: list[dict], q: dict) -> dict[str, np.ndarray]:
    """Link frames (pivot frame) from ``links`` and joint angles ``q``, composed as Steward composes a joint
    (origin, then a turn about ``axis`` through ``anchor``, or a slide along ``axis``)."""
    out = {}
    for link in links:
        T = (out[link["parent"]] if link["parent"] else np.eye(4)) @ _pose_mat(link["origin"]["p"], link["origin"]["q"])
        for j in link["joints"]:
            a, v = np.asarray(j["axis"], dtype=float), float(q.get(j["name"], 0.0))
            M = np.eye(4)
            if j["type"] == "prismatic":
                M[:3, 3] = a * v
            else:
                K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                Rj = np.eye(3) + math.sin(v) * K + (1 - math.cos(v)) * K @ K
                M[:3, :3], M[:3, 3] = Rj, np.asarray(j["anchor"]) - Rj @ np.asarray(j["anchor"])
            T = T @ M
        out[link["body"]] = T
    return out


def links_check(robot: Robot, links: list[dict], pivot: list[float], samples: int = 6) -> dict:
    """Largest difference between ``links`` composed at sampled joint angles (start posture, zeros, seeded random
    within limits) and the simulated articulation's own link poses at those angles."""
    g = np.random.default_rng(0)
    qs = [robot.home, np.zeros(len(robot.names))] + [
        robot.qlim[:, 0] + g.random(len(robot.names)) * (robot.qlim[:, 1] - robot.qlim[:, 0]) for _ in range(samples)]
    dp = dr = 0.0
    shift = np.array([pivot[0], pivot[1], 0.0])
    for qv in qs:
        mine = _chain_poses(links, dict(zip(robot.names, (float(v) for v in qv))))
        robot.set(np.asarray(qv, dtype=float))
        for name in robot.links:
            p, R = robot.pose(name)
            T = mine[name]
            dp = max(dp, float(np.linalg.norm(T[:3, 3] - (p - shift))))
            # angle from the chord (acos of the trace loses precision near zero)
            dr = max(dr, 2 * math.asin(min(1.0, float(np.linalg.norm(T[:3, :3] - R)) / (2 * math.sqrt(2)))))
    robot.set(robot.home)
    if dp > 1e-4 or dr > 1e-3:
        raise SystemExit(f"links composed from the model differ from its forward kinematics by {dp:.6f} m / {dr:.6f} rad")
    return {"postures": len(qs), "max_dp_m": round(dp, 9), "max_dR_rad": round(dr, 9),
            "against": "SAPIEN link poses of every link after setting the joint angles"}


def gripper_opening(robot: Robot) -> tuple[float, dict]:
    """Jaw travel: the gap between the fingertip collision shapes along the finger axis, open minus closed."""
    fi = [robot.names.index(n) for n in FINGERS]
    lim = robot.qlim[fi]

    def gap(qf):
        q = robot.home.copy()
        q[fi] = qf
        robot.set(q)
        robot.scene.step()
        (rlo, rhi), (llo, lhi) = (robot.shapes_aabb(t) for t in TIPS)
        rc, lc = (rlo + rhi) / 2, (llo + lhi) / 2
        axis = (lc - rc) / np.linalg.norm(lc - rc)
        rv = _verts(robot, TIPS[0]) @ axis
        lv = _verts(robot, TIPS[1]) @ axis
        return float(lv.min() - rv.max())

    g_open, g_closed = gap(lim[:, 0]), gap(lim[:, 1])
    robot.set(robot.home)
    opening = g_open - max(g_closed, 0.0)
    return round(opening, 4), {"gap_open_m": round(g_open, 4), "gap_closed_m": round(g_closed, 4),
                               "finger_limits": np.round(lim, 4).tolist()}


def _verts(robot: Robot, link: str) -> np.ndarray:
    pl, Rl = robot.pose(link)
    out = []
    for s in robot.links[link].get_collision_shapes():
        g = s.geometry
        v = np.asarray(g.vertices, dtype=float) * np.asarray(getattr(g, "scale", [1, 1, 1]), dtype=float)
        lp = s.get_local_pose()
        out.append((Rl @ (_quat2mat(lp.q) @ v.T + np.asarray(lp.p)[:, None])).T + pl)
    return np.vstack(out)


def cell_rotation(td: np.ndarray, yaw: float, roll: float, pitch: float) -> np.ndarray:
    """TCP rotation of a cell: ``pitch`` tilts the tool forward (Steward's ``wrist_pitch`` sign: the tool tip moves
    toward +x, ``asin(m[2, 0]) = pitch`` for ``m = R @ td.T``), i.e. a rotation of ``-pitch`` about the base y axis."""
    return _rot("z", yaw) @ _rot("y", -pitch) @ _rot("x", roll) @ td


def pitch_axis(robot: "Robot") -> tuple[list[float], dict]:
    """Forward tool tilts to tabulate: a uniform grid from 0 up to the wrist joint's smaller travel either side of
    zero, capped at a quarter turn (beyond that the tool points sideways, which the +-pi/2 rolls cover)."""
    lo, hi = robot.qlim[robot.names.index(WRIST)]
    top = min(abs(float(lo)), abs(float(hi)), math.pi / 2)
    step = top / PITCH_INTERVALS
    axis = [round(k * step, 6) for k in range(PITCH_INTERVALS + 1)]
    return axis, {"joint": WRIST, "limits": [round(float(lo), 4), round(float(hi), 4)], "top": round(top, 6),
                  "step": round(step, 6), "intervals": PITCH_INTERVALS,
                  "rolls": "pitched cells are solved at roll 0 only (tool down tilted forward); other rolls pitch 0"}


# ---------------------------------------------------------------- profile
def home_tcp(robot: Robot, pivot: list[float], tool_offset: float) -> dict:
    """The grasp point at the benchmark's start posture in planar-arm terms (forward kinematics of ``robot.home``):
    reach ahead of the mount along the base heading, lift above the floor. A fixed root parks its arm there."""
    p, _R = robot.pose(TCP, robot.home)
    return {"reach": round(float(p[0] - pivot[0] - tool_offset), 4), "lift": round(float(p[2]), 4),
            "joints": {n: round(float(robot.home[i]), 6) for n, i in zip(ARM, robot.arm_idx)}}


def build_profile(gen, step: float) -> dict:
    """``gen`` is the ``embodiment_from_model`` module (grid axes, tolerances, bitmap encoding, summaries)."""
    lane = lane_root()
    roots = {k: v["root_z"] for k, v in lane["keys"].items()}
    homes = {json.dumps(v["qpos"]) for v in lane["keys"].values()}
    if len(set(roots.values())) != 1:
        raise SystemExit(f"the lane's episodes place the robot root at different heights: {roots}")
    urdfs = {v["urdf"] for v in lane["keys"].values()}
    agents = {v["agent"] for v in lane["keys"].values()}
    root_z = next(iter(roots.values()))
    home = json.loads(sorted(homes)[0])
    robot = Robot(root_z, home)
    if {str(robot.agent.config.urdf_path)} != urdfs or {type(robot.agent).__name__} != agents:
        raise SystemExit(f"bare-scene agent {type(robot.agent).__name__} {robot.agent.config.urdf_path} differs from the "
                         f"lane's {agents} {urdfs}")
    srcs, package = sources(robot)
    srcs.append({"role": "episode harness (root height, start posture)", **lane["harness"]})
    base = base_geometry(robot)
    td, td_info = tool_down(robot)
    mount_p, _ = robot.pose(robot.robot.get_active_joints()[robot.arm_idx[0]].get_child_link().name)
    tool_offset = round(float(mount_p[0] - base["pivot"][0]), 4)
    lateral = round(float(mount_p[1] - base["pivot"][1]), 4)
    opening, grip_info = gripper_opening(robot)

    # grid bounds: the chain from the mount, at its longest (all arm joints at zero spread out along the links)
    anchors = [robot.pose(robot.robot.get_active_joints()[i].get_child_link().name, np.zeros(len(robot.names)))[0]
               for i in robot.arm_idx] + [robot.pose(TCP, np.zeros(len(robot.names)))[0]]
    length = float(sum(np.linalg.norm(b - a) for a, b in zip(anchors, anchors[1:])))
    sz = float(anchors[0][2])
    lifts = gen.grid_axis(0.0, sz + length, step)
    reaches = gen.grid_axis(0.0, length, step)
    yaws, rolls = gen.YAWS, gen.ROLLS
    pitches, pitch_info = pitch_axis(robot)
    px, py = base["pivot"]
    bitmap = np.zeros((len(yaws), len(rolls), len(pitches), len(reaches), len(lifts)), dtype=bool)
    sol: dict = {}
    arm_lim = robot.qlim[robot.arm_idx]
    home_arm = robot.home[robot.arm_idx]

    def target(a, b, c, r, k):
        p = np.array([px + tool_offset + reaches[r], py + lateral, lifts[k]])
        return p, cell_rotation(td, yaws[a], rolls[b], pitches[c])

    def seeds(index, extra):
        g = np.random.default_rng(index)
        return extra + [home_arm, np.zeros(len(home_arm))] + [
            arm_lim[:, 0] + g.random(len(home_arm)) * (arm_lim[:, 1] - arm_lim[:, 0]) for _ in range(N_RANDOM_SEEDS)]

    for a in range(len(yaws)):
        for b in range(len(rolls)):
            for c in range(len(pitches)):
                if pitches[c] != 0.0 and rolls[b] != 0.0:
                    continue
                for r in range(len(reaches)):
                    last = None
                    for k in range(len(lifts)):
                        if math.hypot(reaches[r] + tool_offset - (anchors[0][0] - px), lifts[k] - sz) > length + 1e-6:
                            continue
                        p, R = target(a, b, c, r, k)
                        for s in seeds(gen.hash_index((a, b, c, r), k), [last] if last is not None else []):
                            q = robot.solve(p, R, s, gen.POS_TOL, gen.ROT_TOL)
                            if q is not None:
                                bitmap[a, b, c, r, k] = True
                                sol[(a, b, c, r, k)] = last = q
                                break
    first, retried = int(bitmap.sum()), 0
    for _round in range(3):
        found = 0
        for idx in zip(*np.nonzero(~bitmap)):
            nbrs = []
            for axis in (3, 4):
                for d in (-1, 1):
                    n = list(idx)
                    n[axis] += d
                    if 0 <= n[axis] < bitmap.shape[axis] and tuple(n) in sol:
                        nbrs.append(sol[tuple(n)])
            if not nbrs:
                continue
            retried += 1
            p, R = target(*idx)
            for s in nbrs:
                q = robot.solve(p, R, s, gen.POS_TOL, gen.ROT_TOL)
                if q is not None:
                    bitmap[idx] = True
                    sol[tuple(int(v) for v in idx)] = q
                    found += 1
                    break
        if not found:
            break
    grid = {"yaw": [round(v, 6) for v in yaws], "roll": [round(v, 6) for v in rolls], "pitch": list(pitches), "pitchSource": pitch_info,
            "lift": [lifts[0], lifts[-1], step], "reach": [reaches[0], reaches[-1], step]}
    cameras = camera_profile(robot, {k: v["camera"] for k, v in lane["keys"].items()})
    stats = {"cells": int(bitmap.size), "reachable": int(bitmap.sum()), "first_pass": first, "retried": retried}
    links = body_links(robot, base["pivot"])
    link_check = links_check(robot, links, base["pivot"])
    if cameras[0]["body"] not in {link["body"] for link in links}:
        raise SystemExit(f"camera body {cameras[0]['body']} is not a link of the robot")
    # the start posture of every reported joint the arm chain does not cover (head, fingers): links move on them
    home_extra = {n: round(float(robot.home[i]), 6) for i, n in enumerate(robot.names) if n not in ARM}
    return {
        "id": ROBOT_ID, "display": "SimplerEnv Google robot (generated from ManiSkill2-real2sim's model)",
        "generated": {"generator": "steward/tools/embodiment_from_model.py", "generator_version": gen.GENERATOR_VERSION,
                      "loader": "steward/tools/embodiment_google_robot.py", "sources": srcs, "package": package,
                      "numpy": np.__version__, "kinematics": "SAPIEN PinocchioModel of the benchmark's articulation",
                      "lane": {"root_height_m": root_z, "keys": sorted(roots), "start_qpos": home},
                      "ik": {"pos_tol_m": gen.POS_TOL, "rot_tol_rad": round(gen.ROT_TOL, 6), "iters": IK_ITERS,
                             "random_seeds": N_RANDOM_SEEDS, "solver": "Pinocchio IK, joint-limit clamped, FK-scored",
                             **stats},
                      "gripper_probe": None},
        "base": {**base, "frame": "robot root lowered to the floor (z = 0)", "yaw_joint": None,
                 # the benchmark loads the articulation with its root fixed (BaseAgent.fix_root_link)
                 **({"fixedRoot": True} if robot.agent.fix_root_link else {})},
        "torso": None,
        "arms": [{"id": "arm", "model": "grid", "chain": list(ARM),
                  "limits": {n: [round(float(v), 4) for v in robot.qlim[i]] for n, i in zip(ARM, robot.arm_idx)},
                  "home": {**{n: round(float(robot.home[i]), 6) for n, i in zip(ARM, robot.arm_idx)}, **home_extra},
                  "mount": {"body": "joint_torso axis (link_torso origin)", "p_in_base": [round(float(v), 4) for v in mount_p],
                            "tool_offset": tool_offset, "lateral": lateral},
                  "tcp": {"site": TCP, "tool_down": td.tolist(), **td_info},
                  "tool_offset": tool_offset, "lateral": lateral,
                  **({"home_tcp": home_tcp(robot, base["pivot"], tool_offset)} if robot.agent.fix_root_link else {}),
                  "lift_reference": "grasp-point height above the floor the robot stands on (world z = 0)",
                  "envelope": {"grid": grid, "reachable": gen.encode_envelope(bitmap),
                               "columns": gen.columns_summary(grid, bitmap)}}],
        "gripper": {"openingM": opening, "openingSource": "fingertip collision gap open minus closed (" +
                    ", ".join(FINGERS) + ")", **grip_info},
        "links": links,
        "linksCheck": link_check,
        "cameras": cameras,
        "kinematics": kinematics(robot, gen),
    }


# ---------------------------------------------------------------- kinematics section
def _shape_box(shape) -> dict:
    """A SAPIEN 2 collision shape as a box in its link's frame (box: itself; sphere, capsule, convex mesh: the box of
    their extent in the shape's local frame; SAPIEN capsules lie along x)."""
    g = shape.geometry
    kind = type(g).__name__
    if hasattr(g, "half_lengths"):
        c, h = np.zeros(3), np.asarray(g.half_lengths, dtype=float)
    elif hasattr(g, "half_length"):
        c, h = np.zeros(3), np.array([g.half_length + g.radius, g.radius, g.radius])
    elif hasattr(g, "radius"):
        c, h = np.zeros(3), np.full(3, float(g.radius))
    elif hasattr(g, "vertices"):
        v = np.asarray(g.vertices, dtype=float) * np.asarray(getattr(g, "scale", [1, 1, 1]), dtype=float)
        c, h = (v.max(0) + v.min(0)) / 2, (v.max(0) - v.min(0)) / 2
    else:
        raise ValueError(f"collision shape {kind} is not handled")
    lp = shape.get_local_pose()
    R = _quat2mat(lp.q)
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    return {"type": "box", "size": r(h), "p": r(R @ c + np.asarray(lp.p)), "q": r(np.asarray(lp.q) / np.linalg.norm(lp.q)),
            "from": kind}


def _shape_geom(shape, gen) -> dict:
    """A convex mesh shape as its hull (vertices in the link frame); other shapes as :func:`_shape_box`."""
    g = shape.geometry
    if not hasattr(g, "vertices"):
        return _shape_box(shape)
    v = np.asarray(g.vertices, dtype=float) * np.asarray(getattr(g, "scale", [1, 1, 1]), dtype=float)
    lp = shape.get_local_pose()
    v = v @ _quat2mat(lp.q).T + np.asarray(lp.p)
    return {"type": "convex", "vertices": gen.hull_vertices(v), "from": type(g).__name__}


def kinematics(robot: Robot, gen) -> dict:
    """The ``kinematics`` section of the Google robot as the benchmark's articulation states it: every active joint
    (limits as SAPIEN reports them; infinite ones unbounded), the arm group with ``link_gripper_tcp`` as its TCP, each
    link's collision shapes as boxes, and the link pairs the articulation never collides (adjacent links, and pairs
    whose shapes' SAPIEN collision groups exclude each other)."""
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    joints = {}
    for j in robot.robot.get_active_joints():
        lo, hi = (float(v) for v in j.get_limits()[0])
        bounded = math.isfinite(lo) and math.isfinite(hi)
        joints[j.name] = {"type": "prismatic" if j.type == "prismatic" else "revolute",
                          "limits": [round(lo, 6), round(hi, 6)] if bounded else None,
                          "limitKind": "bounded" if bounded else "continuous", "ref": 0.0, "velocity": None}
    collision, groups = {}, {}
    for name, link in robot.links.items():
        shapes = link.get_collision_shapes()
        if shapes:
            collision[name] = [{"geom": f"{name}/collision{k}", **_shape_geom(s, gen)} for k, s in enumerate(shapes)]
            groups[name] = [tuple(int(v) for v in s.get_collision_groups()) for s in shapes]

    def collide(a, b) -> bool:  # SAPIEN/PhysX filter: (a0 & b1 or b0 & a1) and not (a2 & b2)
        return bool(((a[0] & b[1]) or (b[0] & a[1])) and not (a[2] & b[2]))

    parent = {j.get_child_link().name: j.get_parent_link().name for j in robot.robot.get_joints()
              if j.get_parent_link() is not None}
    names = sorted(groups)
    exclude = sorted([a, b] for i, a in enumerate(names) for b in names[i + 1:]
                     if parent.get(a) == b or parent.get(b) == a
                     or not any(collide(x, y) for x in groups[a] for y in groups[b]))
    home = {n: round(float(robot.home[i]), 6) for i, n in enumerate(robot.names)}
    return {"frame": "base: the profile's base frame (pivot on the floor; the root's height above the floor is the "
                     "lane's episode placement)", "joints": joints, "base": None,
            "groups": {"arm": {"joints": list(ARM), "tcp": "tcp", "base": False, "fingers": list(FINGERS)}},
            "tcp": {"tcp": {"link": TCP, "p": [0.0, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0], "source": f"link {TCP}"}},
            "home": home, "collision": collision,
            "collisionExclude": {"pairs": exclude, "source": "adjacent links and SAPIEN collision groups"}}


def refresh_kinematics(gen, profile: dict) -> dict:
    """``--kinematics-only`` for this robot: the articulation built as for the profile (the lane's root height and
    start posture it recorded)."""
    lane = profile["generated"]["lane"]
    robot = Robot(float(lane["root_height_m"]), lane["start_qpos"])
    srcs, _package = sources(robot)
    # the official camera camera_profile read from the lane's episodes, named as the benchmark names it
    cameras = [{**c, "id": c["model"]} for c in profile["cameras"]]
    return {"kinematics": kinematics(robot, gen), "cameras": cameras, "sources": srcs, "addedSources": []}
