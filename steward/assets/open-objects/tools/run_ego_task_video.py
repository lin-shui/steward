#!/usr/bin/env python3
"""Run an open-objects scenario with steward-bot Ego skills and record an overview MP4.

Uses Phase-0 pick/place/navigate (same path as ``steward shuttle`` / ``cup_to_table``):
the robot drives, grasps and places. Sparse free-camera captures run on the pump
thread so EGL rendering does not starve Ego skills.

Pass ``--hybrid-dump`` to also write per-frame mesh RGB-D + camera pose + live entity
poses under ``hybrid_dump/`` for offline NPU 3DGS compositing
(``npu_hybrid_video.py`` / ``run_hybrid_task_video.sh``).

Example (from ``steward/``)::

    PYTHONPATH=src python assets/open-objects/tools/run_ego_task_video.py \\
        --root var/steward-oo --scenario oo-libero-ego --speed 8 --hybrid-dump
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

_TOOLS = Path(__file__).resolve().parent
_STEWARD_SRC = Path(__file__).resolve().parents[3] / "src"
for _p in (_TOOLS, _STEWARD_SRC):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mujoco
import numpy as np
from mujoco import MjvCamera
from PIL import Image, ImageDraw

from gs_compose import (  # noqa: E402
    free_camera_c2w,
    free_camera_intrinsics,
    resolve_object_dir,
)
from steward.authoring.service import AuthoringService
from steward.cli import _host, _start_ego
from steward.mission import (
    MissionFailed,
    _explore,
    _find,
    _footprint_m,
    _move,
    call,
    simtime_sleep,
)
from steward.net import HttpError
from steward.scene.extent import entity_body_ids
from steward.world.sim import HIDDEN_GROUP

DEFAULT_ROOT = Path("var/steward-oo")
# Encode fps for the final mp4; live capture is sparse so pump stays responsive.
FPS = 4
WIDTH, HEIGHT = 640, 360
# Wall seconds between opportunistic captures during long skills (EGL ~3s/frame here).
LIVE_CAPTURE_EVERY_S = 12.0


class OverviewRecorder:
    def __init__(self, host, out: Path, stop: threading.Event, *, hybrid_dump: bool = False):
        self.host = host
        self.out = out
        self.stop = stop
        self.hybrid_dump = hybrid_dump
        self.frames_dir = out / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.hybrid_dir = out / "hybrid_dump"
        if hybrid_dump:
            self.hybrid_dir.mkdir(parents=True, exist_ok=True)
        self.index: list[dict] = []
        self.events: list[dict] = []
        self.n = 0
        self.burst = 0
        self.label = "ego · robot"
        self.lock = threading.Lock()
        self.cam = MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        # Fixed kitchen overview: keeps steward-bot, table and counter in frame.
        self.cam.lookat[:] = [0.2, 0.4, 0.85]
        self.cam.distance = 5.5
        self.cam.azimuth = 140
        self.cam.elevation = -28
        self._gs_entity_ids: list[str] = []
        self._asset_by_entity: dict[str, str] = {}
        self._scene_template: dict | None = None
        self._pose_trail: list[dict] = []
        scenario = getattr(host, "scenario", None) or {}
        entities = []
        if isinstance(scenario, dict):
            self._scene_template = scenario.get("sceneState")
            entities = (self._scene_template or {}).get("entities") or []
        for e in entities:
            eid = e.get("id")
            asset = e.get("asset")
            aid = asset.get("id") if isinstance(asset, dict) else asset
            if not eid or not aid:
                continue
            self._asset_by_entity[str(eid)] = str(aid)
            if resolve_object_dir(str(aid)) is not None:
                self._gs_entity_ids.append(str(eid))
        if hybrid_dump:
            print(
                f"[hybrid-dump] trail+offline gs props={len(self._gs_entity_ids)} "
                f"{self._gs_entity_ids}",
                flush=True,
            )

    def apply_scenario_view(self, view: dict | None):
        if not view:
            return
        if "lookat" in view:
            self.cam.lookat[:] = view["lookat"]
        if "distance" in view:
            self.cam.distance = float(view["distance"])
        if "azimuth" in view:
            self.cam.azimuth = float(view["azimuth"])
        if "elevation" in view:
            self.cam.elevation = float(view["elevation"])

    def mark(self, phase: str, **extra):
        with self.lock:
            ev = {"t": round(self.host.sim.time, 3), "frame": self.n, "phase": phase, **extra}
            self.events.append(ev)
            self.label = f"{phase}"
            self.burst = max(self.burst, 1)  # request a lightweight pose snapshot
        print(f"[phase] {phase}", flush=True)

    def set_label(self, text: str):
        with self.lock:
            self.label = text

    def _track_robot(self):
        """Gently bias the overview toward the robot without clipping room walls."""
        if getattr(self, "fixed_view", False):
            return
        sim = self.host.sim
        try:
            pose = sim._entity_pose("w:robot-1")
            # Blend toward robot but stay near the kitchen center.
            self.cam.lookat[0] = 0.65 * 0.2 + 0.35 * pose["p"][0]
            self.cam.lookat[1] = 0.65 * 0.4 + 0.35 * pose["p"][1]
            self.cam.lookat[2] = 0.85
            self.cam.distance = max(self.cam.distance, 5.5)
        except Exception:
            pass  # keep previous framing if an entity is briefly unavailable

    def _hide_gs_geoms(self, sim) -> list[tuple[int, int]]:
        """Temporarily mark GS-prop geoms hidden; return (gid, old_group) to restore."""
        if not self._gs_entity_ids:
            return []
        model = sim.model
        body_ids: set[int] = set()
        for eid in self._gs_entity_ids:
            try:
                names = sim.build.names[eid]
            except KeyError:
                continue
            body_ids.update(entity_body_ids(model, names))
        saved: list[tuple[int, int]] = []
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) in body_ids:
                saved.append((gid, int(model.geom_group[gid])))
                model.geom_group[gid] = HIDDEN_GROUP
        return saved

    def snapshot_trail(self) -> None:
        """Record camera + entity poses only (no EGL). Safe during live Ego pumping."""
        sim = self.host.sim
        with sim.lock:
            self._track_robot()
            stamp = float(sim.time)
            label = self.label
            lookat = [float(v) for v in self.cam.lookat]
            distance = float(self.cam.distance)
            azimuth = float(self.cam.azimuth)
            elevation = float(self.cam.elevation)
            fovy = float(getattr(sim, "free_camera_fovy", None) or sim.model.vis.global_.fovy)
            if callable(fovy):
                fovy = float(fovy())
            entity_poses = []
            for eid, asset in self._asset_by_entity.items():
                try:
                    pose = sim._entity_pose(eid)
                except Exception:
                    continue
                entity_poses.append(
                    {"entity": eid, "asset": asset, "p": pose["p"], "q": pose["q"]}
                )
            # Always include the robot for overview framing.
            if "w:robot-1" not in self._asset_by_entity:
                try:
                    pose = sim._entity_pose("w:robot-1")
                    entity_poses.append(
                        {"entity": "w:robot-1", "asset": "steward-bot",
                         "p": pose["p"], "q": pose["q"]}
                    )
                except Exception:
                    pass
        trail = {
            "frame": self.n,
            "t": round(stamp, 3),
            "label": label,
            "lookat": lookat,
            "distance": distance,
            "azimuth": azimuth,
            "elevation": elevation,
            "fovy": fovy,
            "entity_poses": entity_poses,
        }
        with self.lock:
            self._pose_trail.append(trail)
            self.index.append({"frame": self.n, "t": trail["t"], "label": label, "trail": True})
            self.n += 1

    def capture_once(self):
        """Legacy EGL overview capture — only call after Ego has finished."""
        self.snapshot_trail()
        # Render the latest trail row immediately for a mesh overview PNG.
        row = self._pose_trail[-1]
        self._render_overview_row(row)

    def _render_overview_row(self, row: dict) -> Path:
        import copy

        from steward.world.sim import WorldSim

        scene = copy.deepcopy(self._scene_template or {"entities": []})
        by_id = {e["id"]: e for e in scene.get("entities") or []}
        for pose in row["entity_poses"]:
            ent = by_id.get(pose["entity"])
            if ent is None:
                continue
            ent["pose"] = {"value": {"p": pose["p"], "q": pose["q"]}}
        sim = WorldSim(scene, speed=0.0, seed=0, appearance="textured")
        mujoco.mj_forward(sim.model, sim.data)
        cam = MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = row["lookat"]
        cam.distance = float(row["distance"])
        cam.azimuth = float(row["azimuth"])
        cam.elevation = float(row["elevation"])
        sim.model.vis.global_.fovy = float(row["fovy"])
        r = mujoco.Renderer(sim.model, HEIGHT, WIDTH)
        try:
            r.update_scene(sim.data, camera=cam)
            rgb = r.render().copy()
        finally:
            r.close()
            try:
                sim.stop()
            except Exception:
                pass
        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, WIDTH, 26), fill=(18, 18, 18))
        draw.text(
            (8, 5),
            f"{row['label']}  t={row['t']:.1f}s"[:110],
            fill=(255, 255, 255),
        )
        path = self.frames_dir / f"frame_{row['frame']:05d}.png"
        img.save(path)
        return path

    def export_hybrid_dump_offline(self) -> int:
        """Replay the pose trail into fresh WorldSims and write hybrid_dump RGB-D frames."""
        import copy

        from steward.world.sim import WorldSim

        if not self.hybrid_dump or not self._pose_trail or self._scene_template is None:
            return 0
        trail_path = self.hybrid_dir / "pose_trail.json"
        trail_path.write_text(
            json.dumps(self._pose_trail, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written = 0
        for row in self._pose_trail:
            scene = copy.deepcopy(self._scene_template)
            by_id = {e["id"]: e for e in scene.get("entities") or []}
            for pose in row["entity_poses"]:
                ent = by_id.get(pose["entity"])
                if ent is None:
                    continue
                ent["pose"] = {"value": {"p": pose["p"], "q": pose["q"]}}
            sim = WorldSim(scene, speed=0.0, seed=0)
            mujoco.mj_forward(sim.model, sim.data)
            lookat = row["lookat"]
            distance = float(row["distance"])
            azimuth = float(row["azimuth"])
            elevation = float(row["elevation"])
            fovy = float(row["fovy"])
            sim.model.vis.global_.fovy = fovy
            cam = MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = lookat
            cam.distance = distance
            cam.azimuth = azimuth
            cam.elevation = elevation
            saved = self._hide_gs_geoms(sim)
            r = mujoco.Renderer(sim.model, HEIGHT, WIDTH)
            try:
                r.update_scene(sim.data, camera=cam)
                mesh_rgb = r.render().copy()
                r.enable_depth_rendering()
                try:
                    mesh_depth = r.render().copy().astype(np.float32)
                finally:
                    r.disable_depth_rendering()
            finally:
                r.close()
                for gid, group in saved:
                    sim.model.geom_group[gid] = group
            try:
                sim.stop()
            except Exception:
                pass
            frame_dir = self.hybrid_dir / f"frame_{row['frame']:05d}"
            frame_dir.mkdir(parents=True, exist_ok=True)
            c2w, eye, forward, up, right = free_camera_c2w(
                lookat, distance, azimuth, elevation
            )
            pose_payload = {
                "free_camera": {
                    "lookat": lookat,
                    "distance": distance,
                    "azimuth": azimuth,
                    "elevation": elevation,
                },
                "render": free_camera_intrinsics(fovy, WIDTH, HEIGHT),
                "c2w": c2w.tolist(),
                "eye": eye.astype(float).tolist(),
                "forward": np.asarray(forward, float).tolist(),
                "up": np.asarray(up, float).tolist(),
                "right": np.asarray(right, float).tolist(),
                "label": row["label"],
                "t": row["t"],
            }
            (frame_dir / "pose.json").write_text(
                json.dumps(pose_payload, indent=2) + "\n", encoding="utf-8"
            )
            (frame_dir / "entity_poses.json").write_text(
                json.dumps(row["entity_poses"], indent=2) + "\n", encoding="utf-8"
            )
            np.save(frame_dir / "mesh_head_camera_rgb.npy", mesh_rgb)
            np.save(frame_dir / "mesh_head_camera_depth.npy", mesh_depth)
            Image.fromarray(mesh_rgb).save(frame_dir / "mesh_layer_rgb.png")
            written += 1
            print(f"[hybrid-dump] offline {frame_dir.name}", flush=True)
        return written

def _find_all(summary: dict, category: str, min_probability: float = 0.25) -> list[dict]:
    cands = [o for o in summary["objects"]
             if o["categories"].get(category, 0.0) >= min_probability and o["existence"] >= 0.5]
    return sorted(cands, key=lambda o: (-_footprint_m(o), -o["categories"][category]))


def _place_on(api: str, obj: dict, support: dict, log: list, timeout_s: float) -> None:
    """Pick ``obj`` and place it on ``support`` (bowl/plate/table)."""
    _move(api, obj, support, log, timeout_s)


def mission(api: str, rec: OverviewRecorder, timeout_s: float = 300.0) -> dict:
    log: list[dict] = []
    # Phase-0 ideal perception often already lists props; explore only if needed.
    rec.mark("settle")
    simtime_sleep(api, 1.5)
    summary = call("GET", f"{api}/ego/summary")
    table = _find(summary, "table")
    cup = _find(summary, "cup")
    if table is None or cup is None:
        rec.mark("explore")
        log.append({"step": "explore", "state": _explore(api, timeout_s)["state"]})
        summary = call("GET", f"{api}/ego/summary")
        table = _find(summary, "table")
        cup = _find(summary, "cup")

    plate = _find(summary, "plate")
    pot = _find(summary, "pot")
    bowls = _find_all(summary, "bowl")
    if table is None or cup is None:
        raise MissionFailed(f"missing essentials table={table is not None} cup={cup is not None}")
    print(json.dumps({
        "found": {
            "table": None if table is None else table["id"],
            "plate": None if plate is None else plate["id"],
            "cup": None if cup is None else cup["id"],
            "pot": None if pot is None else pot["id"],
            "bowls": [b["id"] for b in bowls],
        }}, ensure_ascii=False), flush=True)

    # 1) cup: counter → table
    rec.mark("move_cup", cup=cup["id"], table=table["id"])
    rec.set_label("1/3  机器人搬杯子到餐桌")
    _place_on(api, cup, table, log, timeout_s)

    # 2) one bowl onto the table (avoid plate-edge risk rejects)
    summary = call("GET", f"{api}/ego/summary")
    table = _find(summary, "table") or table
    bowls = _find_all(summary, "bowl")
    if table is not None and bowls:
        bowl = bowls[-1]
        rec.mark("move_bowl", bowl=bowl["id"], on=table["id"])
        rec.set_label("2/3  机器人把碗搬到餐桌")
        print(f"[bowl] {bowl['id']} -> table {table['id']}", flush=True)
        try:
            _place_on(api, bowl, table, log, timeout_s)
        except MissionFailed as exc:
            log.append({"step": "bowl-skipped", "error": str(exc)})
            print(f"[bowl] skipped: {exc}", flush=True)

    # 3) pot → table (optional if the table is already full)
    summary = call("GET", f"{api}/ego/summary")
    pot = _find(summary, "pot")
    table = _find(summary, "table")
    if pot is not None and table is not None:
        rec.mark("move_pot", pot=pot["id"])
        rec.set_label("3/3  机器人搬锅到餐桌")
        try:
            _place_on(api, pot, table, log, timeout_s)
        except MissionFailed as exc:
            log.append({"step": "pot-skipped", "error": str(exc)})
            print(f"[pot] skipped: {exc}", flush=True)
            # Fall back: leave pot, park robot near the table for the final shot.
            try:
                from steward.mission import _approach_to_observe
                _approach_to_observe(api, table, distance=1.0)
            except Exception:
                pass

    rec.mark("done")
    rec.set_label("完成  机器人已执行搬运")
    simtime_sleep(api, 2.0)
    return {"log": log, "summary": call("GET", f"{api}/ego/summary")}


def encode_mp4(frames_dir: Path, mp4: Path, fps: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(mp4),
    ]
    print("[ffmpeg]", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (mp4.parent / "ffmpeg.log").write_text(proc.stdout)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--scenario", default="oo-libero-ego")
    ap.add_argument("--wca-port", type=int, default=0, help="0 = ephemeral free port")
    ap.add_argument("--robot-port", type=int, default=0)
    ap.add_argument("--api-port", type=int, default=0)
    ap.add_argument("--speed", default="max")
    ap.add_argument("--timeout-s", type=float, default=420.0)
    ap.add_argument(
        "--hybrid-dump",
        action="store_true",
        help="also write hybrid_dump/ (mesh RGB-D + pose + entity poses) for NPU 3DGS video",
    )
    args = ap.parse_args()

    out = args.root / "runs" / f"{args.scenario}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)

    authoring = AuthoringService(args.root)
    if args.scenario not in authoring.list_scenarios():
        raise SystemExit(f"scenario {args.scenario!r} missing under {args.root}")
    scenario_rec = authoring.load_scenario(args.scenario)

    speed = math.inf if args.speed in ("max", "") else float(args.speed)
    ns = SimpleNamespace(
        root=str(args.root),
        scenario=args.scenario,
        speed=speed,
        seed=0,
        wca_port=args.wca_port,
        robot_port=args.robot_port,
        api_port=args.api_port,
        phase="phase0",
        # freeze_idle deadlocks explore/look-around: the clock only advances on robot
        # input, while the first explore waits on that clock.
        freeze_idle=False,
        bind_wait=2.0,
        pause_on_perception_fault=False,
        body=None,
        dispatch_task=False,
        odom_drift=False,
        appearance="textured",
        misnames_config="",
        world_harness=None,
        robot_harness=None,
        turn_budget_s=None,
        ego_api="",
    )

    host = runtime = api = None
    stop_rec = threading.Event()
    outcome: dict = {}

    try:
        host = _host(ns, out / "host")
        runtime, api = _start_ego(host.robot_servers["w:robot-1"].url, args.api_port,
                                  out / "ego", bind_wait_s=2.0)
        print(json.dumps({"console": f"{host.wca.url}/console", "ego": api.url, "out": str(out),
                          "scenario": args.scenario},
                         ensure_ascii=False), flush=True)

        rec = OverviewRecorder(host, out, stop_rec, hybrid_dump=args.hybrid_dump)
        rec.apply_scenario_view(scenario_rec.get("view"))
        # LIBERO-furniture scenes: keep a high fixed overview so near walls never occlude.
        if args.scenario.startswith("oo-libero"):
            rec.fixed_view = True
            rec.cam.lookat[:] = [0.2, 0.3, 0.9]
            rec.cam.distance = 6.8
            rec.cam.azimuth = 135
            rec.cam.elevation = -38
        rec.mark("boot")

        def work():
            try:
                outcome["result"] = mission(api.url, rec, timeout_s=args.timeout_s)
            except (MissionFailed, HttpError, Exception) as exc:
                outcome["error"] = f"{type(exc).__name__}: {exc}"
                rec.mark("failed", error=str(exc))
                print(f"[mission] {outcome['error']}", flush=True)

        worker = threading.Thread(target=work, name="oo-mission", daemon=True)
        worker.start()
        # Pose snapshots only while Ego runs (no EGL). Softpipe overview / hybrid RGB-D
        # are rendered offline after the mission so the world clock stays alive.
        next_snap = time.monotonic() + 4.0
        while worker.is_alive():
            host.pump(0.05)
            take = False
            with rec.lock:
                if rec.burst > 0:
                    rec.burst -= 1
                    take = True
            now = time.monotonic()
            if not take and now >= next_snap:
                take = True
                next_snap = now + 4.0
            if take:
                try:
                    rec.snapshot_trail()
                except Exception as exc:
                    print(f"[trail] skip: {exc}", flush=True)
        worker.join(timeout=1)
        with rec.lock:
            rec.label = "完成 · 终态"
        for _ in range(4):
            host.pump(0.05)
            try:
                rec.snapshot_trail()
            except Exception:
                pass
            time.sleep(0.05)
        stop_rec.set()
        if not rec._pose_trail:
            rec.snapshot_trail()

        print(f"[record] offline overview from {len(rec._pose_trail)} pose snapshots ...", flush=True)
        for row in rec._pose_trail:
            try:
                rec._render_overview_row(row)
            except Exception as exc:
                print(f"[record] overview skip frame_{row['frame']:05d}: {exc}", flush=True)
        if args.hybrid_dump:
            print("[hybrid-dump] offline mesh RGB-D from pose trail ...", flush=True)
            n_hy = rec.export_hybrid_dump_offline()
            print(f"[hybrid-dump] wrote {n_hy} frames under {rec.hybrid_dir}", flush=True)

        meta = {
            "scenario": args.scenario,
            "mode": "ego-skills-phase0",
            "fps": FPS,
            "width": WIDTH,
            "height": HEIGHT,
            "frames": rec.n,
            "duration_s": round(rec.n / FPS, 3),
            "events": rec.events,
            "index": rec.index,
            "hybrid_dump": bool(args.hybrid_dump),
            "hybrid_dump_dir": str(rec.hybrid_dir) if args.hybrid_dump else None,
            "task": scenario_rec.get("task"),
            "outcome": {k: (v if k != "result" else {"log_steps": len(v.get("log", []))})
                        for k, v in outcome.items()},
            "error": outcome.get("error"),
        }
        if "result" in outcome:
            (out / "mission_result.json").write_text(
                json.dumps(outcome["result"], indent=2, ensure_ascii=False, default=str) + "\n"
            )
        (out / "replay.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        (out / "events.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rec.events)
        )

        mp4 = out / f"{args.scenario}_operation.mp4"
        encode_mp4(rec.frames_dir, mp4, FPS)
        latest = args.root / "runs" / f"{args.scenario}-latest"
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(out.name)
        print(json.dumps({"out": str(out), "mp4": str(mp4), "frames": rec.n,
                          "error": outcome.get("error")}, ensure_ascii=False), flush=True)
        return 0 if "error" not in outcome else 1
    finally:
        stop_rec.set()
        if api is not None:
            try:
                api.stop()
            except Exception:
                pass
        if runtime is not None:
            try:
                runtime.stop()
            except Exception:
                pass
        if host is not None:
            try:
                host.stop()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
