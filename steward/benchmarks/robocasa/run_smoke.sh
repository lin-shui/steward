#!/usr/bin/env bash
# Brain-free smoke test of the RoboCasa robot port: start the port on one official episode, read /identity and
# /sensors, save one RGB frame per official camera, check the images and depth, send one arm command and one base
# command, advance the clock, check that both moved, and check that an untranslatable command gets HTTP 400. No Steward, no model, no network beyond 127.0.0.1.
#
# Environment (defaults in brackets):
#   PYTHON [python3]  TASK [PickPlaceCounterToCabinet]  SPLIT [target]  SEED [0]  PORT [20941]
#   OUT [./smoke_out]  STEWARD_BODY [robocasa-panda-omron]  MUJOCO_GL [egl]  (osmesa on CPU-only hosts)
#   STEWARD_BENCH_RENDERER [native]  (npu_tex: also set MUJOCO_GL=disable and NPU_DEVICE)
#   REPLAY [unset]  run directory of a recorded episode, passed as --replay
# Exit code 0 = pass. Results: $OUT/smoke.json, frames $OUT/<camera>.png, port log $OUT/port.log.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python3}
TASK=${TASK:-PickPlaceCounterToCabinet}; SPLIT=${SPLIT:-target}; SEED=${SEED:-0}; PORT=${PORT:-20941}
OUT=${OUT:-$PWD/smoke_out}
export MUJOCO_GL=${MUJOCO_GL:-egl}
case $MUJOCO_GL in egl|osmesa) export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-$MUJOCO_GL};; esac
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT"
T0=$(date +%s)
"$PYTHON" "$HERE/robocasa_port.py" --task "$TASK" --split "$SPLIT" --seed "$SEED" --port "$PORT" --out "$OUT" \
  ${REPLAY:+--replay "$REPLAY"} > "$OUT/port.log" 2>&1 0<&- &
PID=$!
echo "port pid $PID"
cleanup() { if kill -0 "$PID" 2>&-; then echo "stopping port pid $PID: $(tr '\0' ' ' < /proc/$PID/cmdline | cut -c1-200)"; kill "$PID"; fi; }
trap cleanup EXIT
for _ in $(seq 1 1800); do
  grep -q "robot port up" "$OUT/port.log" && break
  kill -0 "$PID" 2>&- || { echo "port exited during start"; tail -20 "$OUT/port.log"; exit 1; }
  sleep 1
done
grep -q "robot port up" "$OUT/port.log" || { echo "port did not start in 30 min"; exit 1; }
echo "port up after $(( $(date +%s) - T0 )) s"
"$PYTHON" - "$PORT" "$OUT" "${STEWARD_BODY:-robocasa-panda-omron}" <<'EOF'
import io, json, sys, urllib.request
import numpy as np
from PIL import Image

port, out, body = int(sys.argv[1]), sys.argv[2], sys.argv[3]
base = f"http://127.0.0.1:{port}"

def get(path):
    with urllib.request.urlopen(base + path, timeout=600) as r:
        return r.read()

def post(path, obj):
    req = urllib.request.Request(base + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())

res, ok = {}, True
ident = json.loads(get("/identity"))
res["identity"] = ident
res["profile_ok"] = ident.get("embodiment") == body
ok &= res["profile_ok"]
sens = json.loads(get("/sensors"))
res["cameras"] = [c["id"] for c in sens["cameras"]]
kin = json.loads(get("/sensors/kinematics"))
res["kinematics"] = {"reference_camera": kin["reference_camera"], "views": sorted(kin["views"])}
res["kinematics_ok"] = (kin["reference_camera"] == "robot0_agentview_left" == res["cameras"][0] and sorted(kin["views"]) == sorted(res["cameras"])
                        and np.allclose(kin["views"]["robot0_agentview_left"]["camera_to_reference"], np.eye(4)))
ok &= res["kinematics_ok"]
res["images"] = {}
for c in sens["cameras"]:
    w, h = c["intrinsics"]["width"], c["intrinsics"]["height"]
    png = get(f"/camera/rgb?camera={c['id']}&width={w}&height={h}")
    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    Image.fromarray(img).save(f"{out}/{c['id']}.png")
    z = np.load(io.BytesIO(get(f"/sensors/rgbd?camera={c['id']}")))
    depth = z["depth"]
    st = {"shape": list(img.shape), "mean": round(float(img.mean()), 2), "std": round(float(img.std()), 2),
          "depth_valid_frac": round(float((depth > 0).mean()), 3),
          "depth_median_m": round(float(np.median(depth[depth > 0])) / 1000, 3) if (depth > 0).any() else None}
    st["sane"] = img.shape[0] == h and img.shape[1] == w and 5 < st["mean"] < 250 and st["std"] > 5 and st["depth_valid_frac"] > 0.5
    ok &= st["sane"]
    res["images"][c["id"]] = st
j0 = sens["joints"]
cmd = {"lift": j0["lift"] + 0.05}  # one planar target; the others stay where they are
res["command"] = post("/command", cmd)
res["clock"] = post("/clock/wait", {"seconds": 1.5, "timeoutS": 600})
j1 = json.loads(get("/sensors/proprioception"))["joints"]
res["lift_before_after"] = [round(j0["lift"], 4), round(j1["lift"], 4)]
res["moved"] = j1["lift"] - j0["lift"] > 0.02
ok &= res["moved"]
import math, urllib.error
o0 = sens["odometry"]
res["base_command"] = post("/command", {"base": [o0["x"] + 0.1 * math.cos(o0["yaw"]), o0["y"] + 0.1 * math.sin(o0["yaw"]), o0["yaw"]]})
post("/clock/wait", {"seconds": 2.0, "timeoutS": 600})
o1 = json.loads(get("/sensors"))["odometry"]
res["base_before_after"] = [[round(o0[k], 4) for k in ("x", "y", "yaw")], [round(o1[k], 4) for k in ("x", "y", "yaw")]]
res["base_moved_m"] = round(math.hypot(o1["x"] - o0["x"], o1["y"] - o0["y"]), 4)
res["base_moved"] = abs(res["base_moved_m"] - 0.1) < 0.03
ok &= res["base_moved"]
j2 = json.loads(get("/sensors/proprioception"))["joints"]
post("/command", {"wrist_pitch": j2["wrist_pitch"] + 0.2})
post("/clock/wait", {"seconds": 1.5, "timeoutS": 600})
j3 = json.loads(get("/sensors/proprioception"))["joints"]
res["wrist_pitch_before_after"] = [round(j2["wrist_pitch"], 3), round(j3["wrist_pitch"], 3)]
res["wrist_pitched"] = abs(j3["wrist_pitch"] - j2["wrist_pitch"] - 0.2) < 0.05
ok &= res["wrist_pitched"]
g = json.loads(get("/sensors/proprioception"))["gripper"]
post("/command", {"gripper": "close"})
g1 = json.loads(get("/sensors/proprioception"))["gripper"]
res["gripper_closed_on_nothing"] = {"state": g1["state"], "holding": g1["holding"]}
res["holding_false_on_nothing"] = g1["state"] == "closed" and g1["holding"] is False
ok &= res["holding_false_on_nothing"]
try:
    post("/command", {"torso": 0.1})
    res["unsupported_rejected"] = False
except urllib.error.HTTPError as exc:
    res["unsupported_rejected"] = exc.code == 400
ok &= res["unsupported_rejected"]
res["pass"] = bool(ok)
json.dump(res, open(f"{out}/smoke.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
EOF
