"""910C adapter for the provisioned, network-isolated LIBERO episode driver."""

import argparse
import hashlib
import json
import os
import socket
from contextlib import ExitStack
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("stage")
p.add_argument("task", type=int)
p.add_argument("init", type=int)
p.add_argument("device", type=int, choices=(4, 5))
p.add_argument("code")
a = p.parse_args()
d = Path(os.environ["STEWARD_RSI_LOCAL_WORKER"]).resolve(strict=True)
if (
    not a.stage.startswith("spatial-")
    or not a.code.startswith("snapshot-")
    or any(Path(value).name != value for value in (a.stage, a.code))
):
    p.error("Invalid worker directory")
old = d.parent / "config"
st = d / a.code / "steward"
out = d / a.stage / f"t{a.task}-i{a.init}"
out.mkdir(parents=True, exist_ok=False)
py = sys.executable
with ExitStack() as stack:
    socks = [stack.enter_context(socket.socket()) for _ in range(3)]
    for sock in socks:
        sock.bind(("127.0.0.1", 0))
    port, api, proxy = [str(s.getsockname()[1]) for s in socks]
env = dict(
    os.environ,
    PATH=str(d.parent / "runtime/node/bin") + ":" + os.environ["PATH"],
    NPU_DEVICE=str((4, 6)[a.device - 4]),
    STEWARD_TREE=str(d.parent / "ports"),
    LB_IMG="128",
    ALL_USAGE_LOG=str(out / "api-status.jsonl"),
)
args = [
    py,
    str(d / "driver/episode_driver_netns_v2.py"),
    "--out",
    str(out),
    "--port",
    port,
    "--api-port",
    api,
    "--proxy-port",
    proxy,
    "--steward-code",
    str(st),
    "--steward-venv",
    str(d.parent / "runtime"),
    "--dsh-home",
    str(old / "profile"),
    "--root-template",
    str(old / "root"),
    "--proxy-script",
    str(old / "official_proxy.py"),
    "--proxy-python",
    py,
    "--ffmpeg",
    str(d.parent / "bin/ffmpeg-linux-aarch64-v9.0.2"),
    "--scenario",
    f"libero:libero_spatial:{a.task}:{a.init}",
    "--body",
    "libero-mounted-panda",
    "--agent-runtime-root",
    "/var/opt/stw_agent_rt/910c-libero",
    "--agent-uid",
    "-1",
    "--agent-jail",
    os.environ.get("STEWARD_RSI_JAIL_PREFIX", "/home/pr67-rsi-jail-") + str(a.device),
    "--agent-hide",
    "/root",
    "--agent-netns",
    "--seg-base",
    str(old / "segmentation.toml"),
    "--ego-exe",
    py + " " + str(Path(__file__).resolve().with_name("observed_ego.py")),
    "--ego-env",
    "RSI_EGO_BOOT=" + str(old / "ego.py"),
    "--ego-env",
    "RSI_RECEIPT=" + str(out / "loaded.json"),
    "--ego-env",
    "PYTHONPYCACHEPREFIX=" + str(out / "pycache"),
    "--ego-env",
    "STEWARD_LOCAL_PERCEPTION=" + str(old / f"perception{a.device - 4}.toml"),
    "--ego-env",
    "STEWARD_EGO_ENGINE=universal",
    "--ego-env",
    f"STEWARD_VLM_BASE_URL=http://127.0.0.1:{proxy}/v1",
    "--max-calls",
    "24",
    "--wall",
    "86400",
    "--effort",
    "high",
    "--",
    str(d.parent / "run.sh"),
    "port",
    "--suite",
    "libero_spatial",
    "--task-id",
    str(a.task),
    "--init",
    str(a.init),
    "--port",
    port,
    "--out",
    str(out),
]
(out / "source.json").write_text(
    json.dumps(
        {
            k: hashlib.sha256((st / "src/steward/ego" / k).read_bytes()).hexdigest()
            for k in ("universal_runtime.py", "vlm_grounder.py")
        }
    )
)
with (out / "launch.log").open("w") as log:
    sys.exit(subprocess.run(args, check=False, env=env, stdout=log, stderr=subprocess.STDOUT).returncode)
