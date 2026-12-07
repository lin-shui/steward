# RoboCasa port: connection check per backend

Smoke = `run_smoke.sh` (brain-free): `/identity`, `/sensors`, `/sensors/kinematics` (reference camera
`robot0_agentview_left`, views = the three official cameras), RGB + depth of each official camera, one arm command
(lift +5 cm), one wrist pitch (0.2 rad) and one base command (+10 cm forward) through the official 12-D action,
a gripper close on nothing (`holding` false), an untranslatable command (`torso`) answered with HTTP 400. Episode `PickPlaceCounterToCabinet` (target50, atomic_seen),
`--split target --seed 0`. Each row is one `run_smoke.sh` run; it writes `smoke.json`, the frames and the
port log into its `OUT` directory.

| Backend | Host | Result |
|---|---|---|
| native MuJoCo, OSMesa | aarch64 CPU (NPU host) | pass |
| native MuJoCo, EGL | x86_64 + NVIDIA GPU | pass |
| `npu_tex` | aarch64 NPU host, one NPU | pass |

All rows: `/identity` = `{"robotId": "robot-1", "embodiment": "robocasa-panda-omron"}`; cameras
`robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand`, 128x128, depth valid on 100 % of pixels
(median 1.09 / 1.17 / 0.50 m on all three backends); lift 1.2933 -> 1.3416 m; base moved 0.1004 m. The wrist
pitch, `holding` and `torso` checks were added later and run on the aarch64 CPU row only: pitch -0.001 -> 0.2 rad,
`holding` false after closing on nothing, HTTP 400 for `torso`.

Native images, GPU (EGL) vs aarch64 CPU (OSMesa): mean absolute difference 1.4 / 1.5 / 2.5 grey levels, PSNR
37.9 / 38.7 / 37.0 dB (left / right / eye-in-hand). `npu_tex` images are unlit and differ from native ones by
design.

## Same seed, different scene; `--replay`

`create_env("PickPlaceCounterToSink", split="target", seed=0)`, then `reset()`; mug position y, six processes per
host and variant (`PYTHONHASHSEED` 1..6):

| Host | `counter.py` | mug y (m) |
|---|---|---|
| aarch64 | installed | -2.7655 (4), -1.5069 (2) |
| x86_64 | installed | -2.7655 (4), -1.5069 (2) |
| aarch64 | copy with `list(dict.fromkeys(valid_geoms))` at line 813 | -2.7655 (6) |
| x86_64 | same copy | -2.7655 (6) |

Layout and style (9, 9) and the base pose are the same in every run. The patched file was loaded in place of the
installed module from a separate directory; the installed RoboCasa was not changed.

`--replay`: the episode recorded by a port run on aarch64 (mug y -1.5069) was replayed on x86_64 (CPU). The replayed
initial state (`state0.npy`, 242 values) is byte-identical to the recorded one; object and base positions match
exactly (mug, two distractors, `mobilebase0_base`). A fresh `seed 0` run on the same x86_64 host placed the mug at
y -2.7655. Smoke on the replayed episode: pass.

## Scripted press (positive control)

`scripted_press_check.py`, native renderer (OSMesa, aarch64 CPU), `TurnOnMicrowave`, `--split target`, official step
count (`RC_STEP_COUNT=all`), wrist pitch 1.4 rad. The base slides sideways until the arm's plane passes through the
start button, the tool goes to the button's height 0.12 m in front of it, pushes, retracts.

| Seed | Layout | Base side shift (m) | Button height (m) | State on at step | Official success at step |
|---:|---:|---:|---:|---:|---:|
| 0 | 9 | -0.284 | 1.533 | 195 | 202 |
| 1 | 5 | -0.292 | 1.496 | 195 | 202 |
| 2 | 9 | -0.294 | 1.533 | 195 | 202 |
| 3 | 9 | -0.416 | 1.533 | 195 | 202 |
| 4 | 8 | -0.349 | 1.511 | 195 | 202 |
| 5 | 7 | -0.263 | 1.533 | 195 | 202 |

6/6 official successes; horizon 450 steps. The step numbers are equal because the script waits fixed times. After
the base move the arm's plane was within 1 mm of the button in every episode.

The tool has to arrive at speed: with the tool pointing down (pitch 0) it stops 0.059 m short of the button, and
advancing in 1 cm commands at pitch 1.4 the hand comes to rest on the door handle 0.011 m short; neither switches
the official state.
