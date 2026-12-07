# SimplerEnv port: connection check per backend

Smoke = `run_smoke.sh` (brain-free): `/identity`, `/sensors`, `/sensors/kinematics` (reference camera
`overhead_camera`), RGB + depth of the official `overhead_camera`, one arm
command (lift -5 cm) through the official end-effector delta action, a base command answered with HTTP 400.
Episode `--key coke_h --idx 0` ("pick coke can"). Each row is one `run_smoke.sh` run; it writes
`smoke.json`, the frame and the port log into its `OUT` directory.

| Backend | Host | Result |
|---|---|---|
| native SAPIEN 2.2.2, Mesa lavapipe | aarch64 CPU (NPU host; SAPIEN 2 built from source, `aarch64_compat/`) | pass |
| native SAPIEN 2.2.2, NVIDIA Vulkan ICD | x86_64 + NVIDIA GPU | pass |
| `npu_tex` | aarch64 NPU host, one NPU | pass |

The `npu_tex` row: the port reports `renderer: npu_tex`, `official_comparable: false`; `overhead_camera`
640x512, depth valid on 100 % of pixels (median 0.824 m); lift 1.0409 -> 1.0071 m, the same as the native rows,
because only the pixels change.

The native rows: `/identity` = `{"robotId": "robot-1", "embodiment": "simplerenv-google-robot"}`; camera
`overhead_camera` 640x512, depth valid on 100 % of pixels (median 0.823 m); lift 1.0409 -> 1.0071 m over 5 control
steps; HTTP 400 for a base command. Images GPU vs aarch64 CPU: mean absolute difference 0.007 grey levels, PSNR
68.8 dB.

The aarch64 run used SimplerEnv's official sources unchanged (every `.py` file of `mani_skill2_real2sim` and
`simpler_env` hash-identical to the x86_64 install).

## Scripted pick at the can's true position (positive control)

`scripted_pick_check.py` drives the port's own `command` / `wait_until` (heading turn, reach, lower, close, lift)
to the can's simulator pose and reads the official success. No Steward, no model, no perception. Native renderer,
official 80-step limit, every step counted. All 19 official `coke_h` episodes:

| Can's range from the pivot | Episodes | Official success | Steps used |
|---|---|---:|---|
| 0.53-0.62 m | 10-17 | 8/8 | 42 of 80 |
| 0.57 m, bearing -22.7 deg | 19 | 0/1 (closed on the can, not lifted) | 44 |
| 0.64-0.65 m | 6-8 | 0/3 (closed on the can, not lifted) | 42 |
| 0.68-0.73 m | 0-5, 9 | 0/7 (fingers did not arrive) | 44-45 |

The successes show that the port's translations are enough to finish an official episode inside the official step
limit, at bearings from -20.6 to +22.7 degrees. The failures are the script's: it only comes straight down, which
does not reach the far rows. Steward's own pick tilts the wrist and succeeded on episodes 0, 2, 4 and 5 (see the
results table in `../README.md`).
