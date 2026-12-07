# Renderer interface used by robocasa_port.py

Selected with `STEWARD_BENCH_RENDERER=npu_tex`, which uses the NPU renderer already in this repository
(`steward/npu`). It is imported only then, so a GPU-only or CPU-only install never needs it. Any class with the
`mujoco.Renderer` subset below works in its place.

## Import

```python
from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer as Renderer
```

## Environment the port builds

RoboCasa's own `create_env(env_name=task, split=split, seed=seed, camera_depths=True)`, with `has_offscreen_renderer=False` and
`use_camera_obs=False` forced into the `robosuite.make` call it makes (no OpenGL context is created; set
`MUJOCO_GL=disable` or leave it unset). Scene sampling, physics and the success check are unchanged.

## Constructor

```python
r = Renderer(model, height=H, width=W)
```

- `model`: the live `mujoco.MjModel` of the episode (`env.sim.model._model`).
- `height`, `width`: ints. The port keeps one renderer per `(width, height)` and reuses it for every frame.

## Per-frame calls (same shape as `mujoco.Renderer`)

```python
r.update_scene(data, camera=camera_name, scene_option=option)
r.disable_depth_rendering(); rgb = r.render()
r.enable_depth_rendering();  depth = r.render()
r.disable_depth_rendering()
```

- `data`: the live `mujoco.MjData` (`env.sim.data._data`), read after each physics step.
- `camera_name`: one of the official cameras of the compiled model, `robot0_agentview_left`,
  `robot0_agentview_right`, `robot0_eye_in_hand`, at `create_env`'s size.
- `option`: a `mujoco.MjvOption` with `geomgroup[0] = 0` (robosuite hides collision geoms the same way).

## Outputs

- `rgb`: `uint8` array `H x W x 3`, first row = top of the image.
- `depth`: float array `H x W`, metres along the optical axis (same convention as `mujoco.Renderer` depth),
  first row = top. The port converts it to uint16 millimetres for `/sensors/rgbd` (0 outside 1..65535 mm), as for
  native depth.
