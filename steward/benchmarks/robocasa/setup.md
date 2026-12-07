# RoboCasa port: setup

## Pinned versions

| Package | Version | Source |
|---|---|---|
| Python | 3.11 | conda-forge |
| robocasa | 1.0.1, commit `a9e152e2eea16d342dac40e4577fb4c68b932854` | https://github.com/robocasa/robocasa |
| robosuite | 1.5.2, commit `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` | https://github.com/ARISE-Initiative/robosuite |
| mujoco | 3.3.1 (robocasa asserts this version) | PyPI |
| numpy | 2.2.5 (robocasa asserts this version) | PyPI |
| Pillow | any recent | PyPI |

Physics is MuJoCo on the CPU on every host type. Only the renderer differs.

## Install (all hosts)

```sh
conda create -c conda-forge -n robocasa python=3.11 -y
conda activate robocasa
git clone https://github.com/ARISE-Initiative/robosuite && git -C robosuite checkout 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
pip install -e robosuite
git clone https://github.com/robocasa/robocasa && git -C robocasa checkout a9e152e2eea16d342dac40e4577fb4c68b932854
pip install -e robocasa
python -m robocasa.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets    # about 10 GB
pip install mujoco==3.3.1 numpy==2.2.5 pillow
```

These are RoboCasa's own installation steps (`docs/introduction/installation.md`) with the commits pinned.
The port needs a Steward checkout for the body profile `steward/embodiments/generated/robocasa-panda-omron.yaml`.
It finds the profile by walking up from `robocasa_port.py`. Set `STEWARD_PROFILE_DIR` if the port lives outside
the Steward tree.

## Renderer per host type

| Host | Setting | Notes |
|---|---|---|
| NVIDIA GPU | `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` | needs the NVIDIA EGL driver (`libEGL_nvidia`); pick the card with `MUJOCO_EGL_DEVICE_ID` or `CUDA_VISIBLE_DEVICES` |
| CPU only (x86_64 or aarch64) | `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` | needs Mesa OSMesa (`libosmesa6` on Debian/Ubuntu, `mesa-libOSMesa` on RHEL); llvmpipe threads via `LP_NUM_THREADS` |
| NPU host (aarch64) | as CPU only | the native renderer runs on the host CPU. `STEWARD_BENCH_RENDERER=npu_tex` with `MUJOCO_GL=disable` renders on the NPU instead (optional package, not official-comparable) |

Both settings run the same MuJoCo renderer; images agree up to driver precision (see `MEASURED.md`).
`STEWARD_BENCH_RENDERER=npu_tex` swaps only the renderer (`RENDERER_INTERFACE.md`); physics and scoring do not
change.

## Check

```sh
MUJOCO_GL=egl ./run_smoke.sh                 # GPU host
MUJOCO_GL=osmesa ./run_smoke.sh              # CPU-only or NPU host
```

The first build of a kitchen compiles the scene and can take a few minutes on a CPU host.
