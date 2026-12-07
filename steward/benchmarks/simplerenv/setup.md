# SimplerEnv port: setup

| Package | Version |
|---|---|
| Python | 3.10 or 3.11 |
| SimplerEnv | main (https://github.com/simpler-env/SimplerEnv), with ManiSkill2_real2sim `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682` |
| sapien | 2.2.2 (pinned by ManiSkill2_real2sim `requirements.txt`) |
| gymnasium | >=0.28.1,<1.0 |
| transforms3d, numpy, Pillow | any recent |

## Install (x86_64, GPU or CPU)

```sh
git clone https://github.com/simpler-env/SimplerEnv --recurse-submodules
pip install -e SimplerEnv/ManiSkill2_real2sim
pip install -e SimplerEnv
```

(SimplerEnv README, "Installation"; the policy extras are not needed.)

## Vulkan per host type

| Host | Setting |
|---|---|
| NVIDIA GPU | a Vulkan loader (`libvulkan.so.1`, e.g. `libvulkan1` or conda-forge `libvulkan-loader`) and the NVIDIA ICD (`/etc/vulkan/icd.d/nvidia_icd.json` or `/usr/share/vulkan/icd.d/nvidia_icd.json`); leave `VK_ICD_FILENAMES` unset |
| CPU only | Mesa lavapipe (`mesa-vulkan-drivers`); `VK_ICD_FILENAMES=<path>/lvp_icd.<arch>.json`; threads via `LP_NUM_THREADS` |
| NPU host (aarch64) | as CPU only. SAPIEN 2.2.2 has no aarch64 wheel: build it from source. That build has no `sapien.sensor` (stereo depth sensor), which `mani_skill2_real2sim/sensors/depth_camera.py` imports at module top; put `aarch64_compat/` first on `PYTHONPATH` (its `sitecustomize.py` registers a placeholder `sapien.sensor`; the Google Robot does not use that sensor). SimplerEnv's sources stay unchanged |

## Check

```sh
./run_smoke.sh                                       # GPU host
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json ./run_smoke.sh   # CPU-only host
```
