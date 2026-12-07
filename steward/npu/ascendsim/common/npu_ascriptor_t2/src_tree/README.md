# Proxy2Real Ascriptor 白模渲染

从已保存的几何、位姿和相机数据回放 T2 贴图白模。Ascriptor DSL 定义九个计算阶段并生成 AscendC，运行时通过 custom_op 的 ACLNN 接口在 910B3 上执行。算子间直接传递设备缓冲，阶段间的计算在 Ascriptor 或 AscendC kernel 内完成。

| 路径 | 用途 |
|---|---|
| [cli.py](src/proxy2real_render/cli.py) | benchmark 和模式查询、出图、测速和对照 |
| [scene.py](src/proxy2real_render/scene.py) 和 [loaders](src/proxy2real_render/loaders/) | 场景输入、帧和相机数据 |
| [pipeline.py](src/proxy2real_render/pipeline.py) | 创建场景张量、相机合批和提交算子 |
| [ascrip_kernels](src/proxy2real_render/ascrip_kernels/) | 九个计算阶段的 DSL、数值参考和 AscendC 导出 |
| [custom_op](src/proxy2real_render/custom_op/) | ACLNN 接口、算子工程和构建 |
| [runtime](src/proxy2real_render/runtime/) | 设备进程采样和输出对照 |

默认按轨迹元数据顺序渲染所有相机。设备每批最多三路同尺寸相机，达到三路或遇到不同分辨率时按相机顺序另起一批。

| benchmark | 模式 | 场景资产 |
|---|---|---|
| RoboCasa (`robocasa`) | T2 MODE1 | `scene_*.npz` 和 `_texstore` |
| ALOHA Sim (`aloha_sim`) | T2 MODE1 | `texpack_*.npz`，包含逐面材质和纹理表 |
| LIBERO (`libero`) | T2 MODE1 | `<suite>/<task>/texpack_<hash>.npz` |
| LIBERO-Plus (`libero_plus`) | T2 MODE1 | `<suite>/<task>/texpack_<hash>.npz` |
| LIBERO-PRO (`libero_pro`) | T2 MODE1 | `<suite>/<task>/texpack_<hash>.npz` |
| RoboCasa-GR1 (`robocasa_gr1`) | T2 MODE1 | `<suite>/<task>/scene_<hash>.npz` 和 `_texstore` |
| VLABench (`vlabench`) | T2 MODE1 | `texpack_<hash>.npz` |
| MetaWorld (`metaworld`) | T2 MODE1 | `texpack_<hash>.npz` |
| Guava (`guava`) | T2 MODE1 | 归档快照的 `render_input.npz`、元数据和导出的场景包 |
| ManiSkill2 (`maniskill2`) | SAPIEN 2 T2 | 轨迹 `pack.npz`、场景 `texpack.npz`、材质 JSON 和纹理图像 |
| SimplerEnv (`simplerenv`) | SAPIEN 2 T2 | 轨迹 `pack.npz`、场景 `texpack.npz`、材质 JSON 和纹理图像 |
| ManiSkill3 (`maniskill3`) | SAPIEN 3 T2 | 轨迹 `pack.npz`、任务 `template.npz` 和 `template.json` |
| RoboTwin 2.0 (`robotwin`) | T2 RTfast | `robotwin_sample_manifest.json` 和 `robotwin_scene_arrays.npz` |
| CALVIN (`calvin`) | T2 贴图白模 | `bench_pairs-v1` 轨迹、`light_state.npy` 和场景 `texpack.npz` |

## npu-a 环境和构建

使用 Python 3.11 和 CANN 8.5.2 编译已随仓库交付的 AscendC 工程。Python 运行器使用 PyTorch 和 torch-npu 2.10 准备设备张量和管理 stream。以下命令在重构仓库根目录执行。

```bash
runtime_python=<CONDA_ROOT>/envs/ta_sam3/bin/python3.11
assets=<NPU_WORK_ROOT>/shared/proxy2real/npu_benchmarks/source_gpu/data
source /usr/local/Ascend/ascend-toolkit/set_env.sh
runtime_lib="$(dirname "$(dirname "$runtime_python")")/lib"
export LD_LIBRARY_PATH="$runtime_lib:${LD_LIBRARY_PATH:-}:/usr/local/Ascend/driver/lib64"
export PYTHONPATH="$PWD/src"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

mkdir -p "$PWD/out"
build=$(mktemp -d "$PWD/out/ascriptor.XXXXXXXX")
"$runtime_python" -m proxy2real_render.custom_op.build \
  --cann-path /usr/local/Ascend/cann-8.5.2 --output "$build"
vendor="$build/custom_op/vendors/customize"
source "$vendor/bin/set_env.bash"
```

构建入口把 `custom_op` 中的 AscendC 源码复制到 `$build/project` 后编译。Python 安装包也包含该工程，可从安装环境调用相同的构建入口和 `proxy2real-render`。设备运行使用安装后的 ACLNN vendor。

## 渲染、对照与测速

为示例中的 `card` 选择空闲的 910B3 物理卡。每个命令使用新的输出目录。

```bash
card=6
"$runtime_python" -m proxy2real_render.cli list

common=(--benchmark robocasa --mode t2
        --pairs-root "$assets/bench_pairs/robocasa"
        --scenes-root "$assets/torch_render/robocasa/scenes"
        --episode target_atomic/OpenDrawer/episode_000036
        --card "$card" --cache-dir "$PWD/.runtime/cache" --ascriptor-vendor "$vendor"
        --camera robot0_agentview_left --camera robot0_agentview_right --camera robot0_eye_in_hand)

"$runtime_python" -m proxy2real_render.cli render "${common[@]}" \
  --frames 1 --output "$build/render"

"$runtime_python" -m proxy2real_render.cli bench "${common[@]}" \
  --warmup-frames $(seq 1 10) --frames $(seq 11 20) --repeats 1 --output "$build/bench"
```

整步计时从帧准备到所选相机渲染同步结束。出图另计回传和 NPZ 写盘。保存字段中的 `triangle_raw` 是场景内原始三角形编号，`depth_raw_bits` 保存 FP32 深度位。清单记录输入与源码哈希、算子包、图块和着色块大小、实际几何容量及同卡进程检查。

`compare --reference <参考帧目录> --candidate <候选帧目录>` 校验白模 RGB、三角形编号和深度位。候选运行清单声明的任一帧缺失时命令返回错误。归档基准的输入哈希、轨迹和渲染模式用于检查对照口径。

## ALOHA Sim 单帧

使用上节的运行环境、`card` 和 ACLNN vendor。离线样例为 transfer_cube 的 `top` 相机，480×640，帧索引 1。

```bash
run=$(mktemp -d "$PWD/out/aloha.XXXXXXXX")
"$runtime_python" -m proxy2real_render.cli render \
  --benchmark aloha_sim --mode t2 \
  --pairs-root "$assets/bench_pairs/aloha_sim" \
  --scenes-root "$assets/torch_render/aloha_sim/scenes" \
  --episode transfer_cube/transfer_cube/seed_0 --camera top --frames 1 \
  --card "$card" --cache-dir "$PWD/.runtime/cache" --ascriptor-vendor "$vendor" \
  --output "$run/render"
```

该样例的材质包包含逐面颜色，纹理图像数为 0。在 npu-a 的 910B3 上，白模 RGB、三角形编号和原始深度位均与原仓 v23 的同输入 MODE1 输出逐位一致。ALOHA 历史测速的出图模式为 MODE0。


## LIBERO 系列单帧

三者共用 MuJoCo 轨迹加载器和同一套 ACLNN 算子。按 LIBERO T2 的规则做背面剔除，原始 alpha 小于 0.995 的三角形豁免。场景目录保留套件和任务层级，纹理包名使用轨迹元数据的 `pack_info.hash`。

使用上节的运行环境、`card` 和 ACLNN vendor。下面用 `benchmark` 选择一条固定轨迹，渲染 `agentview` 的第 1 帧（256×256）。

```bash
benchmark=libero_plus
shared_pairs=<NPU_WORK_ROOT>/shared/proxy2real/data/bench_pairs
libero_scenes="$PWD/out/libero-family.DsFtSgAB/scenes"

case "$benchmark" in
  libero)
    pairs="$assets/bench_pairs/libero"
    scenes="$assets/torch_render/libero/scenes"
    episode=libero_10/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate/demo_29
    ;;
  libero_plus)
    pairs="$shared_pairs/libero_plus"
    scenes="$libero_scenes/libero_plus"
    episode=libero_goal/put_the_bowl_on_the_plate/add_10
    ;;
  libero_pro)
    pairs="$shared_pairs/libero_pro"
    scenes="$libero_scenes/libero_pro"
    episode=libero_goal_object/put_the_bowl_on_the_plate/init0_demo0
    ;;
esac

run=$(mktemp -d "$PWD/out/libero.XXXXXXXX")
"$runtime_python" -m proxy2real_render.cli render \
  --benchmark "$benchmark" --mode t2 --pairs-root "$pairs" --scenes-root "$scenes" \
  --episode "$episode" --camera agentview --frames 1 \
  --card "$card" --cache-dir "$PWD/.runtime/cache" --ascriptor-vendor "$vendor" \
  --output "$run/render"
```

Plus 和 PRO 的纹理包根据其 BDDL 和模型资产导出，并核对三角形顺序、实体映射及局部顶点。样例及同输入的 v23 MODE1 对照保存在上面的 `out/libero-family.DsFtSgAB`。

物理卡 2 的单帧对照中，三者的三角形编号和 FP32 深度位均逐位一致。PRO 的 RGB 逐位一致，LIBERO 和 Plus 各有一个 RGB 通道值相差 1（0–255）。Plus 的两个新增物体来自 [LIBERO-Plus 官方资产包](https://huggingface.co/datasets/Sylvest/LIBERO-plus/blob/dd2bd61b7d9a6fef1abc52d606e983b41886a149/assets.zip)。


## RoboCasa-GR1、VLABench、MetaWorld 和 Guava 单帧

这些样例使用零背面剔除参数。GR1 使用与 RoboCasa 相同的场景包和纹理库。VLABench 回放保存的四元数分量，MetaWorld 做四元数归一化。Guava 直接读取归档位姿矩阵，快照目录作为 `--episode`，帧索引为 0。

使用上节的运行环境、`card` 和 ACLNN vendor，选择一个 `benchmark`。

```bash
benchmark=vlabench
project=<NPU_WORK_ROOT>/shared/proxy2real
fixture="$project/npu_benchmarks"

case "$benchmark" in
  robocasa_gr1)
    input=(--pairs-root "$project/data/bench_pairs/robocasa_gr1"
           --scenes-root "$PWD/out/mujoco-four.JJm81pHj/scenes/robocasa_gr1"
           --episode gr1_unified/PnPCupToDrawerClose/demo_1 --camera egoview --frames 1)
    ;;
  vlabench)
    scene_data="$assets/torch_render/vlabench"
    input=(--pairs-root "$scene_data/episodes_native" --scenes-root "$scene_data/scenes"
           --episode vlabench/select_fruit/ep_2 --camera right --frames 1)
    ;;
  metaworld)
    scene_data="$assets/torch_render/metaworld"
    input=(--pairs-root "$scene_data/episodes_native" --scenes-root "$scene_data/scenes"
           --episode assembly-v3/assembly-v3/ep_0 --camera corner --frames 1)
    ;;
  guava)
    input=(--pairs-root "$fixture/results" --episode guava_original_export_v2
           --camera frontview --frames 0)
    ;;
esac

run=$(mktemp -d "$PWD/out/mujoco.XXXXXXXX")
"$runtime_python" -m proxy2real_render.cli render --benchmark "$benchmark" --mode t2 "${input[@]}" \
  --card "$card" --cache-dir "$PWD/.runtime/cache" --ascriptor-vendor "$vendor" \
  --output "$run/render"
```

GR1 样例的材质取自示范 XML 指向的模型资产，按归档三角形及实体索引排列。材质恢复记录、样例输出和 v23 MODE1 对照位于 `out/mujoco-four.JJm81pHj`。

npu-a 的 910B3 单帧对照中，四组的三角形编号和 FP32 原始深度位均与同输入的 v23 MODE1 逐位一致。MetaWorld 的白模 RGB 逐位一致，GR1、VLABench 和 Guava 分别有 7、2、3 个 RGB 通道值相差 1（0–255）。省略 VLABench 的 `--camera` 时，四路相机按 3+1 出图，`right` 与单独渲染逐位一致。

## ManiSkill2、SimplerEnv 和 ManiSkill3 单帧

三个 benchmark 共用顶点变换、剔除、裁剪投影、行跨度、分桶和光栅。SAPIEN 的 T2 参考使用背面剔除，按帧读取相机内参，并把相机坐标从 OpenGL 转为 OpenCV。⑦–⑨ 的 SAPIEN 融合算子直接读取⑥的设备三角形编号和深度位。ManiSkill2 和 SimplerEnv 按纹理密度与深度选 mip，在每像素的四个子位置采样漫反射和自发光。ManiSkill3 用 UV 导数选 mip，在像素中心采样反照率。两者均先在线性色彩空间采样，再做显示伽马、面法线光照和 RGB8 量化。

使用构建节的运行环境、空闲物理卡和当前 ACLNN vendor。下面渲染第 1 帧。`--texture-map` 读取 `assets` 对象，其中键是材质 JSON 的原始文件名，值是相对清单的路径。

```bash
benchmark=simplerenv
texture_map=()
case "$benchmark" in
  maniskill2)
    episode=PickCube-v0/PickCube-v0_mp_0000
    camera=base_camera
    ;;
  simplerenv)
    episode=vm/google_robot_pick_coke_can/google_robot_pick_coke_can_vm_003
    camera=overhead_camera
    texture_map=(--texture-map "$(dirname "$assets")/simplerenv_sample_manifest.json")
    ;;
  maniskill3)
    episode=PickCube-v1/PickCube-v1_mp_0000
    camera=base_camera
    ;;
esac

run=$(mktemp -d "$PWD/out/sapien.XXXXXXXX")
"$runtime_python" -m proxy2real_render.cli render --benchmark "$benchmark" --mode t2 \
  --pairs-root "$assets/bench_pairs/$benchmark" --scenes-root "$assets/torch_render/$benchmark/scenes" \
  --episode "$episode" --camera "$camera" --frames 1 "${texture_map[@]}" \
  --card "$card" --cache-dir "$PWD/.runtime/cache" --ascriptor-vendor "$vendor" \
  --output "$run/render"
```

npu-a 的 910B3 物理卡 1 回放上述各一帧，与同输入的原仓 FP32 T2 参考对照。三个样例的前景掩码逐位一致。

| benchmark | 分辨率 | 白模 RGB PSNR | RGB 通道最大差（0–255） | 三角形编号差异像素 | 深度绝对差 P99 |
|---|---|---:|---:|---:|---:|
| ManiSkill2 | 512×512 | 91.77 dB | 1 | 2 | 0.0644 mm |
| SimplerEnv | 512×640 | 86.13 dB | 1 | 0 | 0.000179 mm |
| ManiSkill3 | 512×512 | 68.22 dB | 13 | 0 | 0.00191 mm |

ManiSkill3 的 151 个色差大于 1 的像素落在同一个三角形上。RoboCasa 的左相机第 1 帧在该算子包上与归档 RGB、三角形编号和 FP32 深度位逐位一致。设备清单、输入哈希和对照结果位于 `out/sapien-three.AAS8GV1D`。

## RoboTwin 2.0 单帧

RTfast 读取几何、实体位姿、保存的相机参数和线性 RGB mip 纹理库。默认按 `head`、`lwrist`、`rwrist` 回放。头相机使用归档的近平面和逐面剔除规则，腕部相机使用 0.01 米近平面和自身的背面剔除参数。着色按深度和纹理密度选择单级 mip，使用重复寻址、双线性采样和面法线光照，随后在同一 kernel 内对 2×2 子像素取平均并量化为 RGB8。

用构建节的运行环境、空闲物理卡和当前 ACLNN vendor。将 `--pairs-root` 指向已归档的两份输入文件所在目录，也可以在该根目录下按 `<任务>/<轨迹>/` 存放各自的两份文件。

```bash
robotwin_assets="$(dirname "$assets")"
run=$(mktemp -d "$PWD/out/robotwin.XXXXXXXX")
"$runtime_python" -m proxy2real_render.cli render --benchmark robotwin --mode t2 \
  --pairs-root "$robotwin_assets" --episode lift_pot/lift_pot_expert_0 \
  --camera head --frames 0 --card "$card" --cache-dir "$PWD/.runtime/cache" \
  --ascriptor-vendor "$vendor" --output "$run/render"
```

此样例的白模 RGB 是 240×320。`triangle_raw`、`depth_raw_bits` 和 `depth_native` 保留 480×640 光栅结果。运行清单的 `image_size` 和 `raster_size` 分别记录这两种分辨率。

在 npu-a 的 910B3 物理卡 4 上用上述命令回放 `head` 第 0 帧。与同输入的原仓 NPU RTfast 归档相比，307,200 个采样点的三角形编号和 FP32 原始深度位逐位一致，RGB 有 3 个通道值相差 1（0–255）。出图、输入哈希和对照报告位于 `out/robotwin.wQEEpdMC/final-head`。

## CALVIN 单帧

CALVIN 读取已保存的实体位姿、OpenCV 相机矩阵和逐帧灯色。两路相机均启用背面剔除，并保留各自的远裁剪面。着色沿用原仓 `cv_lib.Scene.render(level=2)` 的贴图规则，在相机空间计算 UV 及其屏幕差分，按纹理尺寸选 mip 并做三线性采样，最后乘实体颜色和面法线光照。

用构建节的运行环境、空闲物理卡和当前 ACLNN vendor。下面渲染开抽屉轨迹的第 0 帧，按归档顺序输出 `static`（200×200）和 `gripper`（84×84）。

```bash
run=$(mktemp -d "$PWD/out/calvin.XXXXXXXX")
"$runtime_python" -m proxy2real_render.cli render --benchmark calvin --mode t2 \
  --pairs-root "$assets/bench_pairs/calvin" --scenes-root "$assets/torch_render/calvin/scenes" \
  --episode task_D_D/open_drawer/ann0034_0235392 --frames 0 --card "$card" \
  --cache-dir "$PWD/.runtime/cache" --ascriptor-vendor "$vendor" --output "$run/render"
```

运行清单记录 `camera_batch_sizes=[1,1]` 和各相机的 `camera_image_sizes`。远平面外的像素保存为黑色白模、背景三角形编号和无穷远深度位。

在 npu-a 的 910B3 物理卡 0 上用安装版 CLI 对照原仓 FP32 T2，同帧两路的前景、三角形编号和原始深度位完全一致，白模 RGB 的最大通道差为 1（0–255）。验证记录位于 `out/calvin.BUo4RBLP/level2-comparison.json`。

[九个计算阶段及 PyTorch reference](src/proxy2real_render/ascrip_kernels/README.md)描述各阶段输入输出。[AscendC 工程和设备接口](src/proxy2real_render/custom_op/README.md)记录构建产物和设备验证。
