# Steward benchmark 适配层

[English](README.md) | 中文

这是一个新增的可选目录，组织方式与 `steward/npu`、`steward/rsi` 相同。里面是 robot port 适配层，让 Steward 可以驱动两个公开的操作类 benchmark：

| Benchmark | 机器人 | 仿真器 | 适配层 |
|---|---|---|---|
| RoboCasa | PandaOmron（移动底盘，Panda 机械臂） | MuJoCo（robosuite） | [`robocasa/`](robocasa/) |
| SimplerEnv | Google 机器人（固定底座，7 自由度机械臂） | SAPIEN 2（ManiSkill2 real2sim） | [`simplerenv/`](simplerenv/) |

每个适配层启动 benchmark 自己的环境，在它上面提供 Steward 的 robot port HTTP 接口（`/identity`、`/sensors`、`/command` 等），并上报 benchmark 自己的成功判定。外部团队让 Steward 连上这个 port 运行，自行判断结果。

## 改了什么，没改什么

- Steward 的技能、感知、规划规则和提示词都不改；Steward 里已有的场景相关规则保持原样。有一个提交让 `steward ego --body` 能加载由 benchmark 机器人自己的模型文件生成的身体（`steward/src/steward/ego`、`embodiments.py`）。本目录新增适配层（robot port）、它们的安装和运行脚本、一个可选的渲染器和数据文件。
- benchmark 的设定取官方值：RoboCasa 用它自己的 `create_env` 和评测划分，SimplerEnv 用官方任务配置。适配层不调场景、种子、控制频率和成功判定。
- 两个 benchmark 机器人按 Steward 原有的方式加为身体：由 benchmark 自己的模型文件生成档案，登记在已有身体旁边，用 `steward ego --body` 选择。没有手填的身体参数。每个适配层的 README 写明它的 port 呈现哪个身体 id。

## 后端支持

两个仿真器的物理都在 CPU 上算。每个适配层有两种渲染器可选：

- native：benchmark 自己的渲染器（RoboCasa 是 MuJoCo，SimplerEnv 是 SAPIEN 2），在 GPU 上运行，或用软件 OpenGL/Vulkan 在 CPU 上运行。这是默认设置，也是可与官方数字比较的设置。
- `npu_tex`：本仓库已有的 NPU 渲染器（`steward/npu`，`steward_npu.renderer_tex`），用 `STEWARD_BENCH_RENDERER=npu_tex` 选择。RoboCasa 原样使用它；SimplerEnv 需要的实时 SAPIEN 2 场景源由本目录补上（`simplerenv/npu_renderer/`），底层是同一个渲染器。它的图像与原生渲染器不同，所以用它得到的结果不与官方原生渲染器的数字比较，单独报告。

“NPU 主机”指整套程序都跑在昇腾（aarch64）主机上；SAM 3 分割在那里跑在 NPU 上。

下表每一格是在该类主机上跑的一次连通检查（`run_smoke.sh`，不用大脑）；数字和证据路径在各适配层的 `MEASURED.md` 里。

| 组件 | GPU 主机，native | CPU 主机，native | NPU 主机，`npu_tex` |
|---|---|---|---|
| RoboCasa | 通过（EGL） | 通过（OSMesa） | 通过 |
| SimplerEnv | 通过（NVIDIA Vulkan） | 通过（Mesa lavapipe） | 通过 |
| SAM 3 分割服务 | 跑在 GPU 上 | 服务不支持（`--device-type` 只接受 `cuda` 或 `npu`） | 跑在 NPU 上 |

CPU 上的软件渲染与 GPU 路径是同一份渲染器代码，但图像会有驱动精度级别的差异：RoboCasa 原生 GPU 对 CPU 的 PSNR 为 37-39 dB，SimplerEnv 为 68.8 dB。`npu_tex` 的图像不打光，与原生图像本来就不同，所以用它取得的分数单独报告。

## 现有 Steward 通过适配层的成绩

Steward 的技能、感知和提示词保持原样，通过这两个适配层在 benchmark 的官方回合上运行。成功与否用 benchmark 自己的判定，由适配层原样上报。大脑是 `deepseek-flash`，低推理强度；没有任何一局被模型调用次数或墙钟上限截停。

Steward 的运行时在模型思考和观察期间不暂停仿真：在 SimplerEnv 上，它发出第一条手臂命令之前，中位数已经原地站了 96 个控制步，超过官方一局的 80 步。因此适配层提供两种计步方式（`SX_STEP_COUNT`、`RC_STEP_COUNT`）：`all` 是官方计法；`motion` 只计机器人被命令运动的步。`motion` 下的结果标记为 `official_comparable: false`，不与已发表的数字比较。

| Benchmark | 渲染器 | 计步 | 局数 | 官方成功 |
|---|---|---|---:|---:|
| SimplerEnv `coke_h` | native | `all`，80 步（官方） | 7 | 0/7 |
| SimplerEnv `coke_h` | native | `motion`，80 步 | 19 | 11/19 |
| SimplerEnv `coke_h` | `npu_tex` | `motion`，80 步 | 8 | 3/8 |
| RoboCasa target50 | native，256x256 | `motion`，官方 horizon | 8 | 0/8 |

局号：SimplerEnv 官方 `coke_h` 的 0-17 和 19（`motion`，native）、0-7（`npu_tex`）、0, 7, 22, 39, 57, 64, 79（`all`）。RoboCasa：`--split target --seed 0`，target50 的 8 个任务：CloseFridge、CloseToasterOvenDoor、OpenCabinet、OpenDrawer、PickPlaceCounterToCabinet、PickPlaceSinkToCounter、TurnOnMicrowave、TurnOnSinkFaucet。

RoboCasa 各局停在哪里（来自日志）：Steward 的 `open` 技能只接受抽屉；它的导航把机器人当作半径约 0.5 m 的圆，而 RoboCasa 开局时机器人离台面比这更近，OpenCabinet 一局连机器人所站的位姿都找不到路径；SAM 3 对不常见的物体名在这些画面上打分偏低（“measuring cup” 在 128x128 下 0.13，256x256 下 0.16）。没有一次抓取成功。

### 对照检查（不用大脑，不用 Steward 的技能）

每个适配层带一个脚本，从仿真器读取目标的真实位置，只通过 port 自己的 `command` 和时钟调用驱动机器人，用官方判定和官方计步打分。它们说明适配层本身能做到什么，与 Steward 无关。

| Benchmark | 脚本 | 局数 | 官方成功 |
|---|---|---:|---:|
| SimplerEnv `coke_h` | `simplerenv/scripted_pick_check.py` | 19 | 8/19（脚本竖直下探够得到的 8 局为 8/8） |
| RoboCasa `TurnOnMicrowave` | `robocasa/scripted_press_check.py` | 6（种子 0-5，4 种布局） | 6/6，第 202 步成功（上限 450） |

## 每个适配层提供的相机

每个适配层原样提供 benchmark 自己的相机，彩色和深度都有。下面每个 benchmark 一个回合，原生渲染器与 `STEWARD_BENCH_RENDERER=npu_tex` 并排：

| Benchmark | 图中的回合 | 官方相机 | 图像尺寸 |
|---|---|---|---|
| RoboCasa | `PickPlaceCounterToCabinet`，split target，seed 0 | `robot0_agentview_left`、`robot0_agentview_right`、`robot0_eye_in_hand` | 128x128 |
| SimplerEnv | pick coke can（`coke_h`），第 0 局 | `overhead_camera` | 640x512 |

![RoboCasa 官方相机，native 与 npu_tex](figures/robocasa_official_cameras_native_vs_npu_tex.png)

![SimplerEnv 官方相机，native 与 npu_tex](figures/simplerenv_official_cameras_native_vs_npu_tex.png)

两种渲染器下每台相机的深度有效像素都是 100 %，逐相机的深度范围相差 1-5 mm。RoboCasa 的两行是同一个回合，录一次后用 port 的 `--replay` 在另一个渲染器上重建。

## 各后端的安装

所有主机共同的步骤：

1. 按 Steward 顶层文档安装 Steward（`steward/`，Python）。
2. 按适配层的 `README.md` 安装 benchmark（benchmark 及其资产的固定版本）。
3. 启动一个 SAM 3 分割服务（见下），并让 Steward 指向它。

### SAM 3 分割服务

Steward 的分割器（`steward/config/segmentation.toml`，`service = "sam3"`）调用 `steward/config/perception-services.toml` 里的 `sam3` 条目。服务代码在本仓库里：`steward/npu/src/steward_npu/perception/sam3_api_srv.py`，说明见 [`steward/npu/README.zh.md`](../npu/README.zh.md)。它需要固定的官方 SAM 3 提交加四个文件的兼容补丁（`steward/npu/dependencies/`），以及本地准备的 `sam3.pt` 权重（不随仓库提供）。

要使用本地服务，启动它，并把 `steward/config/perception-services.toml` 中 `[services.sam3]` 的 `urls` 列表换成它的地址，例如 `urls = ["http://127.0.0.1:18230"]`。这里没有环境变量可用，只能改这个文件。

- GPU 主机：`python -m steward_npu.perception.sam3_api_srv --device-type cuda --devices 0 --ckpt /path/to/sam3.pt --host 127.0.0.1 --port 18230`
- NPU 主机：把 `ASCEND_RT_VISIBLE_DEVICES` 设为要用的卡，然后运行
  `python -m steward_npu.perception.sam3_api_srv --device-type npu --devices 0 --ckpt /path/to/sam3.pt --host 127.0.0.1 --port 18230`
  （可选的 NPU 参数见 `steward/npu/README.zh.md`）。需要与主机匹配的 CANN、`torch` 和 `torch_npu`。
- CPU 主机：服务没有 CPU 设备类型。在网络可达的 GPU 或 NPU 主机上运行服务，或使用 `perception-services.toml` 里已列出的远程服务。

### 各主机的渲染设置

| 主机 | RoboCasa（MuJoCo） | SimplerEnv（SAPIEN 2） |
|---|---|---|
| GPU | `MUJOCO_GL=egl` | NVIDIA Vulkan 驱动 |
| CPU | `MUJOCO_GL=osmesa`（软件 OpenGL） | Mesa lavapipe（软件 Vulkan） |
| NPU 主机 | 同 CPU，或在 NPU 上用 `STEWARD_BENCH_RENDERER=npu_tex` | 同 CPU，或在 NPU 上用 `STEWARD_BENCH_RENDERER=npu_tex` |

每个适配层读取的具体变量列在它自己的 README 里。

## 接入别的渲染器

每个适配层通过一个开关 `STEWARD_BENCH_RENDERER` 渲染相机图像：

- 不设置：benchmark 的原生渲染器；
- `npu_tex`：本仓库的 NPU 渲染器；
- `module:factory`：任何其他渲染器。适配层导入 `module`，调用 `factory(port)`，然后向返回的对象请求 `render(camera_name, width, height) -> (rgb, depth)`：RGB 为 `uint8` 的 `H x W x 3`，深度为 `float` 的 `H x W`，单位米、沿光轴，首行在上，相机名、内参和分辨率与原生相机相同。每个适配层传入的具体对象列在它的 `RENDERER_INTERFACE.md` 里。

接入的渲染器会改变 Steward 看到的图像；用它得到的结果请与原生渲染器的结果分开报告。
