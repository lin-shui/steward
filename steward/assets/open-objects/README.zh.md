# 开源厨房物体

[English](README.md) | 中文

来自 LIBERO 和 RoboCasa 的高精度厨房物体，保持源 MJCF 布局：带贴图的视觉网格和源碰撞分解。[import.sh](import.sh) 通过 `steward import-mjcf` 把下表十个物体导入数据根；在 `steward/` 下先运行 `build-kitchen`，再运行 `sh assets/open-objects/import.sh var/steward`。导入会复制文件，之后资产库不再依赖本目录。

| 资产名 | 源目录 | 类别 | 碰撞 |
|---|---|---|---|
| `libero-white-bowl` | `libero/stable_scanned_objects/white_bowl` | bowl | 36 个盒子 |
| `libero-akita-black-bowl` | `libero/stable_scanned_objects/akita_black_bowl` | bowl | 40 个盒子 |
| `libero-plate` | `libero/stable_scanned_objects/plate` | plate | 10 个盒子 |
| `libero-porcelain-mug` | `libero/turbosquid_objects/porcelain_mug` | mug | 22 个盒子 |
| `libero-wooden-tray` | `libero/turbosquid_objects/wooden_tray` | tray | 15 个盒子 |
| `robocasa-kettle` | `robocasa/lightwheel/kettle/Kettle003` | kettle | 18 个网格 |
| `robocasa-pot` | `robocasa/lightwheel/pot/Pot064` | pot | 40 个网格 |
| `robocasa-tray` | `robocasa/lightwheel/tray/Tray002` | tray | 28 个网格 |
| `robocasa-tupperware` | `robocasa/lightwheel/tupperware/Tupperware027` | box | 26 个网格 |
| `robocasa-basket` | `robocasa/lightwheel/basket/Basket026` | basket | 29 个网格 |

质量和可供性在 [import.sh](import.sh) 中设定，是估计值，不是源数据。

`robocasa/archives/` 保存完整的 RoboCasa 物体压缩包（`lightwheel.zip`、`sketchfab.zip`、`objaverse.zip`，约 2.3 GB，1200 多个物体）。它们被 git 忽略；`python scripts/download_open_assets.py --skip-libero` 经 `HF_ENDPOINT`（默认 `https://hf-mirror.com`）重新下载，加 `--extract-robocasa` 会解压到 `robocasa/<压缩包名>/`。其他物体用 `import-mjcf` 导入各自的 `model.xml`。部分物体使用导入器拒绝的特性，例如欧拉角朝向或关节。

## 许可

所有文件均为 CC BY 4.0。再分发或派生资产时须保留以下署名：

- LIBERO 资产：[lerobot/libero-assets](https://huggingface.co/datasets/lerobot/libero-assets)，来自 LIBERO（Liu et al., 2023），包括 Google Scanned Objects 和 TurboSquid 模型。
- RoboCasa 资产：[RoboCasa](https://robocasa.ai)（Nasiriany et al., 2024），从镜像 [jianzhang96/robocasa-assets](https://huggingface.co/datasets/jianzhang96/robocasa-assets) 下载。
