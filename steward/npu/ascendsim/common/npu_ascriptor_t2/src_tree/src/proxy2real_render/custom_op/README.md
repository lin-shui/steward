# 白模渲染 AscendC 工程

`project` 是可直接用 CANN 编译的 910B3 AscendC 工程，包含 `op_host`、`op_kernel`、CMake、构建脚本和 `manifests` 下的 21 份算子参数清单。`ascriptor_export.json` 记录生成它的 DSL 源码哈希、Ascriptor 版本、目标芯片和编译选项。

`build.py` 在输出目录内编译这份工程，日志写入 `build.log`，vendor 安装到 `custom_op/vendors/customize`。[DSL 导出说明](../ascrip_kernels/README.md)记录工程的更新方法。

| 阶段 | ACLNN 算子 |
|---|---|
| ① 顶点变换 | `RobocasaBatchTransformVertices`、`RoboTwinBatchTransformVertices` |
| ② Chunk 剔除与压紧 | `RobocasaBatchCullChunks`、`RobocasaBatchCompactVisibleChunks` |
| ③ 裁剪、投影与压紧 | `RobocasaBatchClipProjectGroups`、`RobocasaBatchScanSlotBands`、`RobocasaBatchCompactProjectedSlots` |
| ④ 行跨度 | `RobocasaBatchCountSlotBands`、`RobocasaBatchScanSlotBands`、`RobocasaBatchEmitRowSpans` |
| ⑤ 图块分桶 | `RobocasaBatchIndexTileRows`、`RobocasaBatchCountTileSpans`、`RobocasaBatchScanTilePackets`、`RobocasaBatchPackTileSpans` |
| ⑥ 图块光栅 | `RobocasaBatchRasterTilesLinear`、`RoboTwinBatchRasterTilesLinear` |
| ⑦ MODE1 着色属性 | `RobocasaBatchPrepareShading` |
| ⑧⑨ MODE1 LOD 与纹理采样融合 | `RobocasaBatchLodSample` |
| ⑦–⑨ SAPIEN T2 着色、LOD 与采样融合 | `SapienBatchShade` |
| ⑦–⑨ RoboTwin RTfast 着色、LOD、采样与 2×2 平均 | `RoboTwinBatchShade` |
| ⑦–⑨ CALVIN T2 远裁剪、着色、LOD 与采样融合 | `CalvinBatchShade` |
| 状态归约 | `RobocasaBatchCollectFrameStatus` |

`batch.py` 的 `DeviceBatchFrame` 管理各视图的设备缓冲。`aclnn.py` 加载 vendor，并把张量、ACL 描述符和工作区保留到 stream 同步。场景几何、位姿和材质常量共用，中间结果按视图分区。一个批次在同一条 NPU stream 上异步提交，③和④共用扫描算子。MODE1 提交 17 次，SAPIEN T2、RoboTwin RTfast 和 CALVIN T2 各提交 16 次。一个批次内的 ACLNN 调用共用工作区。容量和索引检查在批末读取一次，容量不足时按各视图需求的最大值扩容并重跑。

⑤先把每个 256-entry 块中有有效跨度的 lane 按图块行登记。行目录记录该块各行在 lane 表里的偏移和数量。计数、打包直接共用设备上的这两张表，按命中的块搬入原跨度，遍历该行的 lane。行内顺序与原 entry 顺序一致，一个 entry 最多登记到两行。打包按四包对齐写几何和跨度两段连续数据，图块尾部或容量截断处写有效区间。

`RobocasaBatchLodSample` 在一个 AIV 的 64 像素块内交接两个 mip 的采样参数。LOD 结果保存在 UB，采样检查活动纹理索引并直接写出 RGB8。⑥输出逐行的 int64 深度位和 int32 原三角形编号，MODE1 的⑦使用编号准备着色数据，SAPIEN、RoboTwin 和 CALVIN 的融合算子同时读取深度和编号。RoboTwin 的着色还读取①写入的同场景世界坐标。

## 验证

沿用根目录 README 的环境，从仓库根目录执行。reference 和算子模拟使用开发侧的 Ascriptor 安装。

```bash
export PYTHONPATH="$PWD/src:$PWD/.runtime/ascriptor-8222cd1/site"
"$runtime_python" -m unittest discover -s tests -p test_ascrip_reference.py -v
"$runtime_python" tests/run_a2_batched.py --launcher pipesim --output "$build/pipesim"
"$runtime_python" tests/run_a2_batched.py --launcher aclnn --vendor "$vendor" \
  --cann-path /usr/local/Ascend/cann-8.5.2 --card 6 --output "$build/validation"
```

合成样例检查顶点变换、裁剪投影、独立视图的图块归约与尾块、状态汇总和融合采样。裁剪投影覆盖非零面索引偏移、尾块、近平面裁剪、按视图启用的背面剔除豁免和空视图。图块光栅覆盖跨度的非零起点、等深度编号次序、空视图和非整图块边界。融合采样覆盖本地缓存和从全局内存读取的 mip 表。RoboTwin 样例还验证了世界坐标输出、先取倒数的透视插值、两个 mip、重复寻址、背景以及整行和跨行的 2×2 平均，以及重复材质色和背景块。RoboTwin 透视插值的设备合成测试以 1 ULP 为深度位差上限，三角形编号逐位比较。CALVIN 的合成样例逐位检查远裁剪、V 翻转、跨 mip 插值、实体颜色和尾块写回。

`tests/run_a2_tile_row_index.py` 使用相同的启动器参数验证图块行索引、计数、偏移和 packet，覆盖跨行、空视图、尾块、多列分组和 packet 容量截断。
