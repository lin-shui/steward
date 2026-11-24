# 装配线现状：已验证的、未验证的、下一步

这份记录写给之后接手的人（也是给我自己）：哪些能力有实测数字支撑、哪些还只是"跑过但没通过"、
以及 ForceHarness 那份工作把哪些问题回答掉了。

## 1. 已经验证并有测试锁定的能力

| 能力 | 关键数字 | 证据 |
|---|---|---|
| 夹具路线整机装配 | 4/4 螺丝 engaged，目标 2/2，机翼 `[0.020, 0.006, 0.040]`，起落架 `[0.002, 0.002, 0.000]` | `scripts/arm_airplane.py`，`var/forceharness/arm/arm-assembly.json`（含 22 秒录像） |
| 机翼手臂上料（抓取→对孔→引导插入） | 插入后距孔口 1.71 / 1.80 mm，轴对齐 1.00（**插入本身**） | `tests/test_force_harness.py` 中的引导插入测试 |
| 机翼两颗螺丝啮合 | 在提交 `da5c1ad25e` 的实跑中为 2/2；**当前代码未复现**（两次静默运行均 0/2，见 §4.2） | `git show da5c1ad25e` |
| 引导式插入不推动自由零件 | 起落架位移 0.0 mm，螺丝落点 2.1 mm | `test_a_guided_screw_insertion_does_not_push_a_free_part` |
| SAM 3.1 真分割感知 | 机翼定位 11.5 mm（σ 15 mm），42k 像素，score 0.93 | `force/perceive_sam.py`，`test_sam_locates_the_wing_from_one_rgbd_frame` |
| 底盘导航 | 里程计闭环，6 s 内到位（2 s 会差 1.3 cm） | `test_the_base_drives_so_the_arm_works_ahead_of_the_torso` |
| 单臂姿态规划 | FK 落点 4.5 mm（修掉 `ik.fk` 写模型状态的 bug 后） | `test_the_planner_finds_a_posture_that_lands_near_the_target` |
| 双臂共享底盘规划 | 底盘 (0.34, 0.36)，R 2.9 mm / L 3.5 mm（IK 层） | `test_one_base_pose_serves_both_arms_at_their_own_work_points` |
| 净空测量 | 手在上方 1.20 m 时手指距机翼 243 mm，1.08 m 时 141 mm，0.96 m 时 24 mm | `force/clearance.py`，`test_a_low_path_passes_closer_to_the_parts_than_a_high_one` |
| 关节力矩反解法兰力 | 压 1.27 N 时估计 1.14 N（10%），静止 0.00 N | `force/sensing.JointWrenchSource`，`test_joint_torques_give_the_flange_wrench_without_a_wrist_sensor` |
| 力源抽象 | 接触力 / 腕部 FT / 停滞三种后端，press 结果标注 `force_source` | `test_a_press_without_force_sensing_stops_on_a_positional_stall` |
| 事件检测 + 守卫循环（ForceHarness 移植） | 见 §3；循环与检测器已入库，接触注册尚未在这台臂上跑通 | `force/events.py`，`force/guard.py` |

## 2. 未通过的部分（有具体测量）

### 2.1 起落架对刀段（手臂全程供料）

```
STEP insert screw-2 ok
STEP drive  screw-2 stopped: check
```
- `put_bit_on` 报告 `disturbed`：接近段把已坐好的螺丝推走 >10 mm；
- 三段式路径（抬升/横移/下降）每段落点 9–11 mm、净空 67/58/7.6 mm；
- 最后 7.6 mm 的净空对一根 2 cm 高的螺丝来说等于"擦到"。

### 2.2 为什么几何规划救不了这一段

- 换底盘会把整条手臂连同工具平移：一次实测把螺丝撞飞 15 cm；
- 底盘移动后精度从 9.46 mm 掉到 47 mm；
- 净空阈值是常数（3 cm），和物体尺寸无关，判定不物理。

## 3. ForceHarness 给出的答案（已读、已部分移植）

它的做法（`forceharness/primitives/library.py` 头部）：

> 每个原语只把**目标位姿**推进一点点；后端收到 `dpos = p* − p`，阻抗控制器当弹簧用，
> **F ≈ K(p* − p)**；lead `|p* − p|` 被 clamp（接触 6 mm / 守卫 12 mm / 自由 30 mm），
> **这就在构造上限制了任何原语能建立的最大力**。

由此得到的原语：`move_until_contact`（柔顺下降、接触即停）、`search`（按压+螺旋，检测下沉）、
`insert`（切向软、法向硬，自定心）、`push`（导纳保持力）、`screw`（先压再边转边压、目标跟螺纹）、
`lift`（带负载去皮 `carry_bias`）。

已移植：`force/events.py`（contact/stall/slip/resistance_drop/force_cap）、`force/guard.py`
（lead 累积、事件终止、提前停止时把目标拉回 10% 解除弹簧）。

**已对齐并验证**：`move_until_contact` 在机身上报告 `contact`（行程 4–15 cm，峰值 2.7–7.5 N），
测试锁定；命令改为从起始位姿累积（软关节下手臂低于指令，跟随即永远压不出力）。
`search` 的"下沉"判定改为只在探到表面之后生效。

## 4.0 无夹具整机的结果：未完成

**没有"无夹具整机"的录像。** 现有录像 `var/forceharness/arm/assembly.mp4` 是**夹具供料**版本
（4/4 螺丝、目标 2/2），螺丝与改锥由夹具送入。

最近一次单点测试（机翼螺丝，全手臂）已经做到：

| 项 | 值 |
|---|---|
| 刀尖落点 | **13.66 mm**（门控 15 mm）✅ |
| 摆正后刀尖到帽 | **5.7 mm** ✅ |
| 刀尖轴向下对齐 | **0.999** ✅ |
| 螺丝位置 | **被扫飞 1.05 m** ❌ |

也就是说：**刀尖能到位、姿态能摆正，但接近过程中把已坐好的螺丝扫飞了**。原因是工具刀尖悬在夹持点
下方 7.7 cm，而机翼上方可用的垂直空间只有几厘米——刀尖只能在零件高度附近横移。

## 4.2 当前代码的实跑结果（诚实记录）

`arm_airplane_handfed.py` 在当前树上跑两次（无录像、无任何录制回调）：

| 运行 | 机翼螺丝 | 起落架螺丝 | 目标 |
|---|---|---|---|
| 静默 A | **0/2** | 0/2 | 1/2 |
| 静默 B | **0/2** | 0/2 | 1/2 |
| 带录像（3 次） | 0/2 | 0/2 | 1/2 |

而带录像和不带录像结果一致，说明**不是录制导致的**：当前的对刀段（守卫 `move_until_contact` +
`hold`/`search`）在整机里还没有把螺丝啮合上。`da5c1ad25e` 那次 2/2 是旧的对刀实现（`put_bit_on` +
`put_tool_on`），已被本轮的 ForceHarness 移植替换。

结论：**当前树没有"机翼 2/2 啮合"的行为**；它曾经有过，回退到 `da5c1ad25e` 可以复现。

## 4. 下一步（按优先级）

1. **改工具几何**（首选）：把螺丝刀夹到靠近刀头处（`slide_in_hand` 实测把悬垂从 77 mm 降到
   43 mm），或对刀段换短探针——这直接消除"手腕转动把刀尖带走 2–3 cm"；
2. 移植 `push` 与 `screw`，把对刀段改成 `move_until_contact` → `screw`；
3. 修 `put_bit_on` 每段的 IK 兜底（本轮已加 `unreachable` 分支与 `Step` 的异常记录）；
4. 若成功，把默认脚本切到手臂供料，夹具只保留翻面。

## 4.1 对刀段的最终测量

| 指标 | 最好结果 | 门控 |
|---|---|---|
| 夹持点落点（三段式） | 9–11 mm | — |
| 刀尖到帽（刀尖空间修正后） | **16.3 mm** | ≤15 mm |
| 差 | 1.3 mm | — |

再提高修正增益会振荡（实测 18.4 mm 并把手臂甩到 545 mm 外），所以停在 16.3 mm 是可复现的最好值。

## 5. 已知的物理约束（不是软件问题）

- 工具长 17 cm，刀尖悬在夹持点下方；手臂在该工位的可达高度下限约 0.95 m；
- 底盘移动会整体平移手臂与工具，任何"移动中带工具"的动作都要在净空高度做；
- 该臂没有腕部力矩传感器，但关节力矩反解可用（10% 量级），足够做接触检测。

## 6. 复现命令

```bash
cd steward/steward
PYTHONPATH=src .venv/bin/python scripts/arm_airplane.py --out var/forceharness/arm --video
PYTHONPATH=src .venv/bin/python scripts/arm_airplane_handfed.py --out var/forceharness/arm-handfed
.venv/bin/python -m pytest tests/test_force_harness.py -q
```
