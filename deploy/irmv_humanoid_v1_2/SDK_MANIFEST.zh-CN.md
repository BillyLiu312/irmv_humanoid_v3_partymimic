# IRMV PartyMimic 策略与 SDK 对齐 manifest

本文件针对 `v1_2_rubber_hands_s0_20261208/last.pt` 的第 12,000 次迭代，以及同目录已经导出的 `deploy/irmv_wbc.onnx`。本体为 25 主动关节、固定颈部、IRMV v1.2 连接件与对应 G1 固定橡胶手（不含 G1 腕支架），四个踝关节 Kd=1。配置以本次运行的 `inputs/resolved_parameters.json` 和 `inputs/asset_snapshot/` 为准。

机器可读版本：`irmv_wbc.sdk_manifest.json`。原部署配置：`irmv_wbc.yaml`。原数值样例：`irmv_wbc.check.npz`。本次离线核验：`irmv_wbc.sdk_verification.json`。

## ONNX 输入输出

策略 50 Hz，每 20 ms 推理一次。四个输入全部是 **float32 一维张量，无 batch 维**，按时间帧优先的 C 顺序展平。策略无循环隐藏状态；历史由 SDK 缓存。

| 方向 | 张量名 | 实际形状 | 展开后的含义 |
|---|---|---|---|
| 输入 | `proprio` | `[810]` | `[10,81]` 状态历史 |
| 输入 | `root_quat_hist` | `[80]` | `[10,8]` 实机与参考根部四元数历史 |
| 输入 | `ref_joint_pos` | `[300]` | `[12,25]` 当前 f 到 f+11 的参考关节角 |
| 输入 | `ref_root` | `[84]` | `[12,7]` 当前 f 到 f+11 的参考根部位置和四元数 |
| 输出 | `action` | `[25]` | 全量关节动作，转为目标角度后交给位置 PD |

`proprio` 每帧按下列顺序拼接，切片均为 Python 半开区间；然后按最旧到最新拼接 10 帧，即 t-180 ms 到 t。所有关节量按后文同一 25 关节顺序。

| 每帧切片 | 长度 | 含义 | 单位/约定 |
|---|---|---|---|
| `[0:25]` | 25 | `q_policy-q0` | rad；先完成 SDK 方向、单位、零点转换，再减 q0 |
| `[25:50]` | 25 | `qdot_policy` | rad/s，原始物理量 |
| `[50:53]` | 3 | `omega_base` | rad/s，`base_link` 坐标系 |
| `[53:56]` | 3 | `R_world_from_base.T @ [0,0,-1]` | 无量纲单位重力方向，直立为 `[0,0,-1]` |
| `[56:81]` | 25 | 上一策略步的完整 `action` | 原始动作单位，含参考分支 |

不向 ONNX 输入欧拉角、真实根部位置、真实根部线速度、足底接触或图像。参考根部轨迹仍然必须提供。四元数均为 **wxyz**，表示 body 到 world 的旋转；输入必须是有效单位四元数。姿态与陀螺仪必须对应骨盆 `base_link`。胸部 `torso_link` 与骨盆之间有活动腰关节，胸部 IMU 需要结合腰关节状态和安装变换恢复骨盆姿态及角速度。

`root_quat_hist[h] = [q_robot_motion_frame(h), q_reference(h)]`，两者各 4 维。这两个四元数与 `proprio[h]` 必须对应同一历史时刻；不能把当前参考姿态回填到所有历史槽。开始动作时固定一个 yaw 对齐变换 `A=Rz(yaw(R_ref_start)-yaw(R_robot_start))`，之后始终使用 `R_robot_motion=A@R_robot_sdk`，直到重置；每帧重新对齐会消除策略需要看到的 heading 误差。单位重力在 yaw 对齐前后相同。

## 动作参考与时间索引

这份控制器是参考动作条件化全身跟踪策略。上层需提供 IRMV 25 关节参考角和 `base_link` 参考轨迹；它的输入中没有速度遥控指令。

每次推理以当前参考帧为 f，传入连续 12 帧 `f,f+1,...,f+11`，均为 50 Hz：最后一帧在当前之后 220 ms。图内实际构建目标的帧为 `f+1,...,f+10`，覆盖未来 20 到 200 ms；额外两侧帧用于计算参考关节速度、根部线速度和角速度的中心差分。

`ref_joint_pos` 是绝对参考关节角（rad），不减 q0。`ref_root` 每帧为 `[x,y,z,qw,qx,qy,qz]`，单位 m，位于动作自身的 world 坐标系。位置和关节重采样采用线性插值，四元数采用 SLERP。

已有 YAML 的 `future_steps: [-1,0,...,10]` 来自 sim2real 调度器约定：调度器的 step 0 是下一次动作应到达的 f+1，所以 step -1 才是当前 f。SDK 直接组装 ONNX 输入时使用 f..f+11，不能把 YAML 的 -1 当成必须多取一帧过去历史。

现有导出器在片尾越界时重复最后一帧。训练 MotionLib 的端点速度使用单边差分，导出图始终对窗口做中心差分；已有训练/导出几何一致性检查排除了片尾窗口，因此未证明末尾窗口与训练特征完全相同。SDK 应明确动作结束和衔接行为，不能把窗口直接跨到下一段动作。

## 输出、位置 PD 与参考分支

```text
q_target = q0 + action_scale * action
```

输出本身不具有 rad 或 Nm 的物理单位；`action_scale` 单位是 rad/action。第 i 个输出对应第 i 个关节，不含颈部或手指通道。图中没有对最终 action 施加 tanh 或 [-1,1] 裁剪。

本次训练 `pi_ref_skip=true`，图内已经执行：

```text
action = (q_ref[f+1]-q0)/action_scale + decoder_correction
q_target = q_ref[f+1] + action_scale*decoder_correction
```

SDK 在图外只执行第一条 `q0+scale*action`。不能再次加参考角；上一动作历史也必须保存完整 action，不能仅保存神经网络修正量或 rad 目标角。图内已经含训练 RunningNorm，SDK 应输入未标准化的物理量，不另外乘关节速度 0.1、陀螺仪 0.25 或再做均值方差标准化。目标特征中的 `0.1*qdot_ref` 由图内处理。

训练执行器是关节位置 PD，期望速度为 0，没有独立参考速度或力矩前馈：

```text
tau = clip(Kp*(q_target-q)-Kd*qdot, -effort_limit, effort_limit)
```

训练配置中每关节 effort=50 Nm，名义 velocity=30 rad/s；这些是本次仿真配置，不能当成已验证的实机额定值。Kp 单位 Nm/rad，Kd 单位 Nm*s/rad。需要映射到 SDK 的关节侧单位与增益定义。训练仿真 200 Hz（4 个 5 ms 子步），策略 50 Hz；实机底层 PD 频率取决于 SDK，本次没有该参数。训练随机命令延迟为 1 到 4 个物理子步（5 到 20 ms），SDK 不需要主动注入这种随机延迟。

## 关节顺序和控制参数

| index | policy joint | q0 (rad) | scale (rad/action) | Kp | Kd |
|---|---|---:|---:|---:|---:|
| 0 | `torso_yaw` | 0 | 0.178571429 | 70 | 2 |
| 1 | `left_shoulder_pitch` | 0 | 0.5 | 25 | 1 |
| 2 | `left_shoulder_roll` | 0 | 0.5 | 25 | 1 |
| 3 | `left_shoulder_yaw` | 0 | 0.5 | 25 | 1 |
| 4 | `left_elbow` | 0 | 0.5 | 25 | 1 |
| 5 | `left_forearm_yaw` | 0 | 0.5 | 25 | 1 |
| 6 | `left_forearm_pitch` | 0 | 0.5 | 25 | 1 |
| 7 | `right_shoulder_pitch` | 0 | 0.5 | 25 | 1 |
| 8 | `right_shoulder_roll` | 0 | 0.5 | 25 | 1 |
| 9 | `right_shoulder_yaw` | 0 | 0.5 | 25 | 1 |
| 10 | `right_elbow` | 0 | 0.5 | 25 | 1 |
| 11 | `right_forearm_yaw` | 0 | 0.5 | 25 | 1 |
| 12 | `right_forearm_pitch` | 0 | 0.5 | 25 | 1 |
| 13 | `left_hip_pitch` | -0.3 | 0.15625 | 80 | 3 |
| 14 | `left_hip_roll` | 0 | 0.15625 | 80 | 3 |
| 15 | `left_hip_yaw` | 0 | 0.178571429 | 70 | 2 |
| 16 | `left_knee` | 0.6 | 0.178571429 | 70 | 0.5 |
| 17 | `left_ankle_pitch` | -0.3 | 0.3125 | 40 | 1 |
| 18 | `left_ankle_roll` | 0 | 0.3125 | 40 | 1 |
| 19 | `right_hip_pitch` | -0.3 | 0.15625 | 80 | 3 |
| 20 | `right_hip_roll` | 0 | 0.15625 | 80 | 3 |
| 21 | `right_hip_yaw` | 0 | 0.178571429 | 70 | 2 |
| 22 | `right_knee` | 0.6 | 0.178571429 | 70 | 0.5 |
| 23 | `right_ankle_pitch` | -0.3 | 0.3125 | 40 | 1 |
| 24 | `right_ankle_roll` | 0 | 0.3125 | 40 | 1 |

`neck_yaw=0`、`neck_pitch=0` 在训练模型中固定。IRMV 连接件与 G1 橡胶手构成刚性末端。各关节轴、父子连杆、限位及 URDF 安装变换收录在 JSON manifest，来自本次 `inputs/asset_snapshot/urdf/irmv_humanoid_train.urdf`；轴向是对应关节坐标系中的向量，不代表 SDK 电机正方向。

## SDK 状态与命令闭环

初始化时，将当前实测状态构成的 proprio 帧重复 10 次，prev_action 全零；将当前对齐后的实机/参考根部四元数对重复 10 次。之后每 20 ms 获取同步的关节与根部状态、加入两组历史、取当前参考窗口、执行一次推理、转换目标角并发出位置 PD 命令；保存完整 action，在下一个策略步使用。参考 f 每策略步前进一帧。重置动作时同步重置两组历史和 yaw 对齐。

SDK 标定采用（假定 SDK 角度已转换成 rad）：

```text
q_policy = sign * (q_sdk-zero_sdk)
qdot_policy = sign * qdot_sdk
q_sdk_target = zero_sdk + sign * q_target
```

`sign` 为 +1 或 -1，但具体值尚未知。电机 ID、排列、编码器零位、方向、单位、减速比、IMU 安装位姿、PD 接口定义和实测延迟尚未提供，JSON 的 `sdk_mapping` 字段均保留 null。若 SDK 返回电机侧状态，需要先完成减速比和单位换算。实机限位、限速、力矩约束改变目标时，应明确记录实际发送命令；大幅干预策略输出将偏离训练闭环。

## 本次核验与范围

已检查 last.pt 内参数、ONNX 静态输入输出和 golden sample、YAML 与训练快照参数，并通过训练导出阶段的 20 组 PyTorch wrapper / ONNX 推理比较。最大 action 绝对误差为 2.50339508e-06，具体见 `irmv_wbc.sdk_verification.json`。已有 `irmv_wbc.check.npz` 是数值接口样例，输入输出可用于 SDK 推理对比；它包含随机构造的观测，不能直接作为机器人控制命令。

训练已有名义物理评估为 40 条训练库动作各 3 次，114/120 完成（95.0%）；它不是实机结果。本次工作只分析和验证输入输出接口，未执行机器人命令或新增物理回放。


## v1.2 更新

腰部范围为 ±20°，双侧前臂 yaw ±135.7°、pitch ±65.7°。完整数值和轴方向以同目录新版 JSON 为准。旧版 G1 腕支架惯量不用于本版；保留 IRMV 连接件并叠加 0.170 kg 橡胶手。
