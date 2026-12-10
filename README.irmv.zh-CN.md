# IRMV / PartyMimic 通用全身动作跟踪训练

> 2026-12-10 最新已完成：`description_aligned_rubber_hands_s0_20261210` 按云端 description `42c884a` 统一 link/joint 名称，并翻转左/右 wrist roll 与右 wrist pitch 三个关节正方向。保留当前 G1 橡胶手、全部碰撞体、质量惯量、限位、PD 与髋部参考系；根连杆为 `pelvis`。同一批 40 条动作、441140 帧精确转换，逐帧身体 FK 误差为零，902 处接触采样一致；从头训练 12000 次、4096 环境。正式评估完成 115/120（95.8%），固定七条回放完成 6/7，ONNX 20 样例最大动作误差 2.86e-6；Pico bridge 12 项测试、回放/缓冲/合成 TCP 和独立安装通过。入口为 `scripts/train_irmv_description_aligned.sh`；[迁移记录](reports/irmv/description_alignment_20261210/README.zh-CN.md) · [当前部署与结果](deploy/irmv_humanoid_v3_description_20261210/README.zh-CN.md)。旧训练和旧部署保持冻结，真实 Pico 与电机 SDK 未验证。

> 2026-12-08 最新已完成训练：`v1_2_rubber_hands_s0_20261208` 使用用户批准的 v1.2 IRMV 连接件与对应 G1 橡胶手、40 条新重定向完整动作；模型和源码冻结在该运行 `inputs/`，通过 `IRMV_ASSET_DIR` 使用，当前仓库资产已同步为该训练冻结版本。4096 环境从头训练 12000 次，正式库内评估完成 114/120（95.0%）；固定七条可视化回放完成 7/7，ONNX 一致性通过。[物理仿真视频](logs/irmv_general_wbc/v1_2_rubber_hands_s0_20261208/visualizations/index.html) · [结果报告](logs/irmv_general_wbc/v1_2_rubber_hands_s0_20261208/RESULTS.zh-CN.md)。

本仓库保存为 [`irmv_humanoid_v3_partymimic`](https://github.com/BillyLiu312/irmv_humanoid_v3_partymimic)。当前冻结控制器的配置、SDK 清单和评估结果见 [`deploy/irmv_humanoid_v1_2/`](deploy/irmv_humanoid_v1_2/README.zh-CN.md)。目标机器只需 [`irmv_humanoid_v3_pico_bridge`](https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge) 及其配套 Release；IRMV 真机 SDK 后端尚未实现。

> 2026-12-08 当前本体：`assets/irmv_humanoid/urdf/irmv_humanoid_train.urdf` 已同步为训练通过的 v1.2 模型，保留 IRMV 连接件并安装对应 G1 橡胶手，不含 G1 腕支架。25 主动关节、颈部零位固定；腰 ±20°，双侧 forearm_yaw ±135.7°、forearm_pitch ±65.7°。最新部署信息见 [v1.2 部署目录](deploy/irmv_humanoid_v1_2/README.zh-CN.md)。

> 2026-12-02 历史已训练本体：G1 固定橡胶手、供体惯量、踝 pitch/roll Kd=1；运行是 `logs/irmv_general_wbc/raw_v2_g1hands_mounted_ankle_kd1_s0_20261202/`，其冻结输入与 Pico Release 保留。依据见 [安装面记录](reports/irmv/g1_hands_mountfix_20261202/README.zh-CN.md)。下方既有训练命令和结果属于历史版本，需在当前模型的 retargeting 审批通过后再准备新训练。

> 当前训练入口：`scripts/train_irmv_v1_2.sh` 使用本次批准的 `data/r2r_output/lafan_v1_2_rubber_hands_20261208/`，40 条完整动作，按审核记录锁定模型和数据。该脚本要求本地训练数据及 `training_approval.json`，拒绝覆盖已有运行。旧 `TRAIN.raw_v2.zh-CN.md` 与 12 月 1 日脚本是历史入口。

> 2026-12-01 用户复核批次：双肘标定已改为 0°。`tools/irmv/retarget_library.py` 现在生成 `data/r2r_output/lafan_raw_v2/`：直接导出 IK 结果，不做额外根部高度平移、足底贴地或动作筛除。完整动作保留供用户判断。下文的 12000 次训练和 98.6%/74.0% 结果属于旧 `irmv_lafan` 数据，不能视为该新批次的训练结果。新批次视频和索引见 `reports/retarget_review_20261201/`。

目标是在 IRMV v3 本体上训练一份共享的、参考动作条件化的全身控制策略，覆盖多类动作。策略输入包含本体状态历史和未来参考动作，输出 25 个关节的位置控制动作；高层仍需提供参考动作。

本仓库从 https://github.com/Roboparty/PartyMimic 拉取，基线提交为 `8ee98945a36b4c4bd4288ba686989ec2029b3112`。重定向工具位于 `external/human-humanoid-tools`，固定提交 `ed8b35045cac0f499ee1ae94aedf7fdfc17f0efd`。训练依赖使用本仓库 `.venv`，独立于已有 Isaac Lab 环境。

## 当前执行入口

可复用脚本目录：
`/inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/training-job-scripts/partymimic/irmv_general_wbc/`

- `prepare_data.sh`：公开 40 条 LAFAN1 G1 动作 → 双肘 0° 的 IRMV Newton IK → 完整 raw_v2 CSV/NPZ，无筛除、无额外根部高度后处理。当前数据已准备好，训练前无需重复执行。
- `smoke_1gpu.sh`：64 环境、10 次真实训练更新，验证 GPU 集成。
- `train_1gpu.sh`：4096 环境、12000 次迭代、32 步想象展开；共享全身策略。环境变量可覆盖规模；`RESUME=/path/to/last.pt` 用于续训。
- `evaluate_1gpu.sh RUN_DIR`：按本次运行实际数据路径重复 3 次回放，然后导出 ONNX 和部署 YAML；仅在显式提供独立测试目录时另评估测试集。

实时执行阶段见 `reports/irmv/run_status.json`，首次流水线输出见 `logs/irmv_general_wbc/pipeline_20261130.log`。不能根据资源检查或生成了检查点就认定控制器可用，需查看物理评估结果。

```bash
bash /inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/training-job-scripts/partymimic/irmv_general_wbc/train_1gpu.sh
```

## 动作数据和验证范围

初始数据是上游公开的 40 条 LAFAN1 G1 重定向动作，许可证为 CC BY-NC-ND 4.0。原始下载哈希保存在 `data/lafan1_g1/source_manifest.json`。IRMV 具有不同的尺寸、关节轴、自由度和前臂零位，因此通过 IK 重定向；G1 零姿态以 IRMV 双肘 `+pi/2` 标定，未直接复制关节角。

重定向用凸包几何加速足底极值计算，训练和预览仍使用完整简化网格；每个连杆的凸包与原网格有相同的支撑极值。上游逐帧脚部网格抛光关闭，保留整段足底高度校正。随后使用实际训练 MJCF 检查关节限位、30 rad/s 速度限制，以及地面/自碰撞。碰撞每 5 帧采样，穿透超过 3 cm 的邻近帧剔除，两侧额外保留 0.2 s 缓冲；连续至少 2 s 的可行段才进入训练候选。`data/irmv_lafan/qa.json` 保留原段问题、筛查阈值与子段帧区间。

所有 subject3 来源的可行片段统一作为未训练测试集，其余作为训练集；`data/irmv_lafan/split.json` 记录来源和哈希。该筛查是运动学采样检查，动态可跟踪性由训练后物理评估检验。

本次固定清单为 381 个训练片段、约 99.16 分钟，59 个测试片段、约 16.68 分钟。测试集覆盖舞蹈、起身、格斗、走路；没有独立跑步或跳跃测试，相关泛化仍未检验。

这是一版多动作通用跟踪基线，数据规模小于上游 41 小时完整配方。泛化能力以未见动作评估为准。当前数据含舞蹈、走跑、格斗运动、跳跃及跌倒起身，但不保证每种动作的完整片段都适合 IRMV；被剔除的部分需改进重定向或另补数据。实际部署前仍需独立的延迟、传感器和硬件验证。

## 已完成的首轮结果

本次运行：`logs/irmv_general_wbc/lafan_v1_s0_20261130/`。
12000 次训练迭代，123142144 条仿真状态转换，训练器累计墙钟约 38.19 分钟（含编译及中途并发评估）。
每个片段从第一帧开始回放三次，使用上游名义物理评估协议；完成表示未触发训练终止条件，不代表所有部位均达到硬件精度要求。

| 数据 | 片段 | 归一化回报 | 完成率 |
| --- | ---: | ---: | ---: |
| 训练集 | 381 | 0.7868 | 98.6% |
| 独立 subject3 测试集 | 59 | 0.6284 | 74.0% |

测试类别完成率：舞蹈 100%，起身 64.7%，格斗 82.2%，走路 48.7%。训练集与测试集差距明显，当前只能称为 IRMV 多动作共享跟踪基线，不能认定已获得可靠的通用控制器。下一步应优先审查测试走路的脚部接触、双腿 IK 与默认几何，补充更多多主体动作及独立跑跳测试，而不是只延长训练。

- `last.pt`：含策略、世界模型、价值网络和优化器的最终检查点，可续训。
- `deploy/irmv_wbc.onnx`、`deploy/irmv_wbc.yaml`：25 维动作部署模型和关节/观测配置。20 组输入 ONNX / PyTorch 对比通过，最大动作差约 2.15e-6。
- `RESULTS.md`、`summary.json`：逐类结果；`eval_train.json`、`eval_test.json`：每片段回报和失败比例。
- `training_curves.png`：训练曲线；`training_validation.json`：检查点和有限值验证。
- `representative_test.mp4`：每个测试类别按回报中位数选择的片段，灰色为策略控制，蓝色为参考；选择规则和来源见 `preview_selection.json`。视频仅展示这些片段本次回放，整体失败率见完整评估。

本控制器使用未来关节参考（joint interface），颈部两关节固定；部署频率为 50 Hz。尚未做真实硬件验证。

## 本体资源与参数

本包使用 `irmv_v3_2611.urdf` 的运动学和惯性信息，沿用 `IRMV_Humanoid_v1.1 2` 简化网格，并叠加用户确认的参数。原始资源保持不变。

对照上游 PartyMimic：[`8ee98945a36b4c4bd4288ba686989ec2029b3112`](https://github.com/Roboparty/PartyMimic/tree/8ee98945a36b4c4bd4288ba686989ec2029b3112)。实际训练使用 MuJoCo / mjlab、MJCF 和 RobotSpec。

## 当前训练配置

- 腰部 `torso_yaw`：revolute，范围 ±90°，8520 电机，armature=0.125579552，Kp=70、Kd=2。
- 颈部 yaw/pitch：训练时在零位 fixed，不进入策略动作和参考关节向量；头部几何、质量和惯量保留。
- 颈部以外的上肢：6020，armature=0.0358060596，Kp=25、Kd=1。
- 下肢按 `irmv_v3.py` 的实际执行器配置；全身主动关节 effort=50 Nm、velocity=30 rad/s。
- 全部关节的 `passive_damping=0`、`frictionloss=0`，按用户要求采用无被动损耗的仿真假设。执行器 Kd 保留，不受此设置影响。
- 策略现在使用 **25 个主动关节**；完整检查模型仍保留 27 个可动关节。

| 关节组 | Kp | Kd | armature kg·m² |
| --- | ---: | ---: | ---: |
| 腰部 | 70 | 2 | 0.125579552 |
| 双臂 | 25 | 1 | 0.0358060596 |
| 髋 pitch / roll | 80 | 3 | 0.125579552 |
| 髋 yaw | 70 | 2 | 0.125579552 |
| 膝 | 70 | 0.5 | 0.125579552 |
| 踝 pitch / roll | 40 | 1 | 0.0716121192 |

默认姿态：上半身全部为 0；左右 hip_pitch=-0.3、knee=0.6、ankle_pitch=-0.3，其余下肢为 0。初始基座高度为旧脚本的 0.75 m。

旧 `.py` 没有显式写出 hip_roll、hip_yaw、ankle_roll 的默认值，但 Isaac Lab 会先将所有关节的默认位置缓冲区设为零，再应用匹配的 `joint_pos` 条目，因此这六个关节的实际默认值为 0。本包已显式补齐。验证依据是本机 `/opt/IsaacLab/source/isaaclab/isaaclab/assets/articulation/articulation.py` 的 `_process_cfg()`。

参数表目前没有缺失项。训练验证阶段和结果见 `reports/irmv/run_status.json`；已有参数值不代表实测硬件辨识结果。

## 目录和文件用途

```text
assets/irmv_humanoid/
  urdf/irmv_humanoid.urdf             # 27 可动关节完整检查模型
  urdf/irmv_humanoid_primitive.urdf   # 27 可动关节，包围盒碰撞备选
  urdf/irmv_humanoid_train.urdf       # 训练模型：25 revolute + 2 fixed
  mjcf/irmv_humanoid.xml             # 完整检查模型，无执行器
  mjcf/irmv_humanoid_primitive.xml   # 包围盒检查模型
  mjcf/irmv_humanoid_train.xml       # 训练模型：浮动基座 + 25 位置执行器
  mjcf/scene.xml                    # 完整检查模型的带地面场景
  meshes/visual/                     # 简化版外观网格
  meshes/collision/                  # 独立凸包碰撞网格
  config/robot_parameters.yaml      # 主参数文件，fixed_joints 控制训练颈部固定
  config/upper_body_reference.json  # 用户确认的电机/腰部/默认角度覆盖
  config/lower_body_reference.json  # 合并执行器参数快照，文件名为历史保留
  config/robot_metadata.json        # 完整模型的 27 关节顺序及连杆映射
  config/resolved_parameters.json   # 训练专用 25 关节顺序、参数、跟踪连杆
  provenance/                       # 原样保留的 v3 URDF、旧训练脚本和 v1.1 资料
src/partymimic/irmv/                 # 自定义 RobotSpec / mjlab 接入
tools/irmv/                        # 构建、准备和验证脚本
reports/                            # 对比、验证、变更审计、模型预览
```

资源引用为相对路径，无需 ROS 的 package:// 解析。搬运时保留整个资产目录。

Kp/Kd 属于执行器，不写成 URDF 被动阻尼。armature 使用 MJCF / mjlab 支持的转子惯量字段；通用 URDF 没有对应的标准字段。

## 网格与物理信息

最初两份 v1.1 URDF 字节相同。精细网格 6,136,344 面、306.82 MB；简化网格 2,383,203 面、119.16 MB，减少约 61%。选用简化版作为训练几何基础；每个连杆另生成凸包碰撞体，共 18,420 面。

当前质量、质心和完整惯量张量均来自新 v3 URDF，总质量 45.399461 kg。固定颈部不会移除头部质量。用户于 2026-11-30 确认：v3 沿用 v1.1 网格，只补全未定参数并修正 URDF 问题，因此本训练继续使用现有 v1.1 简化网格。初始两版 torso 包围盒最大边界差约 21.93 mm，这不是表面误差测量。

主 MJCF 保留自碰撞，排除左右 `knee_link ↔ ankle_roll_link` 两对踝部连接外壳重叠。URDF 不含通用自碰撞排除配置，使用其他模拟器需同步这些规则。包围盒版本仍有额外零位重叠，只供碰撞体调优参考；正式训练默认使用凸包。

完整检查场景的基座高度约 0.769922 m，由 CAD 零位最低点确定。训练姿态使用单独的 0.75 m 配置，两者用途不同。接触摩擦 0.8 和物理步长 0.005 s 是初始仿真设置。

## 生成和验证

在本包根目录运行，需 `numpy scipy mujoco pyyaml`；重新构建几何另需 `trimesh`。

```bash
python tools/irmv/prepare_training.py --check
python tools/irmv/prepare_training.py
python tools/irmv/validate_assets.py
python tools/irmv/audit_source.py
```

准备脚本按 `fixed_joints` 从策略和 MJCF 执行器中移除颈部两个关节，URDF 变为 fixed，头部刚性附着在躯干上。PartyMimic 原版 FK 不跟踪固定 body，因此训练跟踪集不再单独包含 `head_link`；头部方向由躯干的刚性方向表示。所有固定颈部关节只能设为零位，目前不支持非零固定角度。

修改参数后重新运行准备脚本。`resolved_parameters.json` 的源文件哈希用于检查生成资源是否过期。

查看完整模型：

```bash
python -m mujoco.viewer --mjcf=assets/irmv_humanoid/mjcf/scene.xml
```

检查模型没有控制器，播放物理时会自由倒下。静态外观见 `reports/robot_preview.png`。

重新构建整个几何包：

```bash
python tools/irmv/build_assets.py --source-root /path/to/original/workspace \
  --urdf-source /path/to/irmv_v3_2611.urdf
python tools/irmv/prepare_training.py
```

## 接入 PartyMimic

把本包的 `assets/irmv_humanoid/`、`src/partymimic/irmv/`、`tools/irmv/` 复制到 PartyMimic 对应目录。上游通过动态导入加载 `get_robot("irmv")`，无需改注册表。

准备好并筛选 IRMV 动作后可使用以下入口：

```bash
uv run python tools/irmv/prepare_training.py
uv run python -m partymimic.train \
  --robot irmv --motion_dir data/irmv_lafan/train --log_dir logs/irmv \
  --interface joint --obs_err none --wm_mirror 0 --contact_reward 0
```

左右镜像增强先关闭，直到全模型几何和动力学对称性完成验证。脚接触奖励使用上游固定踝部高度阈值，先关闭再调校。颈部固定后，torso 作为刚性头部方向已符合上游 sparse5 的假设，但该接口仍需单独验证。

## 动作格式

不能直接使用 G1/RP1 动作或策略。动作应按 IRMV 的尺寸、轴方向和限位重定向。

每个 `.npz` 包含：

| 键 | 内容 |
| --- | --- |
| `fps` | 正标量，推荐 50 Hz |
| `joint_pos` | `[T,25]`，rad，**顺序使用 resolved_parameters.json 的 joint_names** |
| `joint_names` | `[25]` Unicode 字符串数组，必须与训练顺序一致 |
| `body_pos_w` | `[T,B,3]`，m，根部 base_link 必须为第一个 body，B=1 也可 |
| `body_quat_w` | `[T,B,4]`，单位四元数，wxyz |

T 至少为 2。其他跟踪连杆姿态由 FK 计算。旧的 27 关节动作需要移除 neck_yaw、neck_pitch 两列，并重新验证与零位固定颈部的一致性；不要仅修改 shape 或 joint_names。训练器会拒绝错误关节顺序。

原始 package.xml 声明 BSD，但没有提供许可证正文；本包保留原元数据，不重新声明机器人网格许可证。
