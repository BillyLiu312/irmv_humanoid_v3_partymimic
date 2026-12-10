# 云端名称与三个腕关节正方向对齐

依据用户 2026-12-10 的明确授权，joint/link 名称对齐 `tianzong-cheng/irmv-humanoid-v3-description` 提交 `42c884ad1f09a1784c6a774aa6c6131aa504891d`。以已训练的 `v1_2_rubber_hands_s0_20261208` 为本体及超参数基线。

- `left_forearm_yaw → left_wrist_roll_joint`、`right_forearm_yaw → right_wrist_roll_joint`、`right_forearm_pitch → right_wrist_pitch_joint`，三者坐标取负；其他关节只改名称。
- 根连杆 `base_link → pelvis`，头部 `head_link → neck_pitch_link`，腕部等名称与云端一致。
- 保留原 IRMV 连接件、G1 橡胶手、全部视觉/碰撞几何、质量/惯量、限位、PD、armature、默认姿态、固定颈部和接触排除。
- 按“其他不变”保留当前左髋参考系，不引入云端那组等价的 ±60° 中间参考系旋转。
- 同一批 40 条完整 IRMV IK 参考做精确名称/符号转换，不重新求解 IK、不筛帧、不重采样、不改根部轨迹。441140 帧全部身体 FK 误差为零，902 处接触采样一致。

训练采用新运行 `description_aligned_rubber_hands_s0_20261210`，从头初始化，4096 环境、12000 次迭代、seed=0。旧运行及策略保留。训练后执行全库各三次名义物理评估、ONNX parity、七条固定窗口可视化、Pico bridge 数值/回放/合成 IK/TCP/网页验证及独立安装。

最终结果：115/120 次库内名义物理评估完成（95.8%），平均归一化回报 0.793892；基线完成 114/120，回报 0.791801。固定七条回放完成 6/7，失败跳跃保留展示。20 组 ONNX/PyTorch 一致性最大动作误差 2.861e-6。bridge 的 12 项合同/控制/IK 测试、直接/缓冲/合成 TCP 和独立安装均通过；这些不是未见动作、真实 Pico 或硬件结果。

`retarget_validation.json` 是全帧坐标转换验证，`asset_validation.json` 是独立 URDF/MJCF/FK/惯量检查。最终训练与发布指标见配套 `deploy/irmv_humanoid_v3_description_20261210/`。历史 provenance、名称映射表及旧 release 保留原名称供追溯；活动模型和导出配置使用云端名称。
