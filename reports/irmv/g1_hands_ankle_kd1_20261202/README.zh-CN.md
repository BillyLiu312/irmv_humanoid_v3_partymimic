# IRMV 固定 G1 橡胶手替换

本轮运行：`raw_v2_g1hands_ankle_kd1_s0_20261202`。保留左右踝 pitch/roll Kd=1。

使用本地 LAFAN1 G1 参考模型 `data/hhtools_robots/g1/g1_custom_collision_29dof.urdf` 的左右 wrist_yaw 外壳与 rubber_hand。橡胶手保留 G1 原始固定安装位，组合组件的根坐标与 IRMV 原 wrist_end 坐标对齐；不改变 IRMV 腕关节原点、轴向、零位或名称，不增加关节。原始 IRMV URDF 保留不改。

每侧组合件质量 0.25457647 kg，总质量 45.399461 → 45.08763594 kg。质心和惯量由 G1 URDF 刚体参数与平行轴定理合并；视觉使用两者完整网格，碰撞使用组合网格凸包。未另外假定实际安装转接件质量，此配置是仿真模型。

## 是否需要 retargeting

25 维关节顺序、限位、所有关节和连杆坐标完全不变；40 条动作的 5 Hz 抽样 FK 差异为零。因此沿用现有 40 条 raw_v2 NPZ，按原 IK 公式重跑不会改变解。

手形改变会改变接触。抽样中原手离地不超过 2 cm 的左右手样本共 1460 个，替换后其中 107 个离地超过 5 cm。部分倒地起身与支撑动作可能需要控制器偏离参考以保持支撑。此次先保留已确认的完整参考重新训练并完成同协议物理评估；如这些动作持续失败，再做手掌接触约束的局部重定向，不能仅重跑未修改的 IK。

[外观对比](hand_comparison.png) · [详细接触与 FK 检查](retargeting_assessment.json) · [资产检查](asset_validation.json)

原手完整资产在 `before/irmv_humanoid/`；本次运行的 `inputs/asset_snapshot/` 保存新手完整资产。不要用当前新资产直接重评旧权重并称其为旧实验复现。
