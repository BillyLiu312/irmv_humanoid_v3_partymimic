# IRMV v1.2 冻结控制器

训练运行：`v1_2_rubber_hands_s0_20261208`，seed=0，4096 环境、12000 次，从头训练。40 条完整新重定向动作、441140 帧、50 Hz。正式库内仿真评估 114/120（95.0%），固定七条可视化完整回放 7/7；ONNX 20 个样例一致性通过，最大动作误差 2.5034e-6。

本体保留 v1.2 IRMV 连接件，每侧 0.075654 kg，只添加对应 G1 橡胶手，每侧 0.170 kg，不包含 G1 腕支架。零位掌心相对、拇指朝上，无额外手部旋转；25 个主动关节、颈部固定。腰 ±20°，双侧 forearm_yaw ±135.7°、forearm_pitch ±65.7°，踝 Kd=1。全身质量 43.569690 kg。

本目录保存配套 YAML、SDK manifest、数值样例、评估和验证记录。关节顺序、关节轴、限位、PD 和质心/惯量以 `assets/irmv_humanoid/` 及 manifest 为准。SDK 电机方向、零位、ID、硬件单位和 IMU 安装信息仍未提供，不填猜测值。

- [训练仓库 Release](https://github.com/BillyLiu312/irmv_humanoid_v3_partymimic/releases/tag/irmv_humanoid_v1_2_20261208)：last.pt、ONNX、YAML、SDK 元数据与校验和。本体文件保存在本仓库 `assets/irmv_humanoid/`。
- [Pico bridge Release](https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge/releases/tag/irmv_humanoid_v1_2_20261208)：完整独立运行包与校验和。

训练视频保存在本地运行目录 `logs/irmv_general_wbc/v1_2_rubber_hands_s0_20261208/visualizations/`；桥接视频保存在 bridge 的 `reports/v1_2_visualization/`。视频不包含在公开 Release 中。

ONNX SHA256：`14102cc1185b765fe3df2c7a9a75c9dc5f7b3a6ca1917c402e471c57e5b4ca42`。
URDF SHA256：`fafc8166ab6e242ece55e4e75d9cadeeff64592a15a2775dfdc32baf9a929981`。

桥接使用相同训练冻结本体和配套 ONNX。控制器为参考条件化跟踪策略；所有评估动作均参与训练。实际 Pico 人体采集与 IRMV 真机适配尚未验证。
