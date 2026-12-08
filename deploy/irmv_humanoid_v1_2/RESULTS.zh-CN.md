# IRMV v1.2 全身跟踪训练结果

使用用户批准的 40 条完整 v1.2 重定向动作（441,140 帧，50 Hz），从头训练 12,000 次、4096 环境、seed=0。本体保留 IRMV 连接件并只添加对应 G1 橡胶手，零位掌心相对，25 主动关节、固定颈部；腰 ±20°，双侧前臂 yaw ±135.7°、pitch ±65.7°。

40 条动作各 3 次名义物理评估完成 **114/120（95.0%）**，平均归一化回报 **0.791801**。训练采集 123,142,144 transitions，训练计时 27.28 分钟。ONNX 与 PyTorch 20 个样例一致性通过，最大动作误差 2.5e-06。

七条固定可视化完整回放完成 7/7；所有失败均保留展示，不重试选优。

[视频页面](https://github.com/BillyLiu312/irmv_humanoid_v3_partymimic/releases/tag/irmv_humanoid_v1_2_20261208) · [86 秒合集](https://github.com/BillyLiu312/irmv_humanoid_v3_partymimic/releases/download/irmv_humanoid_v1_2_20261208/training_v1_2_montage.mp4) · [训练曲线](training_curves.png) · [逐动作结果](per_motion_results.csv)

权重 `last.pt`；部署 `deploy/irmv_wbc.onnx` 与配套 YAML。模型和源码冻结在 `inputs/asset_snapshot`、`inputs/source_snapshot`。全部动作均参与训练；以上是单训练 seed 的库内名义仿真评估，不代表未见动作泛化、真实 Pico 或硬件验证。
