# IRMV description_aligned_rubber_hands_s0_20261210 全身跟踪训练结果

使用用户授权的 40 条完整 IRMV 参考动作（441,140 帧，50 Hz），从头训练 12,000 次、4096 环境、seed=0。本体保留 IRMV 连接件并只添加对应 G1 橡胶手，零位掌心相对，25 主动关节、固定颈部；腰 ±20°，双侧 wrist roll ±135.7°、wrist pitch ±65.7°。

40 条动作各 3 次名义物理评估完成 **115/120（95.8%）**，平均归一化回报 **0.793892**。训练采集 123,142,144 transitions，训练计时 27.30 分钟。ONNX 与 PyTorch 20 个样例一致性通过，最大动作误差 2.86e-06。

七条固定可视化完整回放完成 6/7；所有失败均保留展示，不重试选优。

[视频页面](visualizations/index.html) · [86 秒合集](visualizations/final_policy_montage.mp4) · [训练曲线](training_curves.png) · [逐动作结果](per_motion_results.csv)

权重 `last.pt`；部署 `deploy/irmv_wbc.onnx` 与配套 YAML。模型和源码冻结在 `inputs/asset_snapshot`、`inputs/source_snapshot`。全部动作均参与训练；以上是单训练 seed 的库内名义仿真评估，不代表未见动作泛化、真实 Pico 或硬件验证。

本次参考动作是已批准 v1.2 IK 结果的精确名称/符号转换，没有重新求解 IK；逐帧身体姿态和根部轨迹保持不变。
