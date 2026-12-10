# IRMV 云端命名与正方向对齐版

版本 `irmv_humanoid_v3_description_20261210`；训练运行 `description_aligned_rubber_hands_s0_20261210`。

以 description `42c884ad1f09a1784c6a774aa6c6131aa504891d` 的 link/joint 名称和三个腕关节正方向为准，保留此前训练模型的手掌、碰撞体、质量惯量和髋部参考系。全部 40 条动作通过精确坐标转换保留，无新增 IK、筛帧或根部后处理；441140 帧 FK 误差为零，902 处接触采样一致。

从头训练 12000 次、4096 环境、seed=0；训练超参数沿用基线。库内物理评估完成 115/120（95.8%），平均归一化回报 0.793892。ONNX 数值一致性通过。

运行机器使用同版本 Pico bridge 和完整部署包。所有活动 YAML/JSON/URDF/MJCF 使用云端名称；不能混用旧关节约定的数据和标定。SDK manifest 中未知电机映射保持未配置。仿真验证不代表真实 Pico 或电机 SDK 已接通。
