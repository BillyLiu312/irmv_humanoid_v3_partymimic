# IRMV G1 固定橡胶手、踝关节 Kd=1训练结果

左右踝 pitch、roll 的 Kd 从 2 改为 1；本体变体：G1 固定橡胶手、踝关节 Kd=1。40 条完整 raw_v2 动作、seed=0 和训练超参数保持不变。从头训练 12,000 次，4096 并行环境。

| 指标 | 原版 IRMV 手、Kd=2 | 新版 |
|---|---:|---:|
| 完成率 | 95.0% | 93.3%（112/120） |
| 平均归一化回报 | 0.792562 | 0.791241 |

以上是训练库内 40 条动作各 3 次的名义物理评估，单个训练 seed；不代表未见动作泛化或硬件验证。

[视频页面](visualizations/index.html) · [86 秒合集](visualizations/final_policy_montage.mp4) · [训练曲线](training_curves.png) · [完整评估](eval_train.json)

权重：`last.pt`；部署：`deploy/irmv_wbc.onnx`、`deploy/irmv_wbc.yaml`。本次资产完整副本位于 `inputs/asset_snapshot/`，参数改动见 `config_changes.json`。
