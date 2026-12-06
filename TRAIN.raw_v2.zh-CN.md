# 使用已确认的 IRMV 重定向动作训练 PartyMimic

> 2026-12-01：本轮已完成，运行目录为 `logs/irmv_general_wbc/raw_v2_s0_20261201/`。40 条完整动作各回放三次，完成 114/120 次（95.0%）。[查看完整结果](logs/irmv_general_wbc/raw_v2_s0_20261201/RESULTS.zh-CN.md)。下文命令可用于新一轮训练。

用户已确认全部重定向动作可用，爬行区间正确。本入口使用所有 40 条完整动作，不按此前诊断筛除，不做额外根部高度处理。

## 数据

```text
/inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/irmv-humanoid-mimic/PartyMimic/data/r2r_output/lafan_raw_v2/
```

- `*.npz`：PartyMimic 直接加载的 40 条完整参考轨迹，25 关节、50 Hz。
- `*.csv`：相同动作的可读版本。
- `*.json`：逐动作来源、标定和哈希记录；`manifest.json` 是总清单。

训练读取 NPZ 中的 `joint_pos`、`joint_names`、`body_pos_w`、`body_quat_w`、`fps`，不需要重新转换。双肘标定 0°。新数据与旧的 `data/irmv_lafan/` 切片集分开保存。

## 启动

脚本直接使用已安装的 `PartyMimic/.venv/bin/python`，不必激活或修改 Isaac Lab 环境。以下命令可从任意目录执行。

先做 64 环境、10 次更新的 GPU 冒烟测试：

```bash
bash /inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/training-job-scripts/partymimic/irmv_general_wbc/smoke_1gpu.sh
```

然后从头训练这批新数据：

```bash
RUN_ID=raw_v2_s0 bash /inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/training-job-scripts/partymimic/irmv_general_wbc/train_1gpu.sh
```

默认配置：1 张 GPU、4096 并行环境、12000 次迭代、32 步模型想象展开；策略输出 25 维关节位置动作。全部 40 条动作共同训练一个参考条件化的全身控制器。左右镜像与基于 G1 踝部高度的接触奖励仍关闭，保持已经验证的训练入口。

若 `raw_v2_s0` 已有输出，选择新的 `RUN_ID`，避免覆盖。首轮使用新数据从头训练；旧检查点不是这批动作的训练结果。首次编译需等待数分钟，之后查看实际迭代速度。

只检查数据和参数而不启动训练：

```bash
PREFLIGHT_ONLY=1 bash /inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/training-job-scripts/partymimic/irmv_general_wbc/train_1gpu.sh
```

## 输出和评估

上述指定运行名的输出目录：

```text
PartyMimic/logs/irmv_general_wbc/raw_v2_s0/
  stdout.log              训练日志
  train_log.csv           训练指标
  args.json               实际运行配置与数据路径
  inputs/                 本次输入、参数与哈希快照
  ckpt_002000.pt ...      每 2000 次迭代的策略检查点
  last.pt                 训练结束时保存的完整续训状态
```

训练结束后评估并导出：

```bash
bash /inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/training-job-scripts/partymimic/irmv_general_wbc/evaluate_1gpu.sh /inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/irmv-humanoid-mimic/PartyMimic/logs/irmv_general_wbc/raw_v2_s0
```

会得到 `eval_train.json`、`RESULTS.md`、`training_curves.png`、`deploy/irmv_wbc.onnx` 和 `deploy/irmv_wbc.yaml`，并验证 ONNX 与 PyTorch 的输出一致性。全部动作参与训练，因此这次默认回放衡量已见动作跟踪，未检验未见动作泛化。

需要在 12000 次完成后继续到 24000 次：

```bash
RUN_ID=raw_v2_s0_continue ITERATIONS=24000 RESUME=/inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/irmv-humanoid-mimic/PartyMimic/logs/irmv_general_wbc/raw_v2_s0/last.pt bash /inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/training-job-scripts/partymimic/irmv_general_wbc/train_1gpu.sh
```
