# IRMV v1.2 重定向视频审查

本体和新动作均已获用户批准；`v1_2_rubber_hands_s0_20261208` 已完成训练、评估与仿真视频导出。

[打开审查页](index.html) · [40 条总览，80 秒](all_40_motions_2s_each.mp4) · [重点区间，37.52 秒](source_vs_irmv_examples.mp4)

全部 40 条完整动作重新解算，共 441,140 帧，50 Hz，25 主动关节。使用批准的 v1.2 连接件与左右匹配 G1 橡胶手，无额外手部旋转。

双肘零位标定，不筛除或截断完整动作，不添加根部贴地平移或脚部稳定后处理。视频左侧 G1 来源、右侧 IRMV，同一源时间、25 FPS。

全帧数据与限位检查通过；最大限位偏差 2.21e-09 rad。视频模型和源时间哈希、分辨率、帧率、时长、帧数及完整解码验证通过。

10 Hz 几何采样中，自穿透超过 3 cm 的采样比例为 4.59%（历史参考 4.42%）；这不是策略完成率或硬件验证。局部穿透保留并报告，未作质量筛选。

[全部诊断](per_motion_diagnostics.csv) · [历史参考比较](contact_comparison.csv) · [审批对象](approval_request.json) · [验证](review_validation.json)

等用户审查本次视频后再继续。此流程不启动训练、推送仓库或发布。


[训练后的物理仿真视频](../../logs/irmv_general_wbc/v1_2_rubber_hands_s0_20261208/visualizations/index.html) · [训练结果](../../logs/irmv_general_wbc/v1_2_rubber_hands_s0_20261208/RESULTS.zh-CN.md)


GitHub 上的视频、完整训练权重和模型部署包见 [v1.2 Release](https://github.com/BillyLiu312/irmv_humanoid_v3_partymimic/releases/tag/irmv_humanoid_v1_2_20261208)。视频与动作数据不写入源码 Git；本地完整审查页仍可使用。
