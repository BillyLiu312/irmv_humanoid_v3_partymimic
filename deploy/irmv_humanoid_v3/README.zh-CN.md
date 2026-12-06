# irmv_humanoid_v3 控制器快照

本目录保存 `raw_v2_g1hands_mounted_ankle_kd1_s0_20261202` 的部署 YAML、SDK manifest、SDK 对接说明、导出一致性和最终评估结果。权重和完整冻结机器人部署包见 [桥接仓库 Release](https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge/releases/tag/irmv_humanoid_v3_deploy_v1)。

训练仓库和桥接仓库分开保存。目标运行机器只需桥接仓库和 Release，无需安装训练依赖或复制训练日志。训练数据、完整训练 checkpoint 和本机虚拟环境没有加入本次 Git 提交；原训练 run 保留在本地。

当前控制器使用 25 个关节、固定颈部、G1 固定橡胶手、踝 pitch/roll Kd=1。训练仿真评估完成 112/120 次，ONNX/PyTorch 一致性通过；具体数值和范围见本目录 JSON 文件。这些结果不构成真机验证，当前桥接仅提供 MuJoCoRobotIO。

上游 PartyMimic：https://github.com/Roboparty/PartyMimic ，基线提交 `8ee98945a36b4c4bd4288ba686989ec2029b3112`。训练数据和机器人资源的来源条款保留在原 notices、IRMV 说明及资产 provenance 中。
