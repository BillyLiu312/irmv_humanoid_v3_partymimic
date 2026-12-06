# irmv_humanoid_v3 controller snapshot

This directory preserves the deployment YAML, SDK manifest and integration notes, export parity and final evaluation evidence for `raw_v2_g1hands_mounted_ankle_kd1_s0_20261202`. Weights and the complete frozen runtime bundle are in the [bridge Release](https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge/releases/tag/irmv_humanoid_v3_deploy_v1).

The controller and bridge have separate repositories. A runtime machine only needs the bridge and Release. Training data, full training checkpoints and virtual environments are excluded from this Git submission; the original local training run is retained.

The policy has 25 joints, a fixed neck, fixed G1 rubber hands and ankle pitch/roll Kd=1. Simulation evaluation completed 112/120 cases and ONNX/PyTorch parity passed; the JSON evidence records details and scope. These results do not establish hardware readiness. The bridge currently implements MuJoCoRobotIO.

Upstream PartyMimic: https://github.com/Roboparty/PartyMimic , baseline `8ee98945a36b4c4bd4288ba686989ec2029b3112`. Existing notices, the IRMV runbook and asset provenance retain source terms for data and robot resources.
