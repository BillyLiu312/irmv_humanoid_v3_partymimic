# IRMV description-aligned training

Task: `irmv_description_aligned`; one GPU, PartyMimic world-model and policy training, 4096 simulator environments, horizon 32, world-model and policy minibatches 2048, 12000 iterations, checkpoint every 2000 iterations. A preceding smoke run uses 64 environments and 10 iterations. Full-run hyperparameters match `v1_2_rubber_hands_s0_20261208`; initialization is fresh.

The input library contains the same 40 complete approved IRMV IK motions and 441140 frames at 50 Hz. Only names and three wrist coordinate signs change. Body FK is checked on every frame and contact distances on 902 samples; hand geometry, inertia, collision meshes, root trajectories and timing are preserved. Frozen asset/source/config manifests are saved in the new run's `inputs/` directory.

Preferred platform script:

```bash
bash /inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/training-job-scripts/partymimic/irmv_description_aligned/train_1gpu.sh
```

The script writes a persistent pipeline log, rejects existing run directories, performs evaluation and ONNX parity, and renders the same seven visualization windows as the baseline. Publication and Pico validation are separate steps after the training pipeline completes.
