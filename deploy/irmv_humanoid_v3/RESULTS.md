# IRMV PartyMimic baseline results

Physical tracking from each clip's first frame. Completion is the share of rollouts without training termination.

| Split / category | Clips | Mean normalized return | Completion |
| --- | ---: | ---: | ---: |
| train, all | 40 | 0.7912 | 93.3% |
| train, dance | 8 | 0.8118 | 100.0% |
| train, fallAndGetUp | 6 | 0.6751 | 83.3% |
| train, fight | 3 | 0.7669 | 66.7% |
| train, fightAndSports | 2 | 0.8093 | 100.0% |
| train, jumps | 3 | 0.7747 | 77.8% |
| train, run | 4 | 0.7664 | 100.0% |
| train, sprint | 2 | 0.7814 | 100.0% |
| train, walk | 12 | 0.8527 | 100.0% |

ONNX parity: PASS; max absolute action error 3.1e-06.

This is a reference-conditioned controller. The evaluation covers simulation tracking, with no real-hardware validation.

![Training curves](training_curves.png)

All approved motions are used for training. These scores do not measure held-out generalization.
