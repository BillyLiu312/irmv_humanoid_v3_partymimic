# IRMV PartyMimic baseline results

Physical tracking from each clip's first frame. Completion is the share of rollouts without training termination.

| Split / category | Clips | Mean normalized return | Completion |
| --- | ---: | ---: | ---: |
| train, all | 40 | 0.7918 | 95.0% |
| train, dance | 8 | 0.7994 | 95.8% |
| train, fallAndGetUp | 6 | 0.7314 | 88.9% |
| train, fight | 3 | 0.8072 | 100.0% |
| train, fightAndSports | 2 | 0.8201 | 100.0% |
| train, jumps | 3 | 0.6781 | 77.8% |
| train, run | 4 | 0.7725 | 100.0% |
| train, sprint | 2 | 0.7946 | 100.0% |
| train, walk | 12 | 0.8428 | 97.2% |

ONNX parity: PASS; max absolute action error 2.5e-06.

This is a reference-conditioned controller. The evaluation covers simulation tracking, with no real-hardware validation.

![Training curves](training_curves.png)

All approved motions are used for training. These scores do not measure held-out generalization.
