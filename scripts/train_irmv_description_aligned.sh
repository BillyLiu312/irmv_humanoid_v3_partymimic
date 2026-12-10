#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT=${REPO_ROOT:-/inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/irmv-humanoid-mimic/PartyMimic}
REVIEW_DIR=${REVIEW_DIR:-/inspire/hdd/global_user/liumengfan-253108110079/lmf-workspace/irmv-humanoid-mimic/incoming/irmv_description_alignment_20261210}
BASELINE_RUN=${BASELINE_RUN:-$REPO_ROOT/logs/irmv_general_wbc/v1_2_rubber_hands_s0_20261208}
RUN_ID=${RUN_ID:-description_aligned_rubber_hands_s0_20261210}
PYTHON_BIN=${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

test -f "$REVIEW_DIR/training_approval.json"
test -f "$REVIEW_DIR/retarget_validation.json"
test -f "$BASELINE_RUN/last.pt"
cd "$REPO_ROOT"
mkdir -p logs/irmv_general_wbc
PIPELINE_LOG="$REPO_ROOT/logs/irmv_general_wbc/pipeline_$RUN_ID.log"
test ! -e "$PIPELINE_LOG"
"$PYTHON_BIN" tools/irmv/train_approved_revision.py \
  --review-dir "$REVIEW_DIR" --training-approval "$REVIEW_DIR/training_approval.json" \
  --run-id "$RUN_ID" --baseline-run "$BASELINE_RUN" \
  --iterations "${ITERATIONS:-12000}" --num-envs "${NUM_ENVS:-4096}" --seed "${SEED:-0}" \
  2>&1 | tee "$PIPELINE_LOG"
