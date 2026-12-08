#!/usr/bin/env bash
set -eo pipefail
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PARTYMIMIC_PYTHON:-$REPO_ROOT/.venv/bin/python}
REVIEW_DIR=${REVIEW_DIR:-$REPO_ROOT/reports/retarget_review_v1_2_20261208}
RUN_ID=${RUN_ID:-v1_2_rubber_hands_s0_$(date +%Y%m%d_%H%M%S)}
BASELINE_RUN=${BASELINE_RUN:-$REPO_ROOT/logs/irmv_general_wbc/raw_v2_g1hands_mounted_ankle_kd1_s0_20261202}
cd "$REPO_ROOT"
test -f "$REVIEW_DIR/training_approval.json"
test -f "$BASELINE_RUN/visualizations/plan.json"
mkdir -p reports/irmv
exec > >(tee -a "$REPO_ROOT/reports/irmv/${RUN_ID}_pipeline.log") 2>&1
"$PYTHON_BIN" tools/irmv/train_approved_revision.py --run-id "$RUN_ID" \
  --review-dir "$REVIEW_DIR" --training-approval "$REVIEW_DIR/training_approval.json" \
  --baseline-run "$BASELINE_RUN"
