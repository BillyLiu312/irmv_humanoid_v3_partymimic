"""Continue from live smoke/data jobs through full training, evaluation and export."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT.parent.parent / "training-job-scripts/partymimic/irmv_general_wbc"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-dir", type=Path, required=True)
    ap.add_argument("--smoke-pid", type=int, required=True)
    ap.add_argument("--data-pid", type=int, required=True)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    status_path = ROOT / "reports/irmv/run_status.json"
    run = ROOT / "logs/irmv_general_wbc" / args.run_id

    def status(stage, **extra):
        row = dict(stage=stage, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   run_dir=str(run), **extra)
        temp = status_path.with_suffix(".tmp")
        temp.write_text(json.dumps(row, indent=2))
        temp.replace(status_path)
        print(json.dumps(row), flush=True)

    try:
        status("waiting_for_smoke_and_motion_QA")
        smoke = args.smoke_dir / "last.pt"
        split = ROOT / "data/irmv_lafan/split.json"
        while not (smoke.is_file() and split.is_file()):
            for pid, ready, name in ((args.smoke_pid, smoke, "GPU smoke"),
                                     (args.data_pid, split, "motion retarget/QA")):
                if not ready.is_file():
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        raise RuntimeError(f"{name} exited without its required artifact")
            time.sleep(10)
        import torch

        ck = torch.load(smoke, map_location="cpu", weights_only=False)
        assert ck["iteration"] >= 10 and ck["args"]["robot"] == "irmv"
        for module in ("pi", "wm", "critic"):
            assert all(torch.isfinite(x).all() for x in ck[module].values() if torch.is_tensor(x)), module
        import csv
        import math
        with (args.smoke_dir / "train_log.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert rows, "GPU smoke produced no update metrics"
        for row in rows:
            for key in ("wm_loss", "pi_loss", "v_loss", "imag_rew", "sim_rew"):
                assert math.isfinite(float(row[key])), (key, row[key])
        data = json.loads(split.read_text())
        assert data["train"] and data["test"]
        assert not ({c["source"] for c in data["train"]} & {c["source"] for c in data["test"]})
        status("full_training", train_clips=len(data["train"]), test_clips=len(data["test"]))
        env = dict(os.environ, RUN_ID=args.run_id)
        subprocess.run(["bash", str(SCRIPTS / "train_1gpu.sh")], cwd=ROOT, env=env, check=True)
        status("evaluating_and_exporting")
        subprocess.run(["bash", str(SCRIPTS / "evaluate_1gpu.sh"), str(run)], cwd=ROOT, env=env, check=True)
        status("baseline_training_and_evaluation_complete", claims="LAFAN baseline; inspect metrics before claiming generality")
    except Exception as e:
        status("failed", error=str(e))
        raise


if __name__ == "__main__":
    main()
