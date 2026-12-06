"""Run the approved raw-v2 smoke, fresh full training, evaluation and export."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT.parent.parent / "training-job-scripts/partymimic/irmv_general_wbc"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_run(run, expected_iterations, expected_clips, expected_envs):
    import torch
    checkpoint = run / "last.pt"
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert ck["iteration"] == expected_iterations
    assert ck["args"]["robot"] == "irmv" and ck["args"]["num_envs"] == expected_envs
    assert Path(ck["args"]["motion_dir"]).resolve() == ROOT / "data/r2r_output/lafan_raw_v2"
    for name in ("pi", "wm", "critic"):
        assert all(torch.isfinite(v).all() for v in ck[name].values() if torch.is_tensor(v)), name
    rows = list(csv.DictReader((run / "train_log.csv").open()))
    assert rows and int(rows[-1]["iteration"]) == expected_iterations
    for row in rows:
        for key in ("wm_loss", "pi_loss", "v_loss", "imag_rew", "sim_rew"):
            assert math.isfinite(float(row[key])), (key, row)
    inputs = json.loads((run / "inputs/motions.json").read_text())
    assert len(inputs) == expected_clips
    result = dict(status="PASS", iteration=expected_iterations, num_envs=expected_envs,
                  motion_count=expected_clips, transitions=ck["sim_steps"],
                  training_wall_minutes=ck["wall_time"] / 60, finite_modules=["pi", "wm", "critic"],
                  logged_metric_points=len(rows), checkpoint_sha256=digest(checkpoint))
    (run / "training_validation.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    run = ROOT / "logs/irmv_general_wbc" / args.run_id
    smoke = run.parent / (args.run_id + "_smoke")
    if run.exists() or smoke.exists():
        raise RuntimeError("Run directory already exists; choose a new run ID")
    run.mkdir(parents=True)
    state = ROOT / "reports/irmv/run_status.json"
    if state.is_file():
        (run / "previous_run_status.json").write_bytes(state.read_bytes())
    env = dict(os.environ, OMP_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="0", SEED="0", EVAL_REPEATS="3")
    for key in ("RESUME", "PREFLIGHT_ONLY", "LOG_DIR", "RUN_ID", "EVAL_MOTION_DIR", "EVAL_TEST_DIR",
                "NUM_ENVS", "ITERATIONS", "BUFFER_STEPS", "WM_BATCH", "PI_BATCH", "LOG_EVERY", "CKPT_EVERY"):
        env.pop(key, None)
    env["MOTION_DIR"] = str(ROOT / "data/r2r_output/lafan_raw_v2")
    started = time.time()

    def status(stage, **extra):
        row = dict(stage=stage, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   run_dir=str(run), smoke_dir=str(smoke), motion_dir=env["MOTION_DIR"],
                   motion_count=40, no_quality_filtering=True, **extra)
        (run / "pipeline_status.json").write_text(json.dumps(row, indent=2))
        temp = state.with_suffix(".tmp")
        temp.write_text(json.dumps(row, indent=2))
        temp.replace(state)
        print(json.dumps(row), flush=True)

    def execute(script, child_env, *arguments):
        subprocess.run(["bash", str(SCRIPTS / script), *arguments], cwd=ROOT, env=child_env, check=True)

    try:
        status("preflight")
        execute("train_1gpu.sh", dict(env, PREFLIGHT_ONLY="1"))
        files = sorted((ROOT / "data/r2r_output/lafan_raw_v2").glob("*.npz"))
        assert len(files) == 40
        (run / "approved_motion_hashes.json").write_text(json.dumps(
            [dict(name=p.name, sha256=digest(p)) for p in files], indent=2))
        sources = []
        for tree in ("src/partymimic", "tools/irmv", "assets/irmv_humanoid"):
            sources += [p for p in sorted((ROOT / tree).rglob("*"))
                        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
        (run / "source_manifest.json").write_text(json.dumps(
            [dict(path=str(p.relative_to(ROOT)), sha256=digest(p)) for p in sources], indent=2))
        status("smoke_training")
        execute("smoke_1gpu.sh", dict(env, LOG_DIR=str(smoke), RUN_ID=smoke.name))
        smoke_validation = validate_run(smoke, 10, 40, 64)
        status("full_training", smoke_validation=smoke_validation, target_iterations=12000)
        full_env = dict(env, RUN_ID=args.run_id, LOG_DIR=str(run), NUM_ENVS="4096", ITERATIONS="12000",
                        BUFFER_STEPS="1000", WM_BATCH="2048", PI_BATCH="2048", LOG_EVERY="50", CKPT_EVERY="2000")
        execute("train_1gpu.sh", full_env)
        validation = validate_run(run, 12000, 40, 4096)
        status("evaluating_and_exporting", training_validation=validation)
        execute("evaluate_1gpu.sh", env, str(run))
        evaluation = json.loads((run / "eval_train.json").read_text())
        assert len(evaluation["per_clip"]) == 40
        assert 0 <= evaluation["n_failed"] <= 120
        parity = json.loads((run / "deploy/irmv_wbc.parity.json").read_text())
        assert parity["status"] == "PASS"
        for row in json.loads((run / "approved_motion_hashes.json").read_text()):
            assert digest(Path(env["MOTION_DIR"]) / row["name"]) == row["sha256"]
        status("raw_v2_training_and_evaluation_complete", training_validation=validation,
               evaluation=dict(clips=40, repeats=3, completion=1-evaluation["fail_rate"],
                               mean_return=evaluation["norm_return"], failed_rollouts=evaluation["n_failed"]),
               onnx_parity=parity, pipeline_wall_minutes=(time.time()-started)/60)
    except Exception as error:
        status("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
