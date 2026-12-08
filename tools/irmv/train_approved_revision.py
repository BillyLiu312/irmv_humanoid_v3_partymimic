"""Train an approved robot/dataset snapshot, then evaluate, export and render."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def validate_training(run, iterations, envs, motion_dir):
    import torch
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    assert ck["iteration"] == iterations and ck["args"]["num_envs"] == envs
    assert ck["args"]["robot"] == "irmv" and Path(ck["args"]["motion_dir"]) == motion_dir
    assert ck["args"]["resume"] is None and ck["args"]["init"] is None
    for name in ("pi", "wm", "critic"):
        assert all(torch.isfinite(v).all() for v in ck[name].values() if torch.is_tensor(v)), name
    rows = list(csv.DictReader((run / "train_log.csv").open()))
    assert rows and int(rows[-1]["iteration"]) == iterations
    for row in rows:
        for key in ("wm_loss", "pi_loss", "v_loss", "imag_rew", "sim_rew"):
            assert math.isfinite(float(row[key])), (key, row)
    result = {"status": "PASS", "iteration": iterations, "num_envs": envs, "motion_count": 40,
        "transitions": ck["sim_steps"], "training_wall_minutes": ck["wall_time"]/60,
        "finite_modules": ["pi", "wm", "critic"], "fresh_initialization": True,
        "checkpoint_sha256": sha(run / "last.pt"), "logged_metric_points": len(rows)}
    write(run / "training_validation.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review-dir", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--training-approval", type=Path, required=True)
    ap.add_argument("--baseline-run", type=Path, required=True)
    ap.add_argument("--iterations", type=int, default=12000)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    review = args.review_dir.resolve()
    approval = json.loads(args.training_approval.read_text())
    request = json.loads((review / "approval_request.json").read_text())
    assert approval["training_authorized"] is True
    assert approval["approved_review_request_sha256"] == sha(review / "approval_request.json")
    assert request["motion_count"] == 40 and request["total_frames"] == 441140
    asset_source = Path(request["approved_urdf"]).parents[1]
    assert sha(asset_source / "urdf/irmv_humanoid_train.urdf") == request["approved_urdf_sha256"]
    asset_manifest = json.loads((review / "approved_asset_manifest.json").read_text())
    assert all(sha(asset_source / name) == digest for name, digest in asset_manifest.items())
    motion_dir = Path(request["motion_dir"]).resolve()
    assert sha(motion_dir / "manifest.json") == request["motion_manifest_sha256"]
    registered = json.loads((motion_dir / "manifest.json").read_text())["clips"]
    assert len(registered) == 40
    for row in registered:
        assert sha(motion_dir / (row["name"] + ".npz")) == row["npz_sha256"]
        assert sha(motion_dir / (row["name"] + ".csv")) == row["csv_sha256"]
    run = ROOT / "logs/irmv_general_wbc" / args.run_id
    smoke = run.parent / (run.name + "_smoke")
    if run.exists() or smoke.exists():
        raise RuntimeError("Run exists; choose a new ID. This entry point always trains fresh.")
    run.mkdir(parents=True)
    smoke.mkdir()
    inputs = run / "inputs"
    inputs.mkdir()
    frozen_asset = inputs / "asset_snapshot"
    shutil.copytree(asset_source, frozen_asset)
    source = inputs / "source_snapshot"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src/partymimic", source / "src/partymimic", ignore=ignore)
    shutil.copytree(ROOT / "tools", source / "tools", ignore=ignore)
    for name in ("approval_request.json", "model_approval.json", "retarget_validation.json", "review_validation.json", "approved_asset_manifest.json"):
        shutil.copy2(review / name, inputs / name)
    shutil.copy2(args.training_approval, inputs / "training_approval.json")
    for name in ("robot_parameters.yaml", "resolved_parameters.json", "hand_replacement.json", "source_revision.json"):
        shutil.copy2(frozen_asset / "config" / name, inputs / name)
    presets = Path(json.loads((review / "model_approval.json").read_text())["presets_root"])
    for name in ("robot.yaml", "r2r_calibration_g1.yaml", "irmv.urdf"):
        shutil.copy2(presets / "irmv" / name, inputs / name)
    motion_hashes = [{"name": row["name"] + ".npz", "sha256": row["npz_sha256"]} for row in registered]
    write(inputs / "motions.json", motion_hashes)
    write(run / "approved_motion_hashes.json", motion_hashes)
    write(inputs / "asset_manifest.json", asset_manifest)
    source_manifest = {p.relative_to(source).as_posix(): sha(p) for p in sorted(source.rglob("*")) if p.is_file()}
    write(inputs / "source_manifest.json", source_manifest)
    write(run / "experiment.json", {"review_dir": str(review), "approved_urdf_sha256": request["approved_urdf_sha256"],
        "motion_manifest_sha256": request["motion_manifest_sha256"], "motion_dir": str(motion_dir),
        "frozen_asset": str(frozen_asset), "source_snapshot": str(source), "baseline_run": str(args.baseline_run.resolve()),
        "iterations": args.iterations, "num_envs": args.num_envs, "seed": args.seed,
        "hand_configuration": "v1.2 IRMV connector plus matching G1 rubber palm only", "initialization": "fresh"})
    for name in ("motions.json", "resolved_parameters.json", "training_approval.json"):
        (smoke / "inputs").mkdir(exist_ok=True)
        shutil.copy2(inputs / name, smoke / "inputs" / name)
    env = dict(os.environ, PYTHONPATH=str(source / "src"), IRMV_ASSET_DIR=str(frozen_asset),
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MUJOCO_GL="egl",
        PYTHONUNBUFFERED="1", WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    for key in ("RESUME", "INIT", "LOG_DIR", "RUN_ID", "MOTION_DIR", "ITERATIONS", "NUM_ENVS"):
        env.pop(key, None)
    started = time.time()
    state = {}

    def status(stage, **extra):
        state.update(stage=stage, run_dir=str(run), smoke_dir=str(smoke), frozen_asset=str(frozen_asset),
            motion_dir=str(motion_dir), motion_count=40, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)
        write(run / "pipeline_status.json", state)
        write(ROOT / "reports/irmv/run_status.json", state)
        print(json.dumps(state), flush=True)

    def execute(command, logfile):
        with logfile.open("w") as output:
            subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)

    common = ["--robot", "irmv", "--motion_dir", str(motion_dir), "--seed", str(args.seed),
        "--horizon", "32", "--utd", "0.4", "--interface", "joint", "--obs_err", "none",
        "--wm_mirror", "0", "--contact_reward", "0"]
    try:
        status("preflight")
        execute([sys.executable, str(source / "tools/irmv/prepare_training.py"), "--asset-dir", str(frozen_asset), "--check"], run / "preflight.log")
        # Validate names and shapes against the frozen adapter before any GPU training.
        cfg = json.loads((inputs / "resolved_parameters.json").read_text())
        frames = 0
        for row in registered:
            with np.load(motion_dir / (row["name"] + ".npz"), allow_pickle=False) as raw:
                assert raw["joint_names"].tolist() == cfg["joint_names"]
                assert raw["joint_pos"].shape[1] == 25 and np.isfinite(raw["joint_pos"]).all()
                frames += len(raw["joint_pos"])
        assert frames == request["total_frames"]
        status("smoke_training", target_iterations=10, num_envs=64)
        execute([sys.executable, "-m", "partymimic.train", *common, "--log_dir", str(smoke),
            "--iterations", "10", "--num_envs", "64", "--buffer_steps", "128", "--wm_batch", "64",
            "--pi_batch", "64", "--log_every", "1", "--ckpt_every", "10"], smoke / "stdout.log")
        smoke_validation = validate_training(smoke, 10, 64, motion_dir)
        status("full_training", smoke_validation=smoke_validation, target_iterations=args.iterations, num_envs=args.num_envs)
        execute([sys.executable, "-m", "partymimic.train", *common, "--log_dir", str(run),
            "--iterations", str(args.iterations), "--num_envs", str(args.num_envs), "--buffer_steps", "1000",
            "--wm_batch", "2048", "--pi_batch", "2048", "--log_every", "50", "--ckpt_every", "2000"], run / "stdout.log")
        training = validate_training(run, args.iterations, args.num_envs, motion_dir)
        old_args = json.loads((args.baseline_run / "args.json").read_text())
        new_args = json.loads((run / "args.json").read_text())
        changes = {k: [v, new_args.get(k)] for k, v in old_args.items() if k not in ("motion_dir", "log_dir") and new_args.get(k) != v}
        write(run / "hyperparameter_comparison.json", {"baseline_run": str(args.baseline_run), "changes": changes})
        assert not changes, changes
        status("evaluating", training_validation=training)
        execute([sys.executable, "-m", "partymimic.evaluate", "--robot", "irmv", "--run_dir", str(run),
            "--ckpt", str(run / "last.pt"), "--motion_dir", str(motion_dir), "--seed", str(args.seed),
            "--repeats", "3", "--out", str(run / "eval_train.json")], run / "eval_train.log")
        status("exporting")
        deploy = run / "deploy"
        deploy.mkdir(exist_ok=True)
        execute([sys.executable, str(source / "tools/export_deploy_onnx.py"), str(run / "last.pt"), str(deploy / "irmv_wbc.onnx")], deploy / "export.log")
        execute(["uv", "run", "--offline", "--locked", "--with", "onnxruntime", "python",
            str(source / "tools/irmv/check_export.py"), str(run / "last.pt"), str(deploy / "irmv_wbc.onnx")], deploy / "parity.log")
        execute([sys.executable, str(source / "tools/irmv/summarize_run.py"), str(run)], run / "summary.log")
        status("visualizing")
        execute([sys.executable, str(source / "tools/irmv/visualize_approved_policy_run.py"), str(run),
            "--baseline-run", str(args.baseline_run.resolve())], run / "visualization_pipeline.log")
        assert all(sha(frozen_asset / name) == digest for name, digest in asset_manifest.items())
        assert all(sha(motion_dir / row["name"]) == row["sha256"] for row in motion_hashes)
        final = json.loads((run / "final_validation.json").read_text())
        assert final["status"] == "PASS"
        status("complete", completion_rate=final["completion_rate"], completed_rollouts=final["completed_rollouts"],
            evaluation_rollouts=120, visualization_dir=str(run / "visualizations"), validation="PASS",
            pipeline_wall_minutes=(time.time()-started)/60)
    except BaseException as error:
        status("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
