"""Render fixed-window physics rollouts using a run's exact approved snapshots."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from complete_policy_run import digest, verify_videos, write_json


def verify_inputs(run):
    inputs = run / "inputs"
    asset = inputs / "asset_snapshot"
    approved = json.loads((inputs / "approval_request.json").read_text())
    assert json.loads((inputs / "training_approval.json").read_text())["training_authorized"]
    assert digest(asset / "urdf/irmv_humanoid_train.urdf") == approved["approved_urdf_sha256"]
    for name, expected in json.loads((inputs / "asset_manifest.json").read_text()).items():
        assert digest(asset / name) == expected, name
    args = json.loads((run / "args.json").read_text())
    assert args["resume"] is None and args["init"] is None and args["robot"] == "irmv"
    assert Path(args["motion_dir"]) == Path(approved["motion_dir"])
    motions = json.loads((inputs / "motions.json").read_text())
    assert len(motions) == 40
    for row in motions:
        assert digest(Path(args["motion_dir"]) / row["name"]) == row["sha256"]
    return args, asset, approved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--baseline-run", type=Path, required=True)
    args = parser.parse_args()
    run, baseline = args.run_dir.resolve(), args.baseline_run.resolve()
    run_args, asset, approved = verify_inputs(run)
    env = dict(os.environ, IRMV_ASSET_DIR=str(asset), PYTHONUNBUFFERED="1", MUJOCO_GL="egl", OMP_NUM_THREADS="4")
    source = run / "inputs/source_snapshot"
    env["PYTHONPATH"] = str(source / "src")
    evaluation = json.loads((run / "eval_train.json").read_text())
    assert len(evaluation["per_clip"]) == 40
    total, failed = 120, int(evaluation["n_failed"])
    completed = total-failed
    out = run / "visualizations"
    out.mkdir(exist_ok=True)
    checkpoint = run / "last.pt"
    old_plan = json.loads((baseline / "visualizations/plan.json").read_text())
    clips = [dict(row) for row in old_plan["clips"]]
    for row in clips:
        row.pop("window_note", None)
    plan = {"run_dir": str(run), "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
        "motion_dir": run_args["motion_dir"], "iterations": run_args["iterations"], "rollout_seed": 0,
        "rollout_repeats": 1, "heldout": False, "baseline_run": str(baseline),
        "approved_urdf_sha256": approved["approved_urdf_sha256"],
        "formal_full_library_completion_rate": completed/total, "formal_completed_rollouts": completed,
        "formal_evaluation_rollouts": total, "selection_note": "Same seven motion names and source-time windows as historical baseline; seed 0; one rollout each; no retries or quality selection.",
        "embodiment": "IRMV v1.2 connectors + matching G1 rubber palms; no G1 wrist support shell; 25 active joints", "clips": clips}
    subset = out / "motions"
    subset.mkdir(exist_ok=True)
    for row in clips:
        dest = subset / (row["motion"] + ".npz")
        if not dest.exists():
            dest.symlink_to((Path(run_args["motion_dir"]) / dest.name).resolve())
    write_json(out / "plan.json", plan)
    write_json(out / "input_validation.json", {"status": "PASS", "approved_motions": 40,
        "model_and_motion_hashes_match_user_review": True, "initialization": "fresh", "checkpoint_sha256": plan["checkpoint_sha256"]})

    def execute(command, log):
        with log.open("w") as output:
            subprocess.run(command, cwd=source, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)

    trajectory = out / "trajectory.npz"
    execute([sys.executable, "-m", "partymimic.evaluate", "--robot", "irmv", "--run_dir", str(run),
        "--ckpt", str(checkpoint), "--motion_dir", str(subset), "--seed", "0", "--repeats", "1",
        "--record", str(trajectory), "--out", str(out / "rollout_evaluation.json")], out / "rollout.log")
    visual_evaluation = json.loads((out / "rollout_evaluation.json").read_text())
    plan["visualization_rollout_evaluation"] = visual_evaluation
    write_json(out / "plan.json", plan)
    references = []
    import torch
    with np.load(trajectory) as recorded:
        names = recorded["names"].tolist()
        assert len(names) == 7 and recorded["root_p"].shape[1] == 7
        assert all(np.isfinite(recorded[k]).all() for k in ("root_p", "root_quat", "q", "ref_root_p", "ref_q"))
        for i, name in enumerate(names):
            start, length = int(recorded["clip_start"][i]), int(recorded["clip_len"][i])
            with np.load(Path(run_args["motion_dir"]) / (name + ".npz")) as raw:
                assert raw["fps"].size == 1 and float(raw["fps"].reshape(-1)[0]) == 50
                t = torch.arange(length, dtype=torch.float32)*.02*50
                indices = t.floor().long().clamp(max=len(raw["joint_pos"])-2)
                w = (t-indices.float()).clamp(0, 1).unsqueeze(-1)
                q, p = torch.tensor(raw["joint_pos"]), torch.tensor(raw["body_pos_w"][:, 0])
                q, p = (q[indices]*(1-w)+q[indices+1]*w).numpy(), (p[indices]*(1-w)+p[indices+1]*w).numpy()
                qe = float(np.abs(recorded["ref_q"][start:start+length]-q).max())
                pe = float(np.abs(recorded["ref_root_p"][start:start+length]-p).max())
                assert qe < 1e-6 and pe < 1e-6, (name, qe, pe)
                references.append({"motion": name, "frames": length, "max_joint_error": qe, "max_root_error": pe})
    write_json(out / "reference_validation.json", {"status": "PASS", "references": references, "reference_root_height_postprocessing": False})
    execute([sys.executable, str(source / "tools/irmv/render_policy_results.py"), str(trajectory),
        str(out / "plan.json"), str(out)], out / "render.log")
    manifest = json.loads((out / "manifest.json").read_text())
    videos = verify_videos(out, manifest)
    assert digest(checkpoint) == plan["checkpoint_sha256"]
    verify_inputs(run)
    visual_completed = 7-int(visual_evaluation["n_failed"])
    write_json(out / "visualization_validation.json", {"status": "PASS", "videos": videos,
        "visualization_rollouts_completed": visual_completed, "visualization_rollouts_total": 7,
        "formal_full_library_completed": completed, "formal_full_library_rollouts": total,
        "model_and_40_approved_motions_unchanged": True, "reference_frames_synchronized": True,
        "reference_root_height_postprocessing": False, "heldout_evaluation": False})
    old_eval = json.loads((baseline / "eval_train.json").read_text())
    comparison = {"baseline_run": str(baseline), "new_run": str(run),
        "baseline_completion": 1-old_eval["fail_rate"], "new_completion": completed/total,
        "baseline_return": old_eval["norm_return"], "new_return": evaluation["norm_return"],
        "heldout_evaluation": False, "single_seed_training": True,
        "scope": "Historical baseline versus approved v1.2, changed embodiment and retargets; not an isolated causal comparison"}
    write_json(run / "baseline_comparison.json", comparison)
    with (run / "per_motion_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["motion", "mean_return", "completion", "fail_rate", "baseline_return", "baseline_fail_rate"])
        writer.writeheader()
        for name, score in sorted(evaluation["per_clip"].items()):
            fail = evaluation["per_clip_fail_rate"].get(name, 0)
            writer.writerow({"motion": name, "mean_return": score, "completion": 1-fail, "fail_rate": fail,
                "baseline_return": old_eval["per_clip"][name], "baseline_fail_rate": old_eval["per_clip_fail_rate"].get(name, 0)})
    training = json.loads((run / "training_validation.json").read_text())
    parity = json.loads((run / "deploy/irmv_wbc.parity.json").read_text())
    assert parity["status"] == "PASS"
    table = "\n".join(f"| {r['title_zh']} | [{r['seconds']:g} 秒]({r['video']}) | {r['start_s']:g}–{r['start_s']+r['seconds']:g} 秒 |" for r in manifest["clips"])
    (out / "README.zh-CN.md").write_text(
        f"# IRMV {run.name} 最终策略仿真\n\n[视频页面](index.html) · [86 秒合集](final_policy_montage.mp4)\n\n"
        f"使用新训练 `{run.name}` 的 `last.pt`，{run_args['iterations']:,} 次迭代。左灰色为物理仿真，右蓝色为本次批准的重定向参考，25 FPS 原速。\n\n"
        f"全库 40 条动作各三次：完成 {completed}/{total}（{completed/total:.1%}）；七条固定 seed=0、每条一次的完整可视化回放完成 {visual_completed}/7。\n\n"
        "沿用历史基线的动作名和源时间窗口，无重试选优；终止后灰色策略冻结并显示红色标记，参考继续。相机只跟随 XY，保留原始根部高度及朝向。\n\n"
        "| 动作 | 视频 | 原动作时间 |\n|---|---|---|\n"+table+"\n\n全部动作参与训练，不是未见动作或硬件评估。视频通过完整解码及来源核验。\n")
    (run / "RESULTS.zh-CN.md").write_text(
        f"# IRMV {run.name} 全身跟踪训练结果\n\n使用用户授权的 40 条完整 IRMV 参考动作（441,140 帧，50 Hz），"
        f"从头训练 {run_args['iterations']:,} 次、{run_args['num_envs']} 环境、seed={run_args['seed']}。"
        "本体保留 IRMV 连接件并只添加对应 G1 橡胶手，零位掌心相对，25 主动关节、固定颈部；腰 ±20°，双侧前臂 yaw ±135.7°、pitch ±65.7°。\n\n"
        f"40 条动作各 3 次名义物理评估完成 **{completed}/{total}（{completed/total:.1%}）**，平均归一化回报 **{evaluation['norm_return']:.6f}**。"
        f"训练采集 {training['transitions']:,} transitions，训练计时 {training['training_wall_minutes']:.2f} 分钟。"
        f"ONNX 与 PyTorch {parity['cases']} 个样例一致性通过，最大动作误差 {parity['max_absolute_action_error']:.3g}。\n\n"
        f"七条固定可视化完整回放完成 {visual_completed}/7；所有失败均保留展示，不重试选优。\n\n"
        "[视频页面](visualizations/index.html) · [86 秒合集](visualizations/final_policy_montage.mp4) · [训练曲线](training_curves.png) · [逐动作结果](per_motion_results.csv)\n\n"
        "权重 `last.pt`；部署 `deploy/irmv_wbc.onnx` 与配套 YAML。模型和源码冻结在 `inputs/asset_snapshot`、`inputs/source_snapshot`。"
        "全部动作均参与训练；以上是单训练 seed 的库内名义仿真评估，不代表未见动作泛化、真实 Pico 或硬件验证。\n")
    artifacts = ["last.pt", "ckpt_012000.pt", "deploy/irmv_wbc.onnx", "deploy/irmv_wbc.yaml", "deploy/irmv_wbc.parity.json",
        "eval_train.json", "training_validation.json", "training_curves.png", "visualizations/final_policy_montage.mp4",
        "visualizations/index.html", "visualizations/visualization_validation.json", "baseline_comparison.json", "per_motion_results.csv"]
    write_json(run / "final_validation.json", {"status": "PASS", "training_iterations": run_args["iterations"],
        "approved_full_motions": 40, "evaluation_rollouts": total, "completed_rollouts": completed,
        "failed_rollouts": failed, "completion_rate": completed/total, "mean_normalized_return": evaluation["norm_return"],
        "heldout_evaluation": False, "visualization_rollouts_completed": visual_completed, "visualization_rollouts_total": 7,
        "visualization_videos": 8, "onnx_parity": parity, "approved_urdf_sha256": approved["approved_urdf_sha256"],
        "artifacts": {name: {"bytes": (run/name).stat().st_size, "sha256": digest(run/name)} for name in artifacts}})
    print(json.dumps({"status": "PASS", "completion_rate": completed/total, "visualization_completed": visual_completed,
        "visualizations": str(out), "videos": len(videos)}, indent=2))


if __name__ == "__main__":
    main()
