"""Validate an ankle-Kd experiment and render the baseline's fixed motion windows."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def verify_inputs(run, baseline):
    old = json.loads((baseline / "inputs/resolved_parameters.json").read_text())
    new = json.loads((run / "inputs/resolved_parameters.json").read_text())
    changes = []
    for name, params in old["parameters"].items():
        for key, value in params.items():
            if new["parameters"][name][key] != value:
                changes.append(dict(joint=name, field=key, before=value,
                                    after=new["parameters"][name][key]))
    expected = {f"{side}_ankle_{axis}" for side in ("left", "right") for axis in ("pitch", "roll")}
    assert {row["joint"] for row in changes} == expected and len(changes) == 4, changes
    assert all(row["field"] == "damping" and row["before"] == 2 and row["after"] == 1 for row in changes)
    for key in ("joint_names", "fixed_joints", "initial_root_height_m", "collision_model", "tracked_bodies"):
        assert old[key] == new[key], key
    old_args = json.loads((baseline / "args.json").read_text())
    new_args = json.loads((run / "args.json").read_text())
    differences = {key: [value, new_args.get(key)] for key, value in old_args.items()
                   if key != "log_dir" and new_args.get(key) != value}
    assert not differences, differences
    assert new_args["resume"] is None and new_args["init"] is None
    for row in json.loads((run / "source_manifest.json").read_text()):
        if row["path"].startswith(("src/partymimic/", "assets/irmv_humanoid/")):
            assert digest(ROOT / row["path"]) == row["sha256"], row["path"]
    old_motions = json.loads((baseline / "inputs/motions.json").read_text())
    motions = json.loads((run / "inputs/motions.json").read_text())
    assert motions == old_motions and len(motions) == 40
    motion_dir = Path(new_args["motion_dir"])
    for row in motions:
        assert digest(motion_dir / row["name"]) == row["sha256"], row["name"]
    hand = ROOT / "assets/irmv_humanoid/config/hand_replacement.json"
    if hand.is_file():
        assert new["hand_replacement_sha256"] == digest(hand)
        assert json.loads(hand.read_text())["kind"] == "g1_rubber_hand_assembly"
    return new_args, changes


def verify_videos(out, manifest):
    results = []
    for item in manifest["clips"] + [dict(video="final_policy_montage.mp4", seconds=sum(r["seconds"] for r in manifest["clips"]))]:
        path = out / item["video"]
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,nb_frames,codec_name:format=duration", "-of", "json", str(path)], text=True))
        stream = probe["streams"][0]
        assert (stream["width"], stream["height"], stream["codec_name"]) == (1280, 608, "h264")
        assert int(stream["nb_frames"]) == round(item["seconds"] * 25)
        assert abs(float(probe["format"]["duration"]) - item["seconds"]) < 0.1
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"], check=True)
        results.append(dict(file=path.name, seconds=item["seconds"], bytes=path.stat().st_size,
                            frames=int(stream["nb_frames"]), decode="PASS", sha256=digest(path)))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--baseline-run", type=Path, required=True)
    ap.add_argument("--reuse-recording", action="store_true", help="Continue postprocessing the existing fixed-seed recording")
    args = ap.parse_args()
    run, baseline = args.run_dir.resolve(), args.baseline_run.resolve()
    state = json.loads((run / "pipeline_status.json").read_text())

    def status(stage, **extra):
        state.pop("error", None)
        state.update(stage=stage, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)
        write_json(run / "pipeline_status.json", state)
        write_json(ROOT / "reports/irmv/run_status.json", state)
        print(json.dumps(state, ensure_ascii=False), flush=True)

    try:
        status("preparing_visualizations")
        write_json(run / "postprocessing_source_manifest.json", [
            dict(path=str(p.relative_to(ROOT)), sha256=digest(p))
            for p in sorted((ROOT / "tools/irmv").glob("*.py"))])
        run_args, changes = verify_inputs(run, baseline)
        hand_path = ROOT / "assets/irmv_humanoid/config/hand_replacement.json"
        hand_replacement = json.loads(hand_path.read_text()) if hand_path.is_file() else None
        variant = "G1 固定橡胶手、踝关节 Kd=1" if hand_replacement else "踝关节 Kd=1"
        write_json(run / "config_changes.json", dict(baseline_run=str(baseline), changes=changes,
                   hand_replacement=hand_replacement,
                   training_hyperparameters_unchanged=True, motions_unchanged=True, initialization="fresh"))
        snapshot = run / "inputs/asset_snapshot"
        if not snapshot.exists():
            shutil.copytree(ROOT / "assets/irmv_humanoid", snapshot)
        evaluation = json.loads((run / "eval_train.json").read_text())
        total = len(evaluation["per_clip"]) * 3
        failed = int(evaluation["n_failed"])
        completed = total - failed
        out = run / "visualizations"
        out.mkdir(exist_ok=True)
        if args.reuse_recording:
            previous_plan = json.loads((out / "plan.json").read_text())
            assert previous_plan["checkpoint_sha256"] == digest(run / "last.pt")
            assert previous_plan["rollout_seed"] == 0 and previous_plan["rollout_repeats"] == 1
            assert (out / "trajectory.npz").is_file() and (out / "rollout_evaluation.json").is_file()
        old_plan = json.loads((baseline / "visualizations/plan.json").read_text())
        clips = [dict(row) for row in old_plan["clips"]]
        for row in clips:
            row.pop("window_note", None)
            if row["slug"] == "07_jumps":
                row["title_zh"] = "跳跃"
        checkpoint = run / "last.pt"
        checkpoint_hash = digest(checkpoint)
        motion_dir = Path(run_args["motion_dir"])
        plan = dict(run_dir=str(run), checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash,
                    motion_dir=str(motion_dir), iterations=run_args["iterations"], rollout_seed=0,
                    rollout_repeats=1, heldout=False, baseline_run=str(baseline),
                    formal_full_library_completion_rate=completed / total,
                    formal_completed_rollouts=completed, formal_evaluation_rollouts=total,
                    selection_note="Same seven motions and windows as baseline; fixed seed 0, one rollout, no retries.",
                    clips=clips)
        subset = out / "motions"
        subset.mkdir(exist_ok=True)
        for row in clips:
            dest = subset / (row["motion"] + ".npz")
            if not dest.exists():
                dest.symlink_to((motion_dir / dest.name).resolve())
        write_json(out / "plan.json", plan)
        write_json(out / "selection.json", dict(baseline_plan=str(baseline / "visualizations/plan.json"), clips=clips))
        write_json(out / "input_validation.json", dict(status="PASS", approved_motions=40,
                   checkpoint_sha256=checkpoint_hash, motion_hashes_match_baseline=True, parameter_changes=changes))
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src") + ":" + os.environ.get("PYTHONPATH", ""),
                   OMP_NUM_THREADS="4", MUJOCO_GL="egl", PYTHONUNBUFFERED="1")

        def execute(command, log):
            with log.open("w") as stream:
                subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

        status("recording_visualization_rollouts")
        trajectory = out / "trajectory.npz"
        if not args.reuse_recording:
            execute([sys.executable, "-m", "partymimic.evaluate", "--robot", "irmv", "--run_dir", str(run),
                     "--ckpt", str(checkpoint), "--motion_dir", str(subset), "--seed", "0", "--repeats", "1",
                     "--record", str(trajectory), "--out", str(out / "rollout_evaluation.json")], out / "rollout.log")
        plan["visualization_rollout_evaluation"] = json.loads((out / "rollout_evaluation.json").read_text())
        write_json(out / "plan.json", plan)
        with np.load(trajectory) as recorded:
            import torch

            names = recorded["names"].tolist()
            assert len(names) == 7 and recorded["root_p"].shape[1] == 7
            assert all(np.isfinite(recorded[key]).all() for key in ("root_p", "root_quat", "q", "ref_root_p", "ref_q"))
            references = []
            for i, name in enumerate(names):
                begin, length = int(recorded["clip_start"][i]), int(recorded["clip_len"][i])
                with np.load(motion_dir / (name + ".npz")) as raw:
                    assert raw["fps"].size == 1 and float(raw["fps"].reshape(-1)[0]) == 50.0
                    # Match MotionLib's float32 resampling, including its sub-frame rounding.
                    t = torch.arange(length, dtype=torch.float32) * 0.02 * 50.0
                    indices = t.floor().long().clamp(max=len(raw["joint_pos"]) - 2)
                    weight = (t - indices.float()).clamp(0, 1).unsqueeze(-1)
                    q = torch.tensor(raw["joint_pos"], dtype=torch.float32)
                    p = torch.tensor(raw["body_pos_w"][:, 0], dtype=torch.float32)
                    q = (q[indices] * (1-weight) + q[indices+1] * weight).numpy()
                    p = (p[indices] * (1-weight) + p[indices+1] * weight).numpy()
                    q_error = float(np.abs(recorded["ref_q"][begin:begin+length] - q).max())
                    p_error = float(np.abs(recorded["ref_root_p"][begin:begin+length] - p).max())
                    assert q_error < 1e-6 and p_error < 1e-6, (name, q_error, p_error)
                    references.append(dict(motion=name, frames=length, max_joint_error=q_error, max_root_error=p_error))
        write_json(out / "reference_validation.json", dict(status="PASS", references=references,
                   reference_root_height_postprocessing=False))
        status("rendering_visualizations")
        execute([sys.executable, "tools/irmv/render_policy_results.py", str(trajectory),
                 str(out / "plan.json"), str(out)], out / "render.log")
        manifest = json.loads((out / "manifest.json").read_text())
        videos = verify_videos(out, manifest)
        assert digest(checkpoint) == checkpoint_hash
        verify_inputs(run, baseline)
        visual_completed = 7 - int(plan["visualization_rollout_evaluation"]["n_failed"])
        write_json(out / "visualization_validation.json", dict(status="PASS", videos=videos,
                   checkpoint_and_40_approved_motions_unchanged=True,
                   visualization_rollouts_completed=visual_completed, visualization_rollouts_total=7,
                   formal_full_library_completed=completed, formal_full_library_rollouts=total,
                   heldout_evaluation=False, reference_frames_synchronized=True,
                   reference_root_height_postprocessing=False))
        table = "\n".join(f"| {r['title_zh']} | [{r['seconds']:g} 秒]({r['video']}) | {r['start_s']:g}–{r['start_s']+r['seconds']:g} 秒 |"
                          for r in manifest["clips"])
        (out / "README.zh-CN.md").write_text(
            f"# IRMV {variant}控制器可视化\n\n[播放全部视频](index.html) · [86 秒合集](final_policy_montage.mp4)\n\n"
            f"检查点：`{run.name}/last.pt`，从头训练 {run_args['iterations']:,} 轮。左右踝 pitch、roll 的 Kd 均为 1，"
            f"本体变体：{variant}；训练参数与基线一致。左灰为物理仿真，右蓝为参考，25 FPS 原速播放。\n\n"
            f"全库正式评估完成 {completed}/{total}（{completed/total:.1%}）；固定 seed=0 的七条完整可视化回放完成 {visual_completed}/7。"
            "动作和截取窗口与基线相同，无重试选优。全部动作参与训练，未进行独立测试集评估。\n\n"
            "| 动作 | 视频 | 原动作时间 |\n|---|---|---|\n" + table + "\n\n"
            "视频已通过完整解码检查；根部高度与朝向未作后处理。若策略提前终止，左侧冻结并显示终止时刻。\n")
        old_eval = json.loads((baseline / "eval_train.json").read_text())
        comparison = dict(baseline_run=str(baseline), new_run=str(run), parameter_changes=changes,
                          hand_replacement=hand_replacement,
                          baseline_completion=1-old_eval["fail_rate"], new_completion=completed/total,
                          baseline_return=old_eval["norm_return"], new_return=evaluation["norm_return"],
                          heldout_evaluation=False, single_seed_training=True)
        write_json(run / "baseline_comparison.json", comparison)
        with (run / "per_motion_results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["motion", "mean_return", "completion", "fail_rate",
                                                        "baseline_return", "baseline_fail_rate"])
            writer.writeheader()
            for name, score in sorted(evaluation["per_clip"].items()):
                fail = evaluation["per_clip_fail_rate"].get(name, 0.0)
                writer.writerow(dict(motion=name, mean_return=score, completion=1-fail, fail_rate=fail,
                                     baseline_return=old_eval["per_clip"][name],
                                     baseline_fail_rate=old_eval["per_clip_fail_rate"].get(name, 0.0)))
        (run / "RESULTS.zh-CN.md").write_text(
            f"# IRMV {variant}训练结果\n\n左右踝 pitch、roll 的 Kd 从 2 改为 1；本体变体：{variant}。40 条完整 raw_v2 动作、"
            f"seed=0 和训练超参数保持不变。从头训练 {run_args['iterations']:,} 次，4096 并行环境。\n\n"
            "| 指标 | 原版 IRMV 手、Kd=2 | 新版 |\n|---|---:|---:|\n"
            f"| 完成率 | {1-old_eval['fail_rate']:.1%} | {completed/total:.1%}（{completed}/{total}） |\n"
            f"| 平均归一化回报 | {old_eval['norm_return']:.6f} | {evaluation['norm_return']:.6f} |\n\n"
            "以上是训练库内 40 条动作各 3 次的名义物理评估，单个训练 seed；不代表未见动作泛化或硬件验证。\n\n"
            "[视频页面](visualizations/index.html) · [86 秒合集](visualizations/final_policy_montage.mp4) · "
            "[训练曲线](training_curves.png) · [完整评估](eval_train.json)\n\n"
            "权重：`last.pt`；部署：`deploy/irmv_wbc.onnx`、`deploy/irmv_wbc.yaml`。"
            "本次资产完整副本位于 `inputs/asset_snapshot/`，参数改动见 `config_changes.json`。\n")
        artifacts = ["last.pt", "ckpt_012000.pt", "deploy/irmv_wbc.onnx", "deploy/irmv_wbc.yaml",
                     "deploy/irmv_wbc.parity.json", "eval_train.json", "training_validation.json", "training_curves.png",
                     "visualizations/final_policy_montage.mp4", "visualizations/index.html",
                     "visualizations/visualization_validation.json", "baseline_comparison.json", "per_motion_results.csv"]
        parity = json.loads((run / "deploy/irmv_wbc.parity.json").read_text())
        assert parity["status"] == "PASS"
        write_json(run / "final_validation.json", dict(status="PASS", training_iterations=12000,
                   approved_full_motions=40, evaluation_rollouts=total, completed_rollouts=completed,
                   failed_rollouts=failed, completion_rate=completed/total,
                   mean_normalized_return=evaluation["norm_return"], heldout_evaluation=False,
                   parameter_changes=changes, hand_replacement=hand_replacement,
                   visualization_videos=8, onnx_parity=parity,
                   artifacts={rel: dict(bytes=(run/rel).stat().st_size, sha256=digest(run/rel)) for rel in artifacts}))
        status("complete", completed_rollouts=completed, evaluation_rollouts=total,
               completion_rate=completed/total, visualization_dir=str(out), validation="PASS")
    except Exception as error:
        status("visualization_failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
