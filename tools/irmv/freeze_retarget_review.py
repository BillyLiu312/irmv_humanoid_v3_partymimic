"""Freeze a concrete retargeting approval request; never start training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset-dir", type=Path, required=True)
    ap.add_argument("--motion-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--revision-report", type=Path, required=True)
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    required = [out / n for n in ("retarget_validation.json", "previous_contact_diagnostics.json",
                                  "all_40_motions_2s_each.json", "source_vs_irmv_examples.json")]
    required.append(args.motion_dir / "manifest.json")
    while args.wait and not all(p.is_file() for p in required):
        time.sleep(3)
    assert all(p.is_file() for p in required)
    validation = json.loads((out / "retarget_validation.json").read_text())
    assert validation["status"] == "PASS_DATA_CONTRACT_AND_LIMITS"
    assert validation["motion_count"] == 40 and not validation["training_started"]
    previous = json.loads((out / "previous_contact_diagnostics.json").read_text())
    old = {r["motion"]: r for r in previous["per_motion"]}
    comparisons = []
    for row in validation["per_motion"]:
        before = old[row["motion"]]
        comparisons.append({"motion": row["motion"],
            "old_self_penetration_over_3cm_fraction": before["self_penetration_over_3cm_fraction"],
            "new_self_penetration_over_3cm_fraction": row["self_penetration_over_3cm_fraction"],
            "self_penetration_fraction_change": row["self_penetration_over_3cm_fraction"]-before["self_penetration_over_3cm_fraction"],
            "old_max_self_penetration_m": before["maximum_self_penetration_m"],
            "new_max_self_penetration_m": row["maximum_self_penetration_m"],
            "old_sole_below_minus_3cm_fraction": before["sole_below_minus_3cm_fraction"],
            "new_sole_below_minus_3cm_fraction": row["sole_below_minus_3cm_fraction"]})
    with (out / "contact_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    videos = []
    for metadata in required[2:4]:
        info = json.loads(metadata.read_text())
        path = out / info["video"]
        probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,nb_frames,codec_name,r_frame_rate:format=duration",
            "-of", "json", str(path)], text=True))
        stream = probe["streams"][0]
        assert (stream["width"], stream["height"], stream["codec_name"]) == (1280, 570, "h264")
        assert stream["r_frame_rate"] == "25/1"
        assert int(stream["nb_frames"]) == round(info["duration_s"]*25)
        assert abs(float(probe["format"]["duration"])-info["duration_s"]) < .1
        for section in info["sections"]:
            assert section["csv_sha256"] == sha(args.motion_dir / (section["source"]+".csv"))
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"], check=True)
        videos.append({"file": path.name, "seconds": info["duration_s"], "frames": int(stream["nb_frames"]),
                       "sha256": sha(path), "complete_decode": "PASS"})
    model_files = {p.relative_to(args.asset_dir).as_posix(): sha(p)
                   for p in sorted(args.asset_dir.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    write(out / "asset_manifest.json", model_files)
    manifest = json.loads((args.motion_dir / "manifest.json").read_text())
    assert manifest["count"] == 40
    # Bind every complete NPZ/CSV to the approval, in addition to the overview.
    for row in manifest["clips"]:
        for ext in ("npz", "csv"):
            assert sha(args.motion_dir / (row["name"]+"."+ext)) == row[ext+"_sha256"]
    target = out / "motions"
    if not target.exists():
        target.symlink_to(args.motion_dir.resolve(), target_is_directory=True)
    sample_count = sum(r["contact_samples"] for r in validation["per_motion"])
    new_fraction = sum(r["contact_samples"]*r["self_penetration_over_3cm_fraction"] for r in validation["per_motion"])/sample_count
    old_fraction = sum(old[r["motion"]]["samples"]*old[r["motion"]]["self_penetration_over_3cm_fraction"] for r in validation["per_motion"])/sample_count
    request = {"status": "PENDING_USER_APPROVAL", "training_authorized": False,
        "approval_scope": "This exact new embodiment and all 40 complete retargeted reference motions",
        "asset_dir": str(args.asset_dir.resolve()), "motion_dir": str(args.motion_dir.resolve()),
        "motion_count": 40, "total_frames": validation["total_frames"], "fps": 50, "active_joints": 25,
        "asset_manifest_sha256": sha(out / "asset_manifest.json"),
        "motion_manifest_sha256": sha(args.motion_dir / "manifest.json"),
        "retarget_validation_sha256": sha(out / "retarget_validation.json"), "videos": videos,
        "contact_sample_count": sample_count, "old_self_penetration_over_3cm_fraction": old_fraction,
        "new_self_penetration_over_3cm_fraction": new_fraction,
        "known_limitations": ["Kinematic references retain self-penetrations; compare per-motion old/new diagnostics and videos",
                              "No new-policy physics evaluation, live Pico capture or hardware validation yet",
                              "Two-second overview per motion does not cover every frame; complete motions are retained"],
        "after_explicit_approval": ["fresh training", "formal physical evaluation and ONNX parity",
                                    "rebuild Pico bundle and recalibrate for new body",
                                    "push both user repositories and publish a new weight release"],
        "automatic_training_or_release": False}
    write(out / "approval_request.json", request)
    subprocess.run([sys.executable, str(ROOT / "tools/irmv/build_review_page.py"), "--out", str(out),
                    "--revision-report", str(args.revision_report.resolve())], check=True)
    lines = ["# IRMV 新本体 retargeting 审批", "", "状态：待用户审批，尚未启动训练。", "",
        "[打开完整审查页](index.html) · [40 条总览，80 秒](all_40_motions_2s_each.mp4) · [重点区间，37.52 秒](source_vs_irmv_examples.mp4)", "",
        f"全部 40 条完整动作重新解算，共 {validation['total_frames']:,} 帧，50 Hz、25 主动关节；没有删帧、动作筛除或额外根部贴地平移。",
        "腰部 ±20°，双侧 forearm_yaw ±135.7°、forearm_pitch ±65.7°。除前臂外保留旧训练版轴方向。G1 固定手已按新安装面重装，使用 donor-only 惯量。", "",
        f"全帧限位最大浮点偏差 {validation['max_limit_excess_rad']:.3g} rad；两个审查视频通过帧数、时长、来源哈希和完整解码验证。",
        f"10 Hz 几何采样中，自穿透超过 3 cm 的采样比例：旧版 {old_fraction:.2%}，新版 {new_fraction:.2%}。这些是运动学诊断，不是策略通过率；完整动作仍有自穿透，详见逐动作结果。", "",
        "[逐动作诊断](per_motion_diagnostics.csv) · [新旧接触比较](contact_comparison.csv) · [限位接近比例](limit_proximity.png) · [完整审批对象及哈希](approval_request.json)", "",
        "审批只针对上述哈希锁定的模型与重定向数据。收到明确批准后才开始训练，再完成新权重评估、Pico bundle、两个仓库推送及 Release。"]
    (out / "README.zh-CN.md").write_text("\n".join(lines)+"\n")
    write(out / "review_validation.json", {"status": "READY_FOR_USER_REVIEW", "data_contract": "PASS",
        "video_validation": videos, "training_started": False, "approval": "PENDING_USER_APPROVAL"})
    print(json.dumps({"status": "READY_FOR_USER_REVIEW", "out": str(out), "videos": videos,
                      "training_started": False}, indent=2))


if __name__ == "__main__":
    main()
