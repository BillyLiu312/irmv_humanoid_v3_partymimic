"""Verify and present fresh retargets of an explicitly approved robot model.

The result is a motion/video review request. This entry point never trains,
changes an active robot model, pushes repositories, or releases weights.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    approved = json.loads((out / "model_approval.json").read_text())
    asset = Path(approved["asset_dir"])
    motions = Path(approved["motion_dir"])
    presets = Path(approved["presets_root"])
    required = [out / name for name in ("retarget_validation.json", "all_40_motions_2s_each.json",
                                        "source_vs_irmv_examples.json")]
    required.append(motions / "manifest.json")
    while args.wait and not all(p.is_file() for p in required):
        time.sleep(3)
    assert all(p.is_file() for p in required)
    assert approved["model_review"] == "APPROVED_BY_USER" and not approved["training_authorized"]
    assert sha(asset / "urdf/irmv_humanoid_train.urdf") == approved["approved_urdf_sha256"]
    assert sha(out / "approved_asset_manifest.json") == approved["asset_manifest_sha256"]
    asset_files = json.loads((out / "approved_asset_manifest.json").read_text())
    assert all(sha(asset / name) == digest for name, digest in asset_files.items())
    validation = json.loads(required[0].read_text())
    assert validation["status"] == "PASS_DATA_CONTRACT_AND_LIMITS"
    assert validation["motion_count"] == 40 and validation["active_joints"] == 25
    assert not validation["training_started"] and validation["no_source_frames_removed"]
    source_rows = json.loads((out / "source_motion_hashes.json").read_text())
    sources = {r["name"].removesuffix(".csv"): r for r in source_rows}
    assert len(sources) == 40
    assert all(sha(ROOT / "data/r2r_input/lafan" / r["name"]) == r["sha256"] for r in source_rows)
    manifest = json.loads((motions / "manifest.json").read_text())
    assert manifest["count"] == 40 and {r["name"] for r in manifest["clips"]} == sources.keys()
    model_ids = set()
    for row in manifest["clips"]:
        assert row["source_sha256"] == sources[row["name"]]["sha256"]
        assert sha(motions / (row["name"] + ".npz")) == row["npz_sha256"]
        assert sha(motions / (row["name"] + ".csv")) == row["csv_sha256"]
        assert sha(asset / "config/resolved_parameters.json") == row["resolved_parameters_sha256"]
        assert sha(presets / "irmv/robot.yaml") == row["robot_config_sha256"]
        assert sha(presets / "irmv/r2r_calibration_g1.yaml") == row["calibration_sha256"]
        assert row["root_xyz_exactly_preserved"]
        assert all(sha(Path(name)) == digest for name, digest in row["target_model_dependencies"].items())
        identity = hashlib.sha256(json.dumps(row["target_model_dependencies"], sort_keys=True).encode()).hexdigest()
        assert identity == row["target_model_sha256"]
        model_ids.add(identity)
    assert len(model_ids) == 1
    videos = []
    for metadata in required[1:3]:
        info = json.loads(metadata.read_text())
        path = out / info["video"]
        assert info["train_urdf_sha256"] == approved["approved_urdf_sha256"]
        assert info["train_mjcf_sha256"] == sha(asset / "mjcf/irmv_humanoid_train.xml")
        assert Path(info["asset_dir"]) == asset
        assert not info["root_postprocessing"] and not info["physics"]
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,nb_frames,codec_name,r_frame_rate:format=duration", "-of", "json", str(path)], text=True))
        stream = probe["streams"][0]
        assert (stream["width"], stream["height"], stream["codec_name"], stream["r_frame_rate"]) == (1280, 570, "h264", "25/1")
        assert int(stream["nb_frames"]) == round(info["duration_s"]*25)
        assert abs(float(probe["format"]["duration"])-info["duration_s"]) < .1
        for section in info["sections"]:
            assert section["csv_sha256"] == sha(motions / (section["source"] + ".csv"))
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"], check=True)
        videos.append({"file": path.name, "seconds": info["duration_s"], "frames": int(stream["nb_frames"]),
                       "bytes": path.stat().st_size, "sha256": sha(path), "full_decode": "PASS",
                       "approved_model_identity": "PASS", "source_time_identity": "PASS"})
    previous = json.loads((out / "previous_contact_diagnostics.json").read_text())
    old = {r["motion"]: r for r in previous["per_motion"]}
    baseline_identity = json.loads((out / "baseline_comparison_provenance.json").read_text())
    assert sha(out / "previous_contact_diagnostics.json") == baseline_identity["diagnostics_sha256"]
    comparisons = []
    for row in validation["per_motion"]:
        prior = old[row["motion"]]
        assert prior["samples"] == row["contact_samples"]
        comparisons.append({"motion": row["motion"],
            "historical_self_penetration_over_3cm_fraction": prior["self_penetration_over_3cm_fraction"],
            "v1_2_self_penetration_over_3cm_fraction": row["self_penetration_over_3cm_fraction"],
            "historical_max_self_penetration_m": prior["maximum_self_penetration_m"],
            "v1_2_max_self_penetration_m": row["maximum_self_penetration_m"],
            "historical_sole_below_minus_3cm_fraction": prior["sole_below_minus_3cm_fraction"],
            "v1_2_sole_below_minus_3cm_fraction": row["sole_below_minus_3cm_fraction"]})
    with (out / "contact_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0])); writer.writeheader(); writer.writerows(comparisons)
    count = sum(r["contact_samples"] for r in validation["per_motion"])
    contact_fraction = sum(r["contact_samples"]*r["self_penetration_over_3cm_fraction"] for r in validation["per_motion"])/count
    historical_fraction = sum(old[r["motion"]]["samples"]*old[r["motion"]]["self_penetration_over_3cm_fraction"] for r in validation["per_motion"])/count
    if not (out / "motions").exists():
        (out / "motions").symlink_to(motions, target_is_directory=True)
    model_review = asset.parent
    rel_model = Path(os.path.relpath(model_review, out)).as_posix()
    metadata = [json.loads(p.read_text()) for p in required[1:3]]

    def chapters(info, player):
        return "\n".join(f'<button data-player="{player}" data-start="{r["video_start_s"]}">{r["index"]:02d} '
            f'{html.escape(r["source"])}<small>源时间 {r["source_start_s"]:.2f}–{r["source_end_s"]:.2f} 秒</small></button>' for r in info["sections"])

    downloads = "\n".join(f'<li>{html.escape(r["name"])}：<a href="motions/{r["name"]}.npz">完整 NPZ</a> · '
                           f'<a href="motions/{r["name"]}.csv">完整 CSV</a></li>' for r in manifest["clips"])
    issues = sorted(validation["per_motion"], key=lambda r: r["self_penetration_over_3cm_fraction"], reverse=True)[:6]
    issue_table = "\n".join(f'<tr><td>{html.escape(r["motion"])}</td><td>{r["self_penetration_over_3cm_fraction"]:.1%}</td>'
        f'<td>{r["maximum_self_penetration_m"]*100:.1f} cm</td><td>{r["waist_within_half_degree_of_limit_fraction"]:.1%}</td></tr>' for r in issues)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IRMV v1.2 重定向视频审查</title><style>body{{font:16px system-ui,sans-serif;max-width:1280px;margin:28px auto;padding:0 18px;background:#f4f6f8;color:#1e293b;line-height:1.65}}h1{{font-size:28px}}.card{{background:white;padding:22px;margin:20px 0;border-radius:12px}}video,img{{width:100%;border-radius:7px}}.chapters{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:7px;margin-top:12px}}button{{text-align:left;padding:10px;background:#fff;border:1px solid #ccd6df;border-radius:6px;cursor:pointer}}button:hover{{background:#edf4fa}}small{{display:block;color:#64748b}}a{{color:#21618c}}table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;padding:7px;border-bottom:1px solid #d9e1e8}}label{{display:block;margin-top:10px}}code{{word-break:break-all}}</style>
<h1>IRMV v1.2 重定向视频审查</h1>
<div class="card"><strong>模型已获你批准，本轮动作结果待你审查；尚未开始训练。</strong>
<p>全部 40 条完整动作重新解算，共 {validation['total_frames']:,} 帧、50 Hz、25 主动关节。左边为 G1 来源参考，右边为你确认的 v1.2 IRMV。
使用 IRMV 原连接件与左右匹配的 G1 橡胶手，掌心相对、拇指朝上，手掌安装 rpy 为零。连接件和橡胶手的质量惯量均保留，未加入 G1 腕部支架。</p>
<p>腰部 ±20°，双侧 forearm_yaw ±135.7°、forearm_pitch ±65.7°；其他参数沿用已确认模型。双肘标定 0°。
保存全部帧，不筛选动作、不增加根部贴地平移、不添加脚部稳定后处理。这些视频是运动学播放，不是控制器物理回放。</p>
<p><a href="{rel_model}/candidate_asset/urdf/irmv_humanoid_train.urdf">已批准 URDF</a> · <a href="{rel_model}/index.html">模型安装审查</a> ·
<a href="model_approval.json">模型批准记录</a> · <a href="approval_request.json">当前动作审批对象及哈希</a></p></div>
<div class="card"><h2>40 条动作总览 · 80 秒</h2><p>按名称排序，每条取完整动作中间连续 2 秒，无质量筛选。概览不覆盖全部动作帧；原始完整 CSV/NPZ 均保留。</p>
<video id="overview" controls preload="metadata" src="all_40_motions_2s_each.mp4"></video>
<label>播放速度 <select data-player="overview"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label>
<div class="chapters">{chapters(metadata[0], 'overview')}</div></div>
<div class="card"><h2>重点区间 · 37.52 秒</h2><p>沿用之前讨论的行走/蹲伏、格斗、起身源时间，便于直接比较。本次不改变模型世界高度，底部标注真实参考足底高度。</p>
<video id="examples" controls preload="metadata" src="source_vs_irmv_examples.mp4"></video>
<label>播放速度 <select data-player="examples"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label>
<div class="chapters">{chapters(metadata[1], 'examples')}</div></div>
<div class="card"><h2>数据、限位与接触诊断</h2><p>全部帧通过顺序、有限值、四元数、帧数和限位检查，最大限位浮点偏差为 {validation['max_limit_excess_rad']:.3g} rad。
每 5 帧（10 Hz）采样检查手、足底和自穿透；自穿透超过 3 cm 的采样比例为 {contact_fraction:.2%}。历史 2026-12-02 参考为 {historical_fraction:.2%}，两版有多项模型及限位变化，此比较不是单变量实验。</p>
<p>仍有局部自穿透，以下按新版出现比例列出前六条，供你结合视频判读。脚离地也可能来自跳跃或爬行，不能单凭足底高度判断动作失败。</p>
<table><tr><th>动作</th><th>自穿透 &gt;3 cm 比例</th><th>最大深度</th><th>腰部距限位 ≤0.5°</th></tr>{issue_table}</table>
<p><a href="per_motion_diagnostics.csv">全部逐动作诊断</a> · <a href="contact_comparison.csv">历史参考对比</a> · <a href="retarget_validation.json">完整验证</a> · <a href="review_validation.json">视频验证</a></p>
<img src="limit_proximity.png" alt="40 条动作接近腰部与前臂限位的帧比例" style="max-width:900px">
<details><summary>下载 40 条完整动作</summary><ul>{downloads}</ul></details></div>
<p><a href="all_40_motions_2s_each.csv">总览时间索引</a> · <a href="source_vs_irmv_examples.csv">重点区间时间索引</a> · <a href="README.zh-CN.md">说明</a></p>
<script>document.querySelectorAll('button[data-start]').forEach(b=>b.onclick=()=>{{const v=document.getElementById(b.dataset.player);v.currentTime=Number(b.dataset.start);v.play();v.scrollIntoView({{behavior:'smooth',block:'center'}});}});document.querySelectorAll('select').forEach(s=>s.onchange=()=>{{document.getElementById(s.dataset.player).playbackRate=Number(s.value);}});</script></html>'''
    (out / "index.html").write_text(page)
    request = {"status": "PENDING_USER_MOTION_REVIEW", "model_review": "APPROVED_BY_USER",
        "approved_urdf": approved["approved_urdf"], "approved_urdf_sha256": approved["approved_urdf_sha256"],
        "approved_asset_manifest_sha256": approved["asset_manifest_sha256"],
        "motion_count": 40, "total_frames": validation["total_frames"], "fps": 50, "active_joints": 25,
        "motion_dir": str(motions), "motion_manifest_sha256": sha(motions / "manifest.json"),
        "target_model_sha256": next(iter(model_ids)), "retarget_validation_sha256": sha(required[0]),
        "videos": videos, "contact_sample_count": count, "self_penetration_over_3cm_fraction": contact_fraction,
        "historical_self_penetration_over_3cm_fraction": historical_fraction,
        "known_limitations": ["Unfiltered kinematic references retain local self-penetrations", "Short overview does not cover every frame",
                              "No trained-controller physics, live Pico or hardware evaluation"],
        "training_authorized": False, "training_started": False, "automatic_training_or_release": False}
    write(out / "approval_request.json", request)
    write(out / "review_validation.json", {"status": "READY_FOR_USER_REVIEW", "data_contract": "PASS",
        "approved_model_identity": "PASS", "complete_source_set_and_hashes": "PASS", "videos": videos,
        "motion_acceptance": "PENDING_USER_MOTION_REVIEW", "training_started": False})
    (out / "README.zh-CN.md").write_text(
        "# IRMV v1.2 重定向视频审查\n\n模型已获用户批准；新动作待用户审查，未启动训练。\n\n"
        "[打开审查页](index.html) · [40 条总览，80 秒](all_40_motions_2s_each.mp4) · [重点区间，37.52 秒](source_vs_irmv_examples.mp4)\n\n"
        f"全部 40 条完整动作重新解算，共 {validation['total_frames']:,} 帧，50 Hz，25 主动关节。使用批准的 v1.2 连接件与左右匹配 G1 橡胶手，无额外手部旋转。\n\n"
        "双肘零位标定，不筛除或截断完整动作，不添加根部贴地平移或脚部稳定后处理。视频左侧 G1 来源、右侧 IRMV，同一源时间、25 FPS。\n\n"
        f"全帧数据与限位检查通过；最大限位偏差 {validation['max_limit_excess_rad']:.3g} rad。视频模型和源时间哈希、分辨率、帧率、时长、帧数及完整解码验证通过。\n\n"
        f"10 Hz 几何采样中，自穿透超过 3 cm 的采样比例为 {contact_fraction:.2%}（历史参考 {historical_fraction:.2%}）；这不是策略完成率或硬件验证。局部穿透保留并报告，未作质量筛选。\n\n"
        "[全部诊断](per_motion_diagnostics.csv) · [历史参考比较](contact_comparison.csv) · [审批对象](approval_request.json) · [验证](review_validation.json)\n\n"
        "等用户审查本次视频后再继续。此流程不启动训练、推送仓库或发布。\n")
    active = ROOT / "assets/irmv_humanoid/urdf/irmv_humanoid_train.urdf"
    assert sha(active) == approved["previous_active_asset_sha256"]
    print(json.dumps({"status": "READY_FOR_USER_REVIEW", "review_page": str(out / "index.html"),
                      "motion_count": 40, "total_frames": validation["total_frames"], "videos": videos,
                      "training_started": False}, indent=2))


if __name__ == "__main__":
    main()
