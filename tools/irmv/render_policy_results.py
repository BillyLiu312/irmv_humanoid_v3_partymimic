"""Render recorded policy rollouts beside unmodified references, at source speed.

The recording must come from partymimic.evaluate --record, with one repeat.
Each camera follows its robot in XY only; root height and orientation are preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from partymimic.robot import get_robot


def render_model(robot):
    path = Path(robot.mjcf_path)
    xml = ET.parse(path).getroot()
    compiler = xml.find("compiler")
    compiler.set("meshdir", str((path.parent / compiler.get("meshdir", ".")).resolve()))
    assets = xml.find("asset")
    ET.SubElement(assets, "texture", name="results_grid", type="2d", builtin="checker",
                  rgb1="0.94 0.95 0.96", rgb2="0.84 0.86 0.89", width="512", height="512")
    ET.SubElement(assets, "material", name="results_floor", texture="results_grid",
                  texrepeat="2 2", reflectance="0.05")
    ET.SubElement(assets, "texture", name="results_sky", type="skybox", builtin="gradient",
                  rgb1="0.97 0.98 0.99", rgb2="0.79 0.84 0.9", width="256", height="256")
    world = xml.find("worldbody")
    ET.SubElement(world, "geom", name="results_floor", type="plane", size="0 0 0.05",
                  material="results_floor", contype="0", conaffinity="0", group="0")
    ET.SubElement(world, "light", pos="0 0 6", dir="0 0 -1", directional="true",
                  diffuse="0.8 0.8 0.8")
    visual = xml.find("visual")
    if visual is None:
        visual = ET.SubElement(xml, "visual")
    global_ = visual.find("global")
    if global_ is None:
        global_ = ET.SubElement(visual, "global")
    global_.set("offwidth", "1920")
    global_.set("offheight", "1080")
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.55
    return model


def font(size):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trajectory", type=Path)
    ap.add_argument("plan", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--robot", default="irmv")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    if 50 % args.fps:
        raise ValueError("Output fps must divide the 50 Hz simulation rate")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "thumbs").mkdir(exist_ok=True)
    with np.load(args.trajectory) as raw:
        d = {k: raw[k] for k in raw.files}
    names = list(d["names"])
    if d["root_p"].shape[1] != len(names):
        raise ValueError("Expected exactly one rollout per motion")
    plan = json.loads(args.plan.read_text())
    robot = get_robot(args.robot)
    model = render_model(robot)
    if model.nq != 7 + robot.num_joints:
        raise ValueError("Model/recording joint contract mismatch")
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0  # collision hulls are not the visual meshes
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation = 2.9, -15
    visual_geoms = model.geom_group == 2
    colors = (np.array([0.63, 0.66, 0.71, 1.0]), np.array([0.12, 0.43, 0.86, 1.0]))
    f_title, f_panel, f_small, f_footer = font(22), font(19), font(16), font(13)
    rows = []
    for i, item in enumerate(plan["clips"]):
        c = names.index(item["motion"])
        start = float(item["start_s"])
        seconds = float(item["seconds"])
        begin = int(round(start * 50))
        end = begin + int(round(seconds * 50))
        clip_start = int(d["clip_start"][c])
        clip_len = int(d["clip_len"][c])
        if begin < 0 or end > clip_len - 1 or end > d["root_p"].shape[0]:
            raise ValueError(f"Window beyond source/recording: {item}")
        dead = np.flatnonzero(~d["alive"][:, c])
        terminal = int(dead[0]) if len(dead) else None
        # A successful shorter clip is also inactive later; only early termination is a failure.
        failed = terminal is not None and terminal < clip_len - 1
        stop = terminal if failed else None
        initial_R = d["ref_root_R"][clip_start + begin]
        cam.azimuth = float(np.degrees(np.arctan2(initial_R[1, 0], initial_R[0, 0])) + 135)
        dest = out / f"{item['slug']}.mp4"
        ff = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "1280x608", "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264",
            "-threads", "4", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(dest)], stdin=subprocess.PIPE)
        frame_ids = list(range(begin, end, 50 // args.fps))
        for frame_no, t in enumerate(frame_ids):
            frozen = stop is not None and t >= stop
            actual_t = stop if frozen else t
            ref_f = clip_start + t
            canvas = Image.new("RGB", (1280, 608), (246, 248, 251))
            for panel in (0, 1):
                if panel == 0:
                    data.qpos[:3] = d["root_p"][actual_t, c]
                    data.qpos[3:7] = d["root_quat"][actual_t, c]
                    data.qpos[7:] = d["q"][actual_t, c]
                else:
                    data.qpos[:3] = d["ref_root_p"][ref_f]
                    mujoco.mju_mat2Quat(data.qpos[3:7], d["ref_root_R"][ref_f].reshape(-1).astype(np.float64))
                    data.qpos[7:] = d["ref_q"][ref_f]
                model.geom_rgba[visual_geoms] = colors[panel]
                mujoco.mj_kinematics(model, data)
                cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.65]
                renderer.update_scene(data, camera=cam, scene_option=opt)
                canvas.paste(Image.fromarray(renderer.render()), (panel * 640, 84))
            draw = ImageDraw.Draw(canvas)
            draw.text((18, 13), f"{i+1:02d}  {item['title']}  /  {item['motion']}", font=f_title, fill=(27, 39, 57))
            draw.text((1030, 16), f"Source t = {t / 50:6.2f} s", font=f_small, fill=(55, 68, 85))
            draw.rectangle((0, 52, 639, 83), fill=(224, 229, 236))
            draw.rectangle((640, 52, 1279, 83), fill=(220, 232, 250))
            draw.text((18, 56), "FINAL POLICY - physics rollout", font=f_panel, fill=(35, 47, 64))
            draw.text((658, 56), "RETARGETED REFERENCE", font=f_panel, fill=(24, 78, 159))
            draw.line((640, 52, 640, 564), fill=(146, 158, 176), width=2)
            if frozen:
                message = f"TERMINATED at {stop / 50:.2f} s - policy frozen"
                draw.rectangle((12, 98, 620, 136), fill=(183, 57, 31))
                draw.text((22, 106), message, font=f_panel, fill="white")
            draw.text((18, 569), f"last.pt  |  {plan['iterations']:,} iterations  |  1x speed  |  Nominal simulation", font=f_small, fill=(37, 52, 73))
            draw.text((18, 590), "Both cameras follow XY independently; original root height and orientation are preserved.", font=f_footer, fill=(74, 86, 101))
            if frame_no == len(frame_ids) // 2:
                canvas.save(out / "thumbs" / f"{item['slug']}.jpg", quality=92)
            ff.stdin.write(np.asarray(canvas).tobytes())
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {dest}")
        row = dict(item, video=dest.name, fps=args.fps, nframes=len(frame_ids),
                   rollout_failed=failed, termination_s=None if stop is None else stop / 50,
                   clip_duration_s=clip_len / 50)
        rows.append(row)
        print(json.dumps(row), flush=True)
    renderer.close()
    listing = out / "concat.txt"
    listing.write_text("".join(f"file '{r['video']}'\n" for r in rows))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", "-movflags", "+faststart", str(out / "final_policy_montage.mp4")], check=True)
    provenance = dict(plan, clips=rows, trajectory=str(args.trajectory.resolve()),
                      trajectory_sha256=hashlib.sha256(args.trajectory.read_bytes()).hexdigest(),
                      comparison="Independent XY-following cameras; no root height/orientation adjustment; 1x source speed",
                      post_termination="Policy freezes at recorded termination; reference continues; red badge shown")
    (out / "manifest.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    cards = ['<article><h2>全部片段合集</h2><video controls preload="metadata" src="final_policy_montage.mp4"></video></article>']
    for row in rows:
        desc = f"原动作 {row['start_s']:.2f}–{row['start_s'] + row['seconds']:.2f} 秒；本次完整回放"
        desc += f"在 {row['termination_s']:.2f} 秒触发终止。" if row["rollout_failed"] else "完成。"
        cards.append(f'<article><h2>{html.escape(row["title_zh"])}</h2><p>{html.escape(row["motion"])} · {desc}</p>'
                     f'<video controls preload="metadata" poster="thumbs/{row["slug"]}.jpg" src="{row["video"]}"></video></article>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IRMV 最终控制器仿真结果</title><style>body{font:16px/1.6 system-ui,sans-serif;background:#eef2f7;color:#24334a;max-width:1280px;margin:32px auto;padding:0 20px}h1{font-size:28px}h2{font-size:21px}article{background:white;padding:18px 22px;border-radius:12px;margin:22px 0}video{width:100%;display:block;background:#dbe2eb}p{color:#53627a}a{color:#175cb7}</style>
<h1>IRMV 最终控制器：仿真与参考动作对比</h1>
'''
    completed = plan.get("formal_completed_rollouts")
    total = plan.get("formal_evaluation_rollouts")
    count_text = f"{completed}/{total} 次完成，" if completed is not None and total is not None else ""
    page += (f'<p>使用 {html.escape(Path(plan["run_dir"]).name)} / last.pt，训练 {plan["iterations"]:,} 轮。'
             '左侧灰色是控制器驱动的物理仿真，右侧蓝色是原始重定向参考；正常速度播放。'
             '两侧相机分别跟随水平位置，保留原始高度和朝向。</p>'
             f'<p>全库正式评估：{count_text}完成率 {plan["formal_full_library_completion_rate"]:.1%}。'
             f'以下片段沿用基线动作和窗口，固定 seed={plan["rollout_seed"]}、每条一次，无重试选优。'
             '发生终止后左侧冻结并显示红色标记，右侧继续展示参考。全部动作均参与训练。</p>')
    (out / "index.html").write_text(page + "\n".join(cards) + '\n<p><a href="manifest.json">片段信息</a> · <a href="rollout_evaluation.json">本次回放指标</a></p></html>')
    print(out / "final_policy_montage.mp4", flush=True)


if __name__ == "__main__":
    main()
