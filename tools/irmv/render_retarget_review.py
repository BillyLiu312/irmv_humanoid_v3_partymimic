"""Render every raw retarget for user review, plus neutral source/target examples."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from convert_motions import read_csv
from render_retarget_audit import model, source_at, feet_vertices, sole_z

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT / "data/r2r_output/lafan_raw_v2")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/retarget_review_20261201")
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--wait-for-raw", action="store_true")
    ap.add_argument("--asset-dir", type=Path, default=ROOT / "assets/irmv_humanoid")
    ap.add_argument("--label", default="IRMV raw retarget")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = json.loads((args.asset_dir / "config/resolved_parameters.json").read_text())["joint_names"]
    inputs = sorted(args.src.glob("*.csv"))
    if args.wait_for_raw:
        inputs = [args.src / p.name for p in sorted((ROOT / "data/r2r_input/lafan").glob("*.csv"))]

    def wait(path):
        if args.wait_for_raw:
            if not path.with_suffix(".json").is_file():
                print(f"Waiting for completed raw IK: {path.stem}", flush=True)
            while not path.with_suffix(".json").is_file():
                time.sleep(5)
    if not args.examples:
        expected = {p.stem for p in (ROOT / "data/r2r_input/lafan").glob("*.csv")}
        if {p.stem for p in inputs} != expected:
            raise RuntimeError("Overview must contain every source clip exactly once")
    sections = []
    if args.examples:
        # Original source timestamps from the previous audit; neutral labels
        # let the user judge whether source content or retargeting is wrong.
        for name, start, duration in [("walk3_subject3", 173.2, 20.0),
                                      ("walk2_subject3", 180.9, 6.0),
                                      ("fight1_subject3", 200.8, 6.0),
                                      ("fallAndGetUp2_subject3", 158.4, 5.5)]:
            sections.append(dict(source=name, start_frame=round(start*50),
                                 frames=round(duration*50), selection="User-requested examples; same source intervals as prior audit"))
        filename = "source_vs_irmv_examples.mp4"
    else:
        for p in inputs:
            wait(p)
            x, fps = read_csv(p, names)
            assert fps == 50
            start = max(0, (len(x) - 100) // 2)
            sections.append(dict(source=p.stem, start_frame=start, frames=100,
                                 selection="Middle 2 seconds of the complete motion; no quality selection"))
        filename = "all_40_motions_2s_each.mp4"
    models = [model("g1"), model("irmv", args.asset_dir)]
    datas = [mujoco.MjData(m) for m in models]
    renderers = [mujoco.Renderer(m, height=480, width=640) for m in models]
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[3] = False
    feet = [feet_vertices(m) for m in models]
    cameras = []
    for _ in models:
        c = mujoco.MjvCamera()
        c.distance, c.azimuth, c.elevation = 2.8, 140, -12
        cameras.append(c)
    font = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=16)
    dest = args.out / filename
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", "1280x570", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "fast",
                           "-crf", "20", "-threads", "2", "-pix_fmt", "yuv420p", str(dest)], stdin=subprocess.PIPE)
    video_frames = 0
    for index, section in enumerate(sections, 1):
        p = args.src / (section["source"] + ".csv")
        wait(p)
        target, fps = read_csv(p, names)
        frames = np.arange(section["start_frame"], min(len(target), section["start_frame"]+section["frames"]), 2)
        source = source_at(section["source"], frames/fps, models[0])
        section.update(index=index, video_start_s=video_frames/25, source_start_s=frames[0]/fps,
                       source_end_s=(frames[-1]+2)/fps, duration_s=len(frames)/25,
                       csv_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for k, frame in enumerate(frames):
            canvas = Image.new("RGB", (1280, 570), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 5), f"{index:02d}/{len(sections):02d}  {section['source']}  |  source {frame/fps:.2f}s", fill="black", font=font)
            draw.text((12, 33), "Kinematic playback | zero-elbow calibration | raw IK root height | no filtering", fill="black", font=small)
            for i, q in enumerate((source[k], target[frame])):
                d, m = datas[i], models[i]
                d.qpos[:] = q
                mujoco.mj_kinematics(m, d)
                cameras[i].lookat[:] = [q[0], q[1], .65]
                renderers[i].update_scene(d, camera=cameras[i], scene_option=scene_option)
                canvas.paste(Image.fromarray(renderers[i].render()), (i*640, 65))
                draw.rectangle((i*640+7, 67, i*640+500, 92), fill="white")
                draw.text((i*640+12, 70), "G1 source" if i == 0 else args.label, fill="black", font=small)
                z = sole_z(d, feet[i])
                draw.text((i*640+12, 546), f"Sole height L/R {z[0]*100:+.1f}/{z[1]*100:+.1f} cm | root z {q[2]:.3f}m", fill="black", font=small)
            ff.stdin.write(np.asarray(canvas).tobytes())
        video_frames += len(frames)
        print(f"Rendered {index}/{len(sections)} {section['source']}", flush=True)
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed")
    for renderer in renderers:
        renderer.close()
    report = dict(video=filename, fps=25, duration_s=video_frames/25, clips=len(sections),
                  target_label=args.label, asset_dir=str(args.asset_dir.resolve()),
                  train_urdf_sha256=hashlib.sha256((args.asset_dir / "urdf/irmv_humanoid_train.urdf").read_bytes()).hexdigest(),
                  train_mjcf_sha256=hashlib.sha256((args.asset_dir / "mjcf/irmv_humanoid_train.xml").read_bytes()).hexdigest(),
                  calibration="both elbows 0 rad, user accepted", selection="all complete clips; user decides acceptance",
                  root_postprocessing=False, physics=False, sections=sections)
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2))
    index_path = dest.with_suffix(".csv")
    with index_path.open("w", newline="") as f:
        fields = ["index", "source", "video_start_s", "duration_s", "source_start_s", "source_end_s"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sections)
    print(dest, flush=True)


if __name__ == "__main__":
    main()
