"""Compare isolated IK reruns with original and zero-elbow calibration."""
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from convert_motions import read_csv
from render_retarget_audit import model, source_at

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/retarget_audit_20261201"


def direction_error(m, d, sm, sd, side):
    a = d.body(side + "_wrist_end_link").xpos - d.body(side + "_elbow_link").xpos
    b = sd.body(side + "_rubber_hand").xpos - sd.body(side + "_elbow_link").xpos
    a = d.body("base_link").xmat.reshape(3, 3).T @ a
    b = sd.body("pelvis").xmat.reshape(3, 3).T @ b
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def main():
    names = json.loads((ROOT / "assets/irmv_humanoid/config/resolved_parameters.json").read_text())["joint_names"]
    models = [model("g1"), model("irmv"), model("irmv")]
    data = [mujoco.MjData(m) for m in models]
    renderers = [mujoco.Renderer(m, height=400, width=480) for m in models]
    cameras = []
    for m in models:
        c = mujoco.MjvCamera()
        c.distance, c.azimuth, c.elevation = 2.8, 140, -12
        cameras.append(c)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=16)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", "1440x500", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "fast",
                           "-crf", "21", "-pix_fmt", "yuv420p", str(OUT / "calibration_ablation.mp4")], stdin=subprocess.PIPE)
    results = dict(scope="Two isolated 8-second IK reruns; same URDF, IK settings and source; only elbow calibration differs; no policy retraining, no causal estimate of completion gain", clips=[])
    for clip, source_start in (("walk_upright", 10.0), ("walk_crouch", 173.2)):
        old, fps = read_csv(OUT / f"ablation_original/{clip}.csv", names)
        new, _ = read_csv(OUT / f"ablation_zero/{clip}.csv", names)
        src = source_at("walk3_subject3", np.arange(len(old)) / fps + source_start, models[0])
        errors = {"original": [], "zero_candidate": []}
        for k in range(0, len(old), 2):
            canvas = Image.new("RGB", (1440, 500), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 5), f"{clip} | isolated 8s rerun | time {source_start+k/fps:.2f}s", font=font, fill="black")
            for i, (q, label) in enumerate(zip((src[k], old[k], new[k]),
                                               ("G1 source", "Original: elbows calibrated +90 deg", "Candidate: elbows calibrated 0 deg"))):
                data[i].qpos[:] = q
                mujoco.mj_kinematics(models[i], data[i])
                cameras[i].lookat[:] = [q[0], q[1], .65]
                renderers[i].update_scene(data[i], camera=cameras[i])
                canvas.paste(Image.fromarray(renderers[i].render()), (i*480, 60))
                draw.text((i*480+12, 33), label, font=small, fill="black")
                if i:
                    e = [direction_error(models[i], data[i], models[0], data[0], s) for s in ("left", "right")]
                    key = "original" if i == 1 else "zero_candidate"
                    errors[key].extend(e)
                    draw.text((i*480+12, 470), f"Forearm direction error L/R: {e[0]:.1f}/{e[1]:.1f} deg", font=small, fill="black")
            ff.stdin.write(np.asarray(canvas).tobytes())
        results["clips"].append(dict(name=clip, source="walk3_subject3", source_start_seconds=source_start,
                                      forearm_direction_error_deg={key: dict(median=float(np.median(v)), p95=float(np.percentile(v,95))) for key,v in errors.items()}))
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed")
    for renderer in renderers:
        renderer.close()
    (OUT / "calibration_ablation.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
