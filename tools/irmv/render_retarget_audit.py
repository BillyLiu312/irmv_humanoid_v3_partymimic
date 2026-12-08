"""Render synchronized source G1 and existing IRMV IK trajectories, without physics."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp

from convert_motions import read_csv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/retarget_audit_20261201"


def model(kind, asset_dir=None):
    if kind == "g1":
        spec = mujoco.MjSpec.from_file(str(ROOT / "data/hhtools_robots/g1/g1_custom_collision_29dof.urdf"))
        spec.compiler.discardvisual = False
        spec.compiler.fusestatic = False
        spec.body("pelvis").add_freejoint(name="source_root")
    else:
        asset = Path(asset_dir) if asset_dir is not None else ROOT / "assets/irmv_humanoid"
        spec = mujoco.MjSpec.from_file(str(asset / "mjcf/irmv_humanoid_train.xml"))
    spec.worldbody.add_geom(name="audit_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, .1], rgba=[.88, .89, .90, 1], contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[1, -1, 3], dir=[-1, 1, -3], diffuse=[.8, .8, .8])
    m = spec.compile()
    m.vis.global_.offwidth = 800
    m.vis.global_.offheight = 600
    m.vis.headlight.ambient[:] = .4
    return m


def source_at(name, ts, m):
    import yaml
    names = yaml.safe_load((ROOT / "data/hhtools_robots/g1/robot.yaml").read_text())["dof_order"]
    raw = np.loadtxt(ROOT / "data/r2r_input/lafan" / (name + ".csv"), delimiter=",", skiprows=1)
    grid = np.arange(len(raw)) / 30
    ts = np.minimum(ts, grid[-1])
    q = np.empty((len(ts), m.nq))
    q[:, :3] = np.stack([np.interp(ts, grid, raw[:, i]) for i in range(3)], axis=1)
    q[:, 3:7] = Slerp(grid, Rotation.from_quat(raw[:, [4, 5, 6, 3]]))(ts).as_quat()[:, [3, 0, 1, 2]]
    for i, n in enumerate(names):
        q[:, m.jnt_qposadr[m.joint(n).id]] = np.interp(ts, grid, raw[:, i + 7])
    return q


def feet_vertices(m):
    out = []
    for side in ("left", "right"):
        body = m.body(side + "_ankle_roll_link").id
        candidates = [i for i in range(m.ngeom) if m.geom_bodyid[i] == body and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]
        coll = [i for i in candidates if m.geom_contype[i] or m.geom_conaffinity[i]]
        g = (coll or candidates)[0]
        idx = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[idx]:m.mesh_vertadr[idx] + m.mesh_vertnum[idx]]
        out.append((g, v))
    return out


def sole_z(d, feet):
    return [float((v @ d.geom_xmat[g].reshape(3, 3)[2] + d.geom_xpos[g, 2]).min()) for g, v in feet]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-source")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "assets/irmv_humanoid/config/resolved_parameters.json").read_text())
    sections = [
        dict(source="walk3_subject3", start=500, end=900, label="Walking: early accepted section; policy succeeds"),
        dict(source="walk3_subject3", start=8660, end=9060, label="Walking/crouch: accepted section; policy fails 3/3"),
        dict(source="walk2_subject3", start=9045, end=9276, label="Crouch transition: accepted section; policy fails 3/3"),
        dict(source="fallAndGetUp2_subject3", start=7920, end=8196, label="Get-up: accepted section; policy fails 3/3"),
        dict(source="fight1_subject3", start=10040, end=10340, label="Fight: failed accepted segment plus raw context"),
        dict(source="dance2_subject3", start=9015, end=9415, label="Dance: accepted section; policy succeeds"),
    ]
    if args.full_source:
        x, _ = read_csv(ROOT / "data/r2r_output/lafan" / (args.full_source + ".csv"), cfg["joint_names"])
        sections = [dict(source=args.full_source, start=0, end=len(x), label="Full raw retarget before collision filtering")]
    suffix = args.full_source or "selected_pass_and_fail"
    dest = OUT / f"retarget_{suffix}.mp4"
    models = [model("g1"), model("irmv")]
    datas = [mujoco.MjData(m) for m in models]
    renderers = [mujoco.Renderer(m, height=480, width=640) for m in models]
    feet = [feet_vertices(m) for m in models]
    cams = []
    for m in models:
        c = mujoco.MjvCamera()
        c.distance = 2.8
        c.azimuth = 140
        c.elevation = -12
        cams.append(c)
    font = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=17)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", "1280x570", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                           "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", str(dest)], stdin=subprocess.PIPE)
    elapsed = 0.0
    for section in sections:
        x, fps = read_csv(ROOT / "data/r2r_output/lafan" / (section["source"] + ".csv"), cfg["joint_names"])
        frames = np.arange(section["start"], section["end"], max(1, round(fps / args.fps)))
        src = source_at(section["source"], frames / fps, models[0])
        section["video_start_seconds"] = elapsed
        for k, frame in enumerate(frames):
            canvas = Image.new("RGB", (1280, 570), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 6), section["label"], fill="black", font=font)
            draw.text((12, 31), f"{section['source']} | source time {frame/fps:.2f} s | original heights, no physics/policy", fill="black", font=small)
            for i in range(2):
                d, m = datas[i], models[i]
                d.qpos[:] = src[k] if i == 0 else x[frame]
                mujoco.mj_kinematics(m, d)
                cams[i].lookat[:] = [d.qpos[0], d.qpos[1], .65]
                renderers[i].update_scene(d, camera=cams[i])
                canvas.paste(Image.fromarray(renderers[i].render()), (640 * i, 65))
                z = sole_z(d, feet[i])
                label = "G1 source reference" if i == 0 else "IRMV exported IK reference (training input)"
                draw.text((640*i+12, 70), label, fill="black", font=small)
                draw.text((640*i+12, 546), f"Sole height L/R: {z[0]*100:+.1f} / {z[1]*100:+.1f} cm", fill="black", font=small)
            ff.stdin.write(np.asarray(canvas).tobytes())
        elapsed += len(frames) / args.fps
        print(f"Rendered {section['source']} {section['start']}:{section['end']}", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    for renderer in renderers:
        renderer.close()
    dest.with_suffix(".json").write_text(json.dumps(dict(scope="kinematic only; source timeline aligned at 30 to 50 Hz; no artificial floor adjustment", sections=sections), indent=2))
    print(dest, flush=True)


if __name__ == "__main__":
    main()
