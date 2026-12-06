"""Convert upstream R2R CSVs to named IRMV motion clips with an auditable QA gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "assets/irmv_humanoid"


def read_csv(path, joints):
    fps = None
    with path.open() as f:
        for skip, line in enumerate(f):
            if line.startswith("# sample_rate:"):
                fps = float(line.split(":", 1)[1])
            if not line.startswith("#"):
                header = line.strip().split(",")
                break
    if fps is None or fps <= 0:
        raise ValueError(f"Missing sample rate: {path}")
    x = np.loadtxt(path, delimiter=",", skiprows=skip + 1, ndmin=2)
    col = {n: i for i, n in enumerate(header)}
    keys = ["root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz"]
    keys += [f"dof_{n}" for n in joints]
    x = x[:, [col[n] for n in keys]]
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError(f"Invalid motion: {path}")
    norms = np.linalg.norm(x[:, 3:7], axis=1)
    if not np.allclose(norms, 1, atol=1e-3):
        raise ValueError(f"Non-unit root quaternions: {path}")
    x[:, 3:7] /= norms[:, None]
    return x, fps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT / "data/r2r_output/lafan")
    ap.add_argument("--out", type=Path, default=ROOT / "data/irmv_lafan")
    ap.add_argument("--stride", type=int, default=5, help="collision QA sampling interval")
    ap.add_argument("--min-segment-seconds", type=float, default=2.0)
    args = ap.parse_args()
    if args.stride < 1:
        ap.error("--stride must be positive")
    cfg = json.loads((ASSET / "config/resolved_parameters.json").read_text())
    joints = cfg["joint_names"]
    spec = mujoco.MjSpec.from_file(str(ASSET / "mjcf/irmv_humanoid_train.xml"))
    spec.worldbody.add_geom(name="qa_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, 0.1], contype=1, conaffinity=1)
    model = spec.compile()
    data = mujoco.MjData(model)
    floor = model.geom("qa_floor").id
    lo = np.array([cfg["parameters"][n]["lower"] for n in joints])
    hi = np.array([cfg["parameters"][n]["upper"] for n in joints])
    speed = np.array([cfg["parameters"][n]["velocity"] for n in joints])
    report = dict(scope="Kinematic sampled QA; dynamic policy evaluation is separate", stride=args.stride,
                  thresholds=dict(joint_limit_tolerance_rad=0.005, penetration_m=0.03,
                                  max_bad_frame_fraction=0.01), clips=[])
    def save(dest, x, fps):
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, fps=np.array([fps]), joint_names=np.asarray(joints),
                            joint_pos=x[:, 7:].astype(np.float32), body_pos_w=x[:, None, :3].astype(np.float32),
                            body_quat_w=x[:, None, 3:7].astype(np.float32))

    for p in sorted(args.src.rglob("*.csv")):
        if p.with_suffix(".csv.skip").exists() or p.stat().st_size == 0:
            continue
        x, fps = read_csv(p, joints)
        q = x[:, 7:]
        violation = np.maximum(lo - q, q - hi).max(axis=1)
        velocity = np.abs(np.diff(q, axis=0)) * fps
        ground, self_pen = [], []
        unsafe = violation > 0.005
        vbad = (velocity > speed + 1e-3).any(axis=1)
        unsafe[:-1] |= vbad
        unsafe[1:] |= vbad
        for t in range(0, len(x), args.stride):
            data.qpos[:] = x[t]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_collision(model, data)
            g = s = 0.0
            for c in data.contact:
                if floor in (c.geom1, c.geom2):
                    g = max(g, -c.dist)
                else:
                    s = max(s, -c.dist)
            ground.append(g)
            self_pen.append(s)
            if g > 0.03 or s > 0.03:
                unsafe[max(0, t - args.stride + 1):min(len(x), t + args.stride)] = True
        bad = dict(joint_limit=float(np.mean(violation > 0.005)),
                   joint_velocity=float(np.mean((velocity > speed + 1e-3).any(axis=1))),
                   ground=float(np.mean(np.asarray(ground) > 0.03)),
                   self_collision=float(np.mean(np.asarray(self_pen) > 0.03)))
        # Preserve complete clips only when every sampled pose is within the
        # limits. For a long clip with local failures, keep continuous safe
        # segments, with a 0.2 s guard on each side of a flagged pose.
        accepted = not unsafe.any()
        row = dict(name=p.stem, source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                   frames=len(x), fps=fps, accepted=accepted, bad_frame_fraction=bad,
                   max_joint_limit_violation_rad=float(max(0, violation.max())),
                   max_velocity_rad_s=float(velocity.max()), max_ground_penetration_m=max(ground),
                   max_self_penetration_m=max(self_pen), segments=[])
        report["clips"].append(row)
        target = args.out / ("accepted" if accepted else "rejected")
        dest = target / f"{p.stem}.npz"
        save(dest, x, fps)
        if not accepted:
            radius = int(np.ceil(0.2 * fps))
            padded = np.convolve(np.pad(unsafe.astype(int), radius),
                                 np.ones(2 * radius + 1, dtype=int), mode="valid") > 0
            changes = np.diff(np.r_[False, ~padded, False].astype(int))
            for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
                if end - start < int(np.ceil(args.min_segment_seconds * fps)):
                    continue
                name = f"{p.stem}__f{start:06d}_{end:06d}"
                save(args.out / "accepted" / f"{name}.npz", x[start:end], fps)
                row["segments"].append(dict(name=name, frames=int(end - start), fps=fps,
                                             source_start=int(start), source_end_exclusive=int(end), accepted=True))
        print(f"{'PASS' if accepted else 'CURATE'} {p.stem}: {bad}; safe segments={len(row['segments'])}", flush=True)
    report["accepted"] = sum(1 if c["accepted"] else len(c["segments"]) for c in report["clips"])
    report["accepted_complete_sources"] = sum(c["accepted"] for c in report["clips"])
    report["total"] = len(report["clips"])
    report["thresholds"].update(max_bad_frame_fraction=0.0, segment_guard_s=0.2,
                                  minimum_segment_s=args.min_segment_seconds)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "qa.json").write_text(json.dumps(report, indent=2))
    print(f"Accepted {report['accepted']} clips/segments from {report['total']} sources; report: {args.out / 'qa.json'}")
    if report["accepted"] == 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
