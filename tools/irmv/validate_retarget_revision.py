"""Validate all complete retargets and report contact/limit diagnostics for review.

This audits reference kinematics. It neither trains a controller nor grants
motion approval, and never removes or edits motions to improve the metrics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from render_retarget_audit import model, feet_vertices, sole_z

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def mesh_vertices(m, body):
    bid = m.body(body).id
    geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] == bid
             and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[i]]
    assert len(geoms) == 1
    g = geoms[0]
    idx = m.geom_dataid[g]
    start, count = m.mesh_vertadr[idx], m.mesh_vertnum[idx]
    return g, m.mesh_vert[start:start+count]


def minimum_height(d, geometries):
    return [float((v @ d.geom_xmat[g].reshape(3, 3)[2] + d.geom_xpos[g, 2]).min()) for g, v in geometries]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset-dir", type=Path, required=True)
    ap.add_argument("--motion-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source-dir", type=Path, default=ROOT / "data/r2r_input/lafan")
    ap.add_argument("--previous-dir", type=Path, default=ROOT / "data/r2r_output/lafan_raw_v2")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--wait-for-raw", action="store_true")
    args = ap.parse_args()
    if args.stride < 1:
        ap.error("--stride must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.asset_dir / "config/resolved_parameters.json").read_text())
    alignment_path = args.asset_dir / "config/description_alignment.json"
    alignment = json.loads(alignment_path.read_text()) if alignment_path.is_file() else {}
    joint_map, body_map = alignment.get("joint_name_map", {}), alignment.get("body_name_map", {})
    names = cfg["joint_names"]
    limits = np.array([[cfg["parameters"][n]["lower"], cfg["parameters"][n]["upper"]] for n in names])
    speeds = np.array([cfg["parameters"][n]["velocity"] for n in names])
    expected = {p.stem for p in args.source_dir.glob("*.csv")}
    files = ([args.motion_dir / (name + ".npz") for name in sorted(expected)]
             if args.wait_for_raw else sorted(args.motion_dir.glob("*.npz")))
    assert len(files) == 40 and {p.stem for p in files} == expected
    m = model("irmv", args.asset_dir)
    assert (m.nq, m.nv, m.nu) == (32, 31, 25)
    assert [m.joint(i).name for i in range(1, m.njnt)] == names
    d = mujoco.MjData(m)
    feet = feet_vertices(m)
    hands = [mesh_vertices(m, body_map.get(side + "_wrist_end_link", side + "_wrist_end_link")) for side in ("left", "right")]
    rows, near_limit, q_ranges = [], [], []
    for path in files:
        if args.wait_for_raw and not path.with_suffix(".json").is_file():
            print(f"Waiting for completed IK: {path.stem}", flush=True)
            while not path.with_suffix(".json").is_file():
                time.sleep(2)
        with np.load(path, allow_pickle=False) as raw:
            q = raw["joint_pos"].astype(np.float64)
            p = raw["body_pos_w"][:, 0].astype(np.float64)
            quat = raw["body_quat_w"][:, 0].astype(np.float64)
            fps = float(raw["fps"].reshape(-1)[0])
            assert raw["joint_names"].tolist() == names and fps == 50
        assert q.shape == (len(q), 25) and len(q) > 1
        assert p.shape == (len(q), 3) and quat.shape == (len(q), 4)
        assert np.isfinite(q).all() and np.isfinite(p).all() and np.isfinite(quat).all()
        quat_error = float(np.max(np.abs(np.linalg.norm(quat, axis=1)-1)))
        assert quat_error < 1e-5
        evidence = json.loads(path.with_suffix(".json").read_text())
        assert evidence["source_sha256"] == sha(args.source_dir / (path.stem + ".csv"))
        assert evidence["npz_sha256"] == sha(path)
        assert evidence["csv_sha256"] == sha(path.with_suffix(".csv"))
        assert evidence["resolved_parameters_sha256"] == sha(args.asset_dir / "config/resolved_parameters.json")
        assert evidence["root_xyz_exactly_preserved"]
        assert evidence["raw_ik_root_xyz_sha256"] == evidence["exported_root_xyz_sha256"]
        with np.load(args.previous_dir / path.name, allow_pickle=False) as previous:
            assert len(previous["joint_pos"]) == len(q), "Every original source frame must remain present"
        excess = np.maximum(np.maximum(limits[:, 0]-q, q-limits[:, 1]), 0)
        max_excess = float(excess.max())
        assert max_excess < 1e-5, (path.name, max_excess)
        dq = np.gradient(q, 1/fps, axis=0)
        frames = np.arange(0, len(q), args.stride)
        foot_z, hand_z, self_depth = [], [], []
        for f in frames:
            d.qpos[:] = np.r_[p[f], quat[f], q[f]]
            mujoco.mj_kinematics(m, d)
            foot_z.append(sole_z(d, feet))
            hand_z.append(minimum_height(d, hands))
            mujoco.mj_collision(m, d)
            self_depth.append(max((-c.dist for c in d.contact), default=0.0))
        foot_z, hand_z, self_depth = map(np.asarray, (foot_z, hand_z, self_depth))
        samples = args.out / "samples" / (path.stem + ".npz")
        samples.parent.mkdir(exist_ok=True)
        np.savez_compressed(samples, frame=frames, foot_z_m=foot_z, hand_z_m=hand_z, self_penetration_m=self_depth)
        margin = np.minimum(q-limits[:, 0], limits[:, 1]-q)
        near_limit.append((margin <= np.deg2rad(0.5)).mean(axis=0).tolist())
        q_ranges.append({"motion": path.stem, "minimum_rad": q.min(axis=0).tolist(),
                         "maximum_rad": q.max(axis=0).tolist(),
                         "peak_abs_velocity_rad_s": np.max(np.abs(dq), axis=0).tolist()})
        row = {"motion": path.stem, "frames": len(q), "duration_s": len(q)/fps,
            "npz_sha256": sha(path), "max_limit_excess_rad": max_excess,
            "max_quaternion_norm_error": quat_error,
            "max_abs_velocity_rad_s": float(np.abs(dq).max()),
            "velocity_excess_frame_fraction": float(np.any(np.abs(dq) > speeds+1e-4, axis=1).mean()),
            "contact_samples": len(frames),
            "minimum_sole_z_m": float(foot_z.min()),
            "sole_below_minus_3cm_fraction": float((foot_z.min(axis=1) < -.03).mean()),
            "both_feet_above_3cm_fraction": float((foot_z.min(axis=1) > .03).mean()),
            "minimum_hand_z_m": float(hand_z.min()),
            "hand_below_minus_3cm_fraction": float((hand_z.min(axis=1) < -.03).mean()),
            "maximum_self_penetration_m": float(self_depth.max()),
            "self_penetration_over_3cm_fraction": float((self_depth > .03).mean()),
            "waist_within_half_degree_of_limit_fraction": near_limit[-1][names.index(joint_map.get("torso_yaw", "torso_yaw"))]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    manifest_path = args.motion_dir / "manifest.json"
    while args.wait_for_raw and not manifest_path.is_file():
        time.sleep(2)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["count"] == 40 and {r["name"] for r in manifest["clips"]} == expected
    with (args.out / "per_motion_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = {"status": "PASS_DATA_CONTRACT_AND_LIMITS", "motion_acceptance": "PENDING_USER_REVIEW",
        "training_started": False, "motion_count": len(files), "total_frames": sum(r["frames"] for r in rows),
        "fps": 50, "active_joints": 25, "joint_names": names,
        "no_source_frames_removed": True, "root_xyz_export_exactly_preserved": True,
        "post_ik_grounding_or_filtering": False, "contact_audit_hz": 50/args.stride,
        "max_limit_excess_rad": max(r["max_limit_excess_rad"] for r in rows),
        "per_motion": rows, "per_joint_ranges": q_ranges,
        "scope": "Reference kinematics only; airborne feet can reflect jumping/crawling. Contact diagnostics are reported without quality filtering and do not establish dynamic balance or hardware readiness."}
    write(args.out / "retarget_validation.json", result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen = [names.index(joint_map.get(name, name)) for name in ("torso_yaw", "left_forearm_yaw", "left_forearm_pitch", "right_forearm_yaw", "right_forearm_pitch")]
    fig, ax = plt.subplots(figsize=(9, 13))
    values = np.array(near_limit)[:, chosen]*100
    im = ax.imshow(values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(10, float(values.max())))
    ax.set_xticks(range(5), [names[j].replace("_", "\n", 1) for j in chosen], fontsize=9)
    ax.set_yticks(range(len(rows)), [r["motion"] for r in rows], fontsize=8)
    ax.set_title("Frames within 0.5 degrees of the confirmed joint limits")
    fig.colorbar(im, ax=ax, label="Percent of complete motion frames")
    fig.tight_layout();fig.savefig(args.out / "limit_proximity.png", dpi=150);plt.close(fig)
    print(json.dumps({k: result[k] for k in ("status", "motion_acceptance", "motion_count", "total_frames", "max_limit_excess_rad")}))


if __name__ == "__main__":
    main()
