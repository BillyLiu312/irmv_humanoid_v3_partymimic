"""Audit existing IRMV references; never change the training library or checkpoint."""
from __future__ import annotations

import collections
import json
from pathlib import Path

import mujoco
import numpy as np

from convert_motions import read_csv
from render_retarget_audit import model, feet_vertices, source_at, sole_z

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/retarget_audit_20261201"
RUN = ROOT / "logs/irmv_general_wbc/lafan_v1_s0_20261130"


def longest(mask, dt):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    start, end = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return float(max(end - start, default=0) * dt)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "assets/irmv_humanoid/config/resolved_parameters.json").read_text())
    names = cfg["joint_names"]
    target = model("irmv")
    source = model("g1")
    td, sd = mujoco.MjData(target), mujoco.MjData(source)
    tf, sf = feet_vertices(target), feet_vertices(source)
    lo, hi = target.jnt_range[1:].T
    evals = {s: json.loads((RUN / f"eval_{s}.json").read_text()) for s in ("train", "test")}
    split = json.loads((ROOT / "data/irmv_lafan/split.json").read_text())
    qa = json.loads((ROOT / "data/irmv_lafan/qa.json").read_text())
    qa = {c["name"]: c for c in qa["clips"]}
    by_source = collections.defaultdict(list)
    for group in ("train", "test"):
        for clip in split[group]:
            by_source[clip["source"]].append((group, clip))
    report = dict(scope="Existing source/target reference audit, sampled every 0.1 s; no controller or physics rollout",
                  source_clip_count=40, source_reports=[], accepted_clip_reports=[])
    for p in sorted((ROOT / "data/r2r_output/lafan").glob("*.csv")):
        x, fps = read_csv(p, names)
        frames = np.arange(0, len(x), 5)
        sx = source_at(p.stem, frames / fps, source)
        metadata = {}
        for line in p.open():
            if not line.startswith("#"):
                break
            key, value = line[1:].split(":", 1)
            metadata[key.strip()] = value.strip()
        arrays = dict(frame=frames, target_sole_z=np.zeros((len(frames), 2)),
                      source_sole_z=np.zeros((len(frames), 2)),
                      target_ankle_position=np.zeros((len(frames), 2, 3)),
                      source_ankle_position=np.zeros((len(frames), 2, 3)),
                      target_com=np.zeros((len(frames), 3)),
                      target_foot_tilt_deg=np.zeros((len(frames), 2)),
                      target_self_penetration=np.zeros(len(frames)),
                      target_root_height=x[frames, 2])
        for k, f in enumerate(frames):
            td.qpos[:] = x[f]
            sd.qpos[:] = sx[k]
            mujoco.mj_kinematics(target, td)
            mujoco.mj_comPos(target, td)
            mujoco.mj_kinematics(source, sd)
            arrays["target_sole_z"][k] = sole_z(td, tf)
            arrays["source_sole_z"][k] = sole_z(sd, sf)
            arrays["target_com"][k] = td.subtree_com[1]
            for i, side in enumerate(("left", "right")):
                b = td.body(side + "_ankle_roll_link")
                arrays["target_ankle_position"][k, i] = b.xpos
                arrays["source_ankle_position"][k, i] = sd.body(side + "_ankle_roll_link").xpos
                arrays["target_foot_tilt_deg"][k, i] = np.degrees(np.arccos(np.clip(b.xmat.reshape(3, 3)[2, 2], -1, 1)))
            mujoco.mj_collision(target, td)
            # The only world geom is the audit floor, with contact disabled.
            arrays["target_self_penetration"][k] = max((-c.dist for c in td.contact), default=0)
        lift = float(metadata.get("playback_mesh_z_lift", 0))
        tz, sz = arrays["target_sole_z"], arrays["source_sole_z"]
        source_contact = sz <= .02
        target_contact = tz <= .02
        # Ground-relative stance, not airborne jump frames.
        no_support_while_source_grounded = source_contact.any(axis=1) & (tz.min(axis=1) > .03)
        target_speed = np.linalg.norm(np.gradient(arrays["target_ankle_position"][:, :, :2], .1, axis=0), axis=2)
        source_speed = np.linalg.norm(np.gradient(arrays["source_ankle_position"][:, :, :2], .1, axis=0), axis=2)
        grounded_foot = source_contact & (source_speed < .1)
        arrays.update(source_ankle_speed=source_speed, target_ankle_speed=target_speed,
                      source_stance=grounded_foot)
        np.savez_compressed(OUT / (p.stem + "_samples.npz"), **arrays)

        def summarize(mask):
            z, zs = tz[mask], sz[mask]
            gc = grounded_foot[mask]
            gaps = no_support_while_source_grounded[mask]
            slow_stance_slip = target_speed[mask][gc]
            tilt = arrays["target_foot_tilt_deg"][mask][gc]
            return dict(sample_frames=int(mask.sum()),
                        minimum_sole_height_cm=np.percentile(z.min(axis=1) * 100, [0, 5, 50, 95, 100]).tolist(),
                        source_minimum_sole_height_cm=np.percentile(zs.min(axis=1) * 100, [0, 5, 50, 95, 100]).tolist(),
                        both_feet_over_3cm_source_grounded_fraction=float(gaps.mean()),
                        longest_both_feet_over_3cm_source_grounded_s=longest(gaps, .1),
                        ground_penetration_over_1cm_fraction=float((z.min(axis=1) < -.01).mean()),
                        ground_penetration_over_3cm_fraction=float((z.min(axis=1) < -.03).mean()),
                        same_foot_contact_disagreement_fraction=float(np.mean((z <= .02) != (zs <= .02))),
                        source_stance_target_ankle_speed_m_s=np.percentile(slow_stance_slip, [50, 95]).tolist() if len(slow_stance_slip) else None,
                        source_stance_target_ankle_over_0_2m_s_fraction=float((slow_stance_slip > .2).mean()) if len(slow_stance_slip) else None,
                        source_stance_target_foot_tilt_deg=np.percentile(tilt, [50, 95]).tolist() if len(tilt) else None,
                        self_penetration_over_1cm_fraction=float((arrays["target_self_penetration"][mask] > .01).mean()))

        srcrow = dict(name=p.stem, frames=len(x), playback_z_shift_cm=100*lift,
                      pre_export_min_sole_cm=float((tz - lift).min()*100), **summarize(np.ones(len(frames), dtype=bool)))
        report["source_reports"].append(srcrow)
        for group, clip in by_source[p.stem]:
            if clip["name"] == p.stem:
                start, end = 0, len(x)
            else:
                seg = next(s for s in qa[p.stem]["segments"] if s["name"] == clip["name"])
                start, end = seg["source_start"], seg["source_end_exclusive"]
            use = (frames >= start) & (frames < end)
            q = x[start:end, 7:]
            distance = np.minimum(q - lo, hi - q)
            at_limit = np.mean(distance < .02, axis=0)
            counts = sorted(zip(names, at_limit.tolist()), key=lambda t: -t[1])[:5]
            ev = evals[group]
            row = dict(name=clip["name"], source=p.stem, split=group,
                       source_start=start, source_end_exclusive=end,
                       failure_fraction=ev["per_clip_fail_rate"].get(clip["name"], 0),
                       policy_return=ev["per_clip"][clip["name"]],
                       top_limit_fraction=counts, **summarize(use))
            report["accepted_clip_reports"].append(row)
        print("Audited", p.stem, flush=True)
    report["prior_QA"] = dict(complete_sources_accepted=sum(c["accepted"] for c in qa.values()),
                              source_count=len(qa), collision_tolerance_cm=3,
                              gates_missing=["ground support/stance contact", "foot slip", "dynamic feasibility", "pose calibration validation"])
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    print(OUT / "audit.json", flush=True)


if __name__ == "__main__":
    main()
