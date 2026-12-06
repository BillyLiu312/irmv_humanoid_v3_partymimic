"""Check reference support and gravity consistency on the evaluated test clips."""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import savgol_filter

from render_retarget_audit import model

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/retarget_audit_20261201"


def ranges(mask):
    d = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def main():
    m = model("irmv")
    d = mujoco.MjData(m)
    geoms = []
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (m.geom_contype[g] or m.geom_conaffinity[g]):
            mid = m.geom_dataid[g]
            vertices = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            geoms.append((g, vertices))
    ev = json.loads((ROOT / "logs/irmv_general_wbc/lafan_v1_s0_20261130/eval_test.json").read_text())
    audit = json.loads((OUT / "audit.json").read_text())
    info = {r["name"]: r for r in audit["accepted_clip_reports"]}
    rows = []
    for p in sorted((ROOT / "data/irmv_lafan/test").glob("*.npz")):
        z = np.load(p)
        positions = np.c_[z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]]
        frames = np.arange(0, len(positions), 5)
        low, com, clearance = [], [], []
        for f in frames:
            d.qpos[:] = positions[f]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            low.append(min(float((v @ d.geom_xmat[g].reshape(3, 3)[2] + d.geom_xpos[g, 2]).min()) for g, v in geoms))
            com.append(d.subtree_com[1].copy())
        low, com = np.asarray(low), np.asarray(com)
        # Coarse diagnostic derivative: robust to sub-frame IK chatter; the
        # sustained-gap test does not purport to certify full dynamics.
        window = min(11, len(com) if len(com) % 2 else len(com)-1)
        az = savgol_filter(com[:, 2], window, min(3, window - 1), deriv=2, delta=.1)
        needs_support = (low > .05) & (np.abs(az + 9.81) > 3)
        intervals = [(a, b) for a, b in ranges(needs_support) if b - a >= 9]
        row = dict(name=p.stem, source=info[p.stem]["source"],
                   source_start_frame=info[p.stem]["source_start"],
                   failure_fraction=ev["per_clip_fail_rate"].get(p.stem, 0),
                   body_minimum_z_cm=np.percentile(low*100, [5, 50, 95]).tolist(),
                   no_body_within_5cm_fraction=float((low > .05).mean()),
                   median_vertical_com_acceleration_m_s2=float(np.median(az)),
                   unsupported_nonballistic_intervals=[dict(start_s=a*.1, end_s=b*.1, duration_s=(b-a)*.1,
                                                               lowest_body_cm=float(low[a:b].min()*100)) for a,b in intervals])
        rows.append(row)
    failed = [r for r in rows if r["failure_fraction"] > 0]
    flagged = [r for r in rows if r["unsupported_nonballistic_intervals"]]
    summary = dict(scope="10 Hz kinematic necessary-condition diagnostic; >5 cm whole-body gap sustained >=0.9 s and smoothed COM acceleration incompatible with free fall; not a full inverse-dynamics certificate",
                   total_test_clips=len(rows), test_clips_failing_any_repeat=len(failed),
                   sustained_unsupported_clips=len(flagged),
                   flagged_clips_failing_any_repeat=sum(r["failure_fraction"] > 0 for r in flagged), clips=rows)
    (OUT / "support_feasibility_test.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='clips'},indent=2))
    for r in flagged:
        print(r["name"],r["failure_fraction"],r["unsupported_nonballistic_intervals"],flush=True)


if __name__ == "__main__":
    main()
