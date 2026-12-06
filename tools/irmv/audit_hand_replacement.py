"""Compare hand contacts and joint-frame FK on the unchanged approved references."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def model(path):
    xml = ET.parse(path).getroot()
    compiler = xml.find("compiler")
    compiler.set("meshdir", str((path.parent / compiler.get("meshdir")).resolve()))
    ET.SubElement(xml.find("worldbody"), "geom", name="audit_floor", type="plane", size="0 0 0.1")
    return mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def vertices(m, name):
    g = m.geom(name).id
    mesh = m.geom_dataid[g]
    start, size = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
    return g, m.mesh_vert[start:start+size]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--before-asset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    before = model(args.before_asset / "mjcf/irmv_humanoid_train.xml")
    after = model(ROOT / "assets/irmv_humanoid/mjcf/irmv_humanoid_train.xml")
    assert (before.nq, before.nv, before.nu) == (after.nq, after.nv, after.nu) == (32, 31, 25)
    for name in ("jnt_pos", "jnt_axis", "jnt_range", "body_pos", "body_quat", "body_parentid"):
        assert np.array_equal(getattr(before, name), getattr(after, name)), name
    bd, ad = mujoco.MjData(before), mujoco.MjData(after)
    meshes = [[vertices(m, side+"_wrist_end_link_collision") for side in ("left", "right")]
              for m in (before, after)]
    hand_ids = {after.body(side+"_wrist_end_link").id for side in ("left", "right")}
    rows = []
    fk_error = 0.0
    for path in sorted((ROOT / "data/r2r_output/lafan_raw_v2").glob("*.npz")):
        with np.load(path) as raw:
            qpos = np.column_stack((raw["body_pos_w"][:, 0], raw["body_quat_w"][:, 0], raw["joint_pos"]))
            frames = np.arange(0, len(qpos), 10)
            low = [[], []]
            self_penetration = []
            for f in frames:
                for index, (m, d) in enumerate(((before, bd), (after, ad))):
                    d.qpos[:] = qpos[f]
                    mujoco.mj_kinematics(m, d)
                    low[index].append([float((v @ d.geom_xmat[g].reshape(3,3)[2] + d.geom_xpos[g,2]).min())
                                       for g,v in meshes[index]])
                fk_error = max(fk_error, float(np.abs(ad.xpos-bd.xpos).max()), float(np.abs(ad.xmat-bd.xmat).max()))
                mujoco.mj_collision(after, ad)
                self_penetration.append(max((-c.dist for c in ad.contact if
                    any(int(after.geom_bodyid[g]) in hand_ids for g in c.geom) and
                    all(int(after.geom_bodyid[g]) != 0 for g in c.geom)), default=0.0))
            old_z, new_z = map(np.asarray, low)
            old_contact = old_z <= 0.02
            lost = old_contact & (new_z > 0.05)
            row = dict(motion=path.stem, samples=len(frames),
                       old_hand_min_z_m=np.percentile(old_z.min(axis=1), [0,5,50]).tolist(),
                       new_hand_min_z_m=np.percentile(new_z.min(axis=1), [0,5,50]).tolist(),
                       previous_contact_samples=int(old_contact.sum()),
                       previous_contact_now_above_5cm=int(lost.sum()),
                       max_hand_self_penetration_m=float(max(self_penetration)),
                       hand_self_penetration_above_3cm_fraction=float((np.array(self_penetration)>0.03).mean()),
                       npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            rows.append(row)
            print(json.dumps(row), flush=True)
    assert fk_error < 1e-12
    report = dict(status="PASS", active_joints=25, joint_frames_and_limits_unchanged=True,
                  max_fk_difference=fk_error, mass_before_kg=float(before.body_mass.sum()),
                  mass_after_kg=float(after.body_mass.sum()), sample_hz=5, clips=rows,
                  retargeting="Existing joint/root trajectories remain kinematically valid; repeating unchanged IK would produce the same result. Contact geometry changed; dynamic replay is required and failed support motions may need contact-aware retargeting.",
                  source_motions_modified=False)
    args.out.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
