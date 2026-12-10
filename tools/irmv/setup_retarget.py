"""Prepare the pinned upstream R2R tool's G1 and IRMV presets and LAFAN input."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "assets/irmv_humanoid"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--g1-meshes", type=Path)
    ap.add_argument("--asset-dir", type=Path, default=ASSET)
    ap.add_argument("--presets-root", type=Path, default=ROOT / "data/hhtools_robots")
    args = ap.parse_args()
    asset = args.asset_dir.resolve()
    presets = args.presets_root.resolve()
    g1 = presets / "g1"
    g1.mkdir(parents=True, exist_ok=True)
    for p in (ROOT / "assets/hhtools_robots/g1").iterdir():
        shutil.copy2(p, g1 / p.name)
    mesh_dir = g1 / "meshes"
    mesh_dir.mkdir(exist_ok=True)
    tree = ET.parse(g1 / "g1_custom_collision_29dof.urdf")
    names = {Path(x.attrib["filename"]).name for x in tree.findall(".//mesh")}
    base = "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/robot_description/g1/meshes/"
    for name in sorted(names):
        out = mesh_dir / name
        if out.is_file():
            continue
        local = args.g1_meshes / name if args.g1_meshes else None
        if local is not None and local.is_file():
            shutil.copy2(local, out)
        else:
            print("Download G1 mesh", name, flush=True)
            with urllib.request.urlopen(base + name, timeout=90) as response:
                out.write_bytes(response.read())
    meta = json.loads((asset / "config/resolved_parameters.json").read_text())
    irmv = presets / "irmv"
    irmv.mkdir(exist_ok=True)
    urdf = ET.parse(asset / "urdf/irmv_humanoid_train.urdf")
    # For IK and sole support queries, the convex hull has the same extrema
    # as the visual mesh. Keep the detailed training/preview asset untouched.
    for link in urdf.findall("link"):
        collision = link.find("collision")
        if collision is not None and collision.find("geometry/mesh") is not None:
            # A connector-plus-palm link has two visuals with different origins.
            # Replace the whole visual set with one hull in the collision frame;
            # copying its filename into both visuals would offset a duplicate hull.
            for visual in list(link.findall("visual")):
                link.remove(visual)
            visual = copy.deepcopy(collision)
            visual.tag = "visual"
            link.append(visual)
    for mesh in urdf.findall(".//mesh"):
        mesh.set("filename", os.path.relpath((asset / "urdf" / mesh.get("filename")).resolve(), irmv))
    urdf.write(irmv / "irmv.urdf", encoding="utf-8", xml_declaration=True)
    cfg = yaml.safe_load((ROOT / "assets/hhtools_robots/rp1/robot.yaml").read_text())
    cfg.update(name="irmv", display_name="IRMV v3 25 DOF", urdf="irmv.urdf",
               mesh_search_paths=[str(asset / "meshes")], dof_order=meta["joint_names"])
    metadata = json.loads((asset / "config/robot_metadata.json").read_text())
    cfg["ik_map"].update(hips=metadata["root_body"], chest="torso_link")
    for side in ("left", "right"):
        cfg["ik_map"][side + "_wrist"] = next(
            body for body in meta["tracked_bodies"] if body.startswith(side + "_") and "wrist" in body
        )
    # The user reviews the raw IK output. No grounding/stabilizer pass may
    # change the input targets or translate the solved root afterward.
    cfg["retarget"].update(
        apply_feet_stabilizer=False,
        foot_clamp_anti_penetration=False,
        foot_clamp_anti_float=False,
        clip_floor_snap=False,
        ground_collision_weight=0.0,
    )
    (irmv / "robot.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    # FK confirmed that both actual URDF zero poses have forward forearms.
    # Zero-elbow calibration was accepted by the user on 2026-12-01.
    cal = {name: 0.0 for name in meta["joint_names"]}
    (irmv / "r2r_calibration_g1.yaml").write_text(yaml.safe_dump(dict(
        kind="robot_to_robot", source_robot="g1", target_robot="irmv", calibrated_joint_q=cal)))
    header = ["root_pos_x(m)", "root_pos_y(m)", "root_pos_z(m)",
              "root_rot_w", "root_rot_x", "root_rot_y", "root_rot_z"]
    g1cfg = yaml.safe_load((g1 / "robot.yaml").read_text())
    header += [f"dof_{n}(rad)" for n in g1cfg["dof_order"]]
    out = ROOT / "data/r2r_input/lafan"
    out.mkdir(parents=True, exist_ok=True)
    sources = []
    for p in sorted((ROOT / "data/lafan1_g1").glob("*.csv")):
        x = np.loadtxt(p, delimiter=",", ndmin=2)
        if x.shape[1] != 36 or not np.isfinite(x).all():
            raise ValueError(f"Invalid LAFAN input: {p}")
        # LAFAN CSV is headerless, xyz + quaternion xyzw + G1's 29 joints, 30 Hz.
        x = np.concatenate((x[:, :3], x[:, [6, 3, 4, 5]], x[:, 7:]), axis=1)
        np.savetxt(out / p.name, x, delimiter=",", header=",".join(header), comments="", fmt="%.8f")
        sources.append(dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), frames=len(x)))
    (out / "sources.json").write_text(json.dumps(dict(fps=30, license="CC BY-NC-ND 4.0", clips=sources), indent=2))
    print(f"Prepared {len(sources)} LAFAN clips and IRMV/G1 presets in {presets}")


if __name__ == "__main__":
    main()
