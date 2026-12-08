"""Retain IRMV v1.2 connectors and attach only the matching G1 rubber palms.

No G1 wrist-yaw support shell is installed. The original connector and rubber
palm form one rigid terminal body with summed, source-backed mass and inertia.
Joint origins, axes, limits and action dimensions are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from hand_overlay import apply_hand_overlay

ROOT = Path(__file__).resolve().parents[2]


def fmt(values):
    return " ".join(format(float(v), ".17g") for v in values)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def inertial(link):
    node = link.find("inertial")
    mass = float(node.find("mass").get("value"))
    center = np.fromstring(node.find("origin").get("xyz"), sep=" ")
    r = Rotation.from_euler("xyz", np.fromstring(node.find("origin").get("rpy", "0 0 0"), sep=" ")).as_matrix()
    a = {k: float(v) for k, v in node.find("inertia").attrib.items()}
    tensor = np.array([[a["ixx"], a["ixy"], a["ixz"]],
                       [a["ixy"], a["iyy"], a["iyz"]],
                       [a["ixz"], a["iyz"], a["izz"]]])
    return mass, center, r @ tensor @ r.T


def inertial_xml(mass, center, tensor):
    node = ET.Element("inertial")
    ET.SubElement(node, "origin", xyz=fmt(center), rpy="0 0 0")
    ET.SubElement(node, "mass", value=str(mass))
    ET.SubElement(node, "inertia", **{k: format(float(tensor[i, j]), ".17g") for k, i, j in (
        ("ixx", 0, 0), ("iyy", 1, 1), ("izz", 2, 2), ("ixy", 0, 1), ("ixz", 0, 2), ("iyz", 1, 2))})
    return node


def independent_inertia_check(parts, combined_mass, combined_com, combined_tensor):
    xml = ET.Element("mujoco")
    ET.SubElement(xml, "compiler", fusestatic="false", inertiafromgeom="false")
    world = ET.SubElement(xml, "worldbody")
    base = ET.SubElement(world, "body", name="connector")
    ET.SubElement(base, "freejoint")
    for i, (mass, center, tensor) in enumerate(parts):
        body = base if i == 0 else ET.SubElement(base, "body", name="fixed_palm")
        ET.SubElement(body, "inertial", mass=str(mass), pos=fmt(center),
            fullinertia=fmt([tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]]))
    m = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    full = np.empty((m.nv, m.nv))
    mujoco.mj_fullM(m, d, full)
    origin_tensor = combined_tensor + combined_mass * (
        np.dot(combined_com, combined_com)*np.eye(3) - np.outer(combined_com, combined_com))
    error = float(np.max(np.abs(full[3:6, 3:6] - origin_tensor)))
    com_error = float(np.max(np.abs(d.subtree_com[1] - combined_com)))
    assert abs(m.body_mass.sum() - combined_mass) < 1e-12
    assert error < 1e-12 and com_error < 1e-12
    return {"max_inertia_error_kg_m2": error, "max_com_error_m": com_error, "status": "PASS"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset-dir", type=Path, required=True)
    ap.add_argument("--g1-package", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    asset, donor = args.asset_dir.resolve(), args.g1_package.resolve()
    source_path = asset / "provenance/original.urdf"
    source = ET.parse(source_path).getroot()
    donor_urdf = donor / "provenance/g1_custom_collision_29dof.urdf"
    donor_root = ET.parse(donor_urdf).getroot()
    provenance = asset / "provenance/g1_rubber_palms"
    provenance.mkdir(parents=True, exist_ok=True)
    shutil.copy2(donor_urdf, provenance / donor_urdf.name)
    source_files = [source_path, provenance / donor_urdf.name]
    before = {j.get("name"): ET.tostring(j, encoding="unicode")
              for j in ET.parse(asset / "urdf/irmv_humanoid.urdf").findall("joint")}
    bodies, audit = {}, []
    raw_mass = sum(float(l.find("inertial/mass").get("value")) for l in source.findall("link"))
    for side, sign in (("left", 1), ("right", -1)):
        name = side + "_wrist_end_link"
        source_link = source.find(f"link[@name='Humanoid_{side}_forearm_pitch']")
        if source_link is None:
            raise ValueError("Expected the supplied connector-only v1.2 terminal link")
        connector_path = asset / f"meshes/visual/Humanoid_{side}_forearm_pitch.stl"
        palm_path = donor / f"meshes/original/{side}_rubber_hand.STL"
        frozen_palm = provenance / palm_path.name
        shutil.copy2(palm_path, frozen_palm)
        source_files += [connector_path, frozen_palm]
        connector = trimesh.load(connector_path, force="mesh", process=False)
        palm = trimesh.load(palm_path, force="mesh", process=False)
        # CAD end face center and donor palm mounting origin are expressed in
        # their own supplied frames. Both retain their original orientation.
        target = np.array([0.066, sign * 0.033, 0.0])
        connector_patch = ((np.max(np.abs(connector.triangles[:, :, 0]-target[0]), axis=1) < 3e-6)
                           & (connector.face_normals[:, 0] > .99999))
        if connector_patch.sum() < 4:
            raise ValueError(f"Cannot identify {side} connector output plane")
        triangles = connector.triangles[connector_patch]
        center = np.average(triangles.mean(axis=1), axis=0, weights=connector.area_faces[connector_patch])
        assert np.max(np.abs(center-target)) < 3e-6
        palm_patch = ((np.max(np.abs(palm.triangles[:, :, 0]), axis=1) < 5e-6)
                      & (palm.face_normals[:, 0] < -.99999))
        assert palm_patch.sum() > 20
        mounted_palm = palm.copy()
        mounted_palm.apply_translation(target)
        mounting_vertices = mounted_palm.triangles[palm_patch].reshape(-1, 3)
        plane_error = float(np.max(np.abs(mounting_vertices[:, 0]-center[0])))
        overlap_bound = float(max(0., connector.bounds[1, 0]-mounted_palm.bounds[0, 0]))
        assert plane_error < 1e-6 and overlap_bound < 1e-6
        # Check connector contains no remaining distal fingers/palm, and hand
        # lies on the outward side rather than inside the retained bracket.
        assert connector.bounds[1, 0] <= target[0] + 1e-6
        assert mounted_palm.bounds[1, 0] > target[0] + .1
        connector_data = inertial(source_link)
        palm_link = donor_root.find(f"link[@name='{side}_rubber_hand']")
        pm, pc, pi = inertial(palm_link)
        assert pm == .17
        parts = [connector_data, (pm, pc + target, pi)]
        mass = sum(p[0] for p in parts)
        com = sum(p[0]*p[1] for p in parts) / mass
        tensor = sum(p[2] + p[0]*(np.dot(p[1]-com, p[1]-com)*np.eye(3)-np.outer(p[1]-com, p[1]-com)) for p in parts)
        assert np.linalg.eigvalsh(tensor).min() > 0
        independent = independent_inertia_check(parts, mass, com, tensor)
        combined = trimesh.util.concatenate([connector, mounted_palm])
        filename = f"visual/irmv_{side}_connector_g1_rubber_hand.stl"
        combined.export(asset / "meshes" / filename)
        reloaded = trimesh.load(asset / "meshes" / filename, force="mesh", process=False)
        assert len(reloaded.faces) == len(connector.faces) + len(palm.faces)
        assert np.max(np.abs(reloaded.bounds-combined.bounds)) < 1e-7
        node = inertial_xml(mass, com, tensor)
        bodies[name] = {"mass": mass, "com": fmt(com),
            "fullinertia": fmt([tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]]),
            "inertial_urdf_xml": ET.tostring(node, encoding="unicode"),
            "visual_mesh": filename, "bounds": combined.bounds.tolist(),
            "visual_components": [
                {"mesh": f"visual/Humanoid_{side}_forearm_pitch.stl", "xyz": [0, 0, 0], "rpy": [0, 0, 0]},
                {"mesh": f"visual/{side}_rubber_hand.STL", "xyz": target.tolist(), "rpy": [0, 0, 0]}],
            "retained_connector": {"source_link": source_link.get("name"), "mass_kg": connector_data[0],
                "com_m": connector_data[1].tolist(), "inertia_at_com_kg_m2": connector_data[2].tolist(),
                "mesh_sha256": sha(connector_path)},
            "rubber_palm_only": {"source_link": side+"_rubber_hand", "mass_kg": pm,
                "com_in_palm_frame_m": pc.tolist(), "inertia_at_com_in_palm_axes_kg_m2": pi.tolist(),
                "mesh_sha256": sha(palm_path)},
            "palm_to_connector_transform": {"xyz_m": target.tolist(), "rpy_rad": [0, 0, 0]},
            "g1_wrist_yaw_shell_included": False}
        shutil.copy2(palm_path, asset / f"meshes/visual/{side}_rubber_hand.STL")
        audit.append({"side": side, "connector_mass_kg": connector_data[0], "rubber_hand_mass_kg": pm,
            "total_terminal_mass_kg": mass, "total_com_m": com.tolist(),
            "total_inertia_at_com_kg_m2": tensor.tolist(), "connector_retained": True,
            "g1_wrist_yaw_shell_included": False, "mount_translation_m": target.tolist(),
            "mount_rpy_rad": [0, 0, 0], "measured_connector_face_center_m": center.tolist(),
            "connector_face_triangles": int(connector_patch.sum()), "palm_mount_face_triangles": int(palm_patch.sum()),
            "max_mating_plane_error_m": plane_error, "max_possible_axial_overlap_m": overlap_bound,
            "independent_mujoco_inertia_check": independent})
    config = {"kind": "irmv_connector_g1_rubber_hand", "units": {"length": "m", "mass": "kg", "angle": "rad", "inertia": "kg*m^2"},
        "note": "Retain v1.2 IRMV connectors and their source mass/CoM/inertia; add only matching left/right G1 rubber palms. No G1 wrist shell and no extra 90-degree roll. Rigid composition keeps all source joint frames and 25 actions.",
        "source_files": [{"path": str(p.relative_to(asset)), "sha256": sha(p)} for p in source_files],
        "bodies": bodies}
    write(asset / "config/hand_replacement.json", config)
    apply_hand_overlay(asset)
    after = {j.get("name"): ET.tostring(j, encoding="unicode")
             for j in ET.parse(asset / "urdf/irmv_humanoid.urdf").findall("joint")}
    assert before == after
    revision_path = asset / "config/source_revision.json"
    revision = json.loads(revision_path.read_text())
    revision.update(status="PENDING_USER_MODEL_REVIEW", hand_configuration=config["kind"],
        training_authorized=False, retargeting_approval="Not run for this model; user requests URDF review before next step")
    write(revision_path, revision)
    write(args.out, {"status": "PASS_STATIC_MOUNT_AND_INERTIA", "sides": audit,
        "mass_before_palms_kg": raw_mass, "mass_after_palms_kg": raw_mass + .34,
        "all_joint_frames_and_limits_unchanged": True, "extra_hand_roll_applied": False,
        "active_joints_added": 0, "training_started": False, "next_step_authorized": False,
        "scope": "Measured mating planes, connector mesh preservation and independent inertia checks. Hole-pattern compatibility and a manufactured adapter are not established."})
    print(json.dumps({"asset": str(asset), "report": str(args.out), "mass_after_kg": raw_mass+.34, "sides": audit}, indent=2))


if __name__ == "__main__":
    main()
