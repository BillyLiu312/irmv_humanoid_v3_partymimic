"""Replace the two terminal hand bodies with G1 wrist-yaw shells and rubber hands."""
from __future__ import annotations

import copy
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from hand_overlay import apply_hand_overlay

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "assets/irmv_humanoid"


def fmt(values):
    return " ".join(f"{x:.15g}" for x in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, default=ASSET)
    parser.add_argument("--donor-dir", type=Path, default=ROOT / "data/hhtools_robots/g1")
    args = parser.parse_args()
    asset = args.asset_dir.resolve()
    source = args.donor_dir.resolve()
    dest = asset / "provenance/g1_hands"
    dest.mkdir(parents=True, exist_ok=True)
    urdf = source / "g1_custom_collision_29dof.urdf"
    shutil.copy2(urdf, dest / urdf.name)
    robot = ET.parse(urdf).getroot()
    files = [dest / urdf.name]
    mount_path = asset / "config/g1_hand_mount.json"
    mount_config = json.loads(mount_path.read_text()) if mount_path.is_file() else None
    if mount_config is not None:
        files.append(mount_path)
    bodies = {}
    for side in ("left", "right"):
        joint = robot.find(f"joint[@name='{side}_hand_palm_joint']")
        xyz = np.fromstring(joint.find("origin").get("xyz"), sep=" ")
        rotation = Rotation.from_euler("xyz", np.fromstring(joint.find("origin").get("rpy"), sep=" ")).as_matrix()
        mount = mount_config["sides"][side] if mount_config is not None else dict(rpy=[0, 0, 0], translation=[0, 0, 0])
        mount_r = Rotation.from_euler("xyz", mount["rpy"]).as_matrix()
        mount_t = np.asarray(mount["translation"])
        pieces, masses, centers, inertias = [], [], [], []
        for name, r, t in ((side+"_wrist_yaw_link", np.eye(3), np.zeros(3)),
                           (side+"_rubber_hand", rotation, xyz)):
            r, t = mount_r @ r, mount_r @ t + mount_t
            link = robot.find(f"link[@name='{name}']")
            path = source / link.find("visual/geometry/mesh").get("filename")
            frozen = dest / path.name
            shutil.copy2(path, frozen)
            files.append(frozen)
            mesh = trimesh.load(path, force="mesh")
            transform = np.eye(4)
            transform[:3,:3] = r
            transform[:3,3] = t
            mesh.apply_transform(transform)
            pieces.append(mesh)
            inertial = link.find("inertial")
            masses.append(float(inertial.find("mass").get("value")))
            local_com = np.fromstring(inertial.find("origin").get("xyz"), sep=" ")
            centers.append(r @ local_com + t)
            local_r = Rotation.from_euler("xyz", np.fromstring(inertial.find("origin").get("rpy"), sep=" ")).as_matrix()
            a = {k:float(v) for k,v in inertial.find("inertia").attrib.items()}
            inertia = np.array([[a['ixx'],a['ixy'],a['ixz']],[a['ixy'],a['iyy'],a['iyz']],[a['ixz'],a['iyz'],a['izz']]])
            inertias.append(r @ local_r @ inertia @ local_r.T @ r.T)
        mass = sum(masses)
        center = np.average(centers, axis=0, weights=masses)
        inertia = sum(i + m*(np.dot(c-center,c-center)*np.eye(3)-np.outer(c-center,c-center))
                      for i,m,c in zip(inertias,masses,centers))
        assert np.linalg.eigvalsh(inertia).min() > 0
        mesh = trimesh.util.concatenate(pieces)
        mesh_name = f"visual/g1_{side}_hand_assembly.stl"
        mesh.export(asset / "meshes" / mesh_name)
        mesh.convex_hull.export(asset / f"meshes/collision/{side}_wrist_end_link.stl")
        inertial = ET.Element("inertial")
        ET.SubElement(inertial,"origin",xyz=fmt(center),rpy="0 0 0")
        ET.SubElement(inertial,"mass",value=str(mass))
        ET.SubElement(inertial,"inertia",**{k:f"{inertia[i,j]:.15g}" for k,i,j in
                     [('ixx',0,0),('iyy',1,1),('izz',2,2),('ixy',0,1),('ixz',0,2),('iyz',1,2)]})
        bodies[side+"_wrist_end_link"] = dict(mass=mass, com=fmt(center),
            fullinertia=fmt([inertia[0,0],inertia[1,1],inertia[2,2],inertia[0,1],inertia[0,2],inertia[1,2]]),
            inertial_urdf_xml=ET.tostring(inertial,encoding="unicode"), visual_mesh=mesh_name,
            bounds=mesh.bounds.tolist(), donor_bodies=[side+"_wrist_yaw_link",side+"_rubber_hand"],
            assembly_mount_transform=mount,
            donor_palm_fixed_transform=copy.deepcopy(joint.find("origin").attrib))
    config = dict(kind="g1_rubber_hand_assembly", units=dict(length="m",mass="kg"),
                  note="Rigid donor wrist-yaw shell plus rubber hand; IRMV wrist origins, axes and joint count retained. Only G1 donor masses and inertias are used, transformed with the installation. No old IRMV hand inertias or extra adapter mass are used.",
                  source_files=[dict(path=str(p.relative_to(asset)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],
                  bodies=bodies)
    (asset / "config/hand_replacement.json").write_text(json.dumps(config,indent=2)+"\n")
    apply_hand_overlay(asset)
    print(json.dumps(config,indent=2))


if __name__ == "__main__":
    main()
