"""Build the portable IRMV overlay from the two user-supplied CAD exports."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from training_reference import apply_passive_dynamics, apply_urdf_limits, load_reference
from hand_overlay import apply_hand_overlay

BUNDLE = Path(__file__).resolve().parents[2]
ASSET = BUNDLE / "assets/irmv_humanoid"
UPSTREAM = "8ee98945a36b4c4bd4288ba686989ec2029b3112"


def renamed(name):
    special = {
        "Humanoid_crotch": "base_link",
        "Humanoid_torso_yaw": "torso_link",
        "Humanoid_neck_pitch": "head_link",
        "Humanoid_left_forearm_roll": "left_wrist_end_link",
        "Humanoid_right_forearm_roll": "right_wrist_end_link",
        "Humanoid_left_forearm_pitch": "left_wrist_end_link",
        "Humanoid_right_forearm_pitch": "right_wrist_end_link",
    }
    return special.get(name, name.removeprefix("Humanoid_") + "_link")


def fmt(values):
    return " ".join(format(float(v), ".15g") for v in values)


def write_xml(root, path):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def stl_info(path):
    raw = path.read_bytes()
    faces = struct.unpack_from("<I", raw, 80)[0]
    dtype = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    vertices = np.frombuffer(raw, dtype=dtype, offset=84)["v"].reshape(-1, 3)
    return dict(
        bytes=len(raw),
        triangles=faces,
        sha256=hashlib.sha256(raw).hexdigest(),
        bounds=[vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
    )


def mjcf(urdf, bounds, primitive, root_height, reference=None):
    model = ET.Element("mujoco", model="irmv_humanoid")
    ET.SubElement(
        model,
        "compiler",
        angle="radian",
        meshdir="../meshes",
        autolimits="true",
        inertiafromgeom="false",
        fusestatic="false",
    )
    ET.SubElement(
        model,
        "option",
        timestep="0.005",
        integrator="implicitfast",
        gravity="0 0 -9.81",
    )
    defaults = ET.SubElement(model, "default")
    vis = ET.SubElement(defaults, "default", {"class": "visual"})
    ET.SubElement(
        vis,
        "geom",
        type="mesh",
        contype="0",
        conaffinity="0",
        group="2",
        density="0",
        rgba="0.752941 0.752941 0.752941 1",
    )
    col = ET.SubElement(defaults, "default", {"class": "collision"})
    ET.SubElement(
        col,
        "geom",
        group="3",
        density="0",
        condim="3",
        friction="0.8 0.005 0.0001",
        rgba="0.2 0.6 0.9 0.35",
    )
    assets = ET.SubElement(model, "asset")
    links = {link.get("name"): link for link in urdf.findall("link")}
    children = {}
    for j in urdf.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)
    for name, link in links.items():
        visual_path = (
            link.find("visual/geometry/mesh").get("filename").removeprefix("../meshes/")
        )
        ET.SubElement(assets, "mesh", name=name + "_visual", file=visual_path)
        if not primitive:
            ET.SubElement(
                assets, "mesh", name=name + "_collision", file=f"collision/{name}.stl"
            )
    world = ET.SubElement(model, "worldbody")
    root_body = ET.SubElement(
        world, "body", name="base_link", pos=fmt([0, 0, root_height])
    )
    ET.SubElement(root_body, "freejoint", name="floating_base")

    def populate(body, name):
        link = links[name]
        inertial = link.find("inertial")
        origin = inertial.find("origin")
        if not np.allclose(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "), 0):
            raise ValueError(
                "Rotate inertia into the link frame before using fullinertia"
            )
        inertia = inertial.find("inertia")
        ET.SubElement(
            body,
            "inertial",
            pos=origin.get("xyz"),
            mass=inertial.find("mass").get("value"),
            fullinertia=" ".join(
                inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
            ),
        )
        ET.SubElement(
            body,
            "geom",
            {"name": name + "_visual", "class": "visual", "mesh": name + "_visual"},
        )
        attrs = {"name": name + "_collision", "class": "collision"}
        if primitive:
            lo, hi = np.array(bounds[name])
            attrs.update(type="box", pos=fmt((lo + hi) / 2), size=fmt((hi - lo) / 2))
        else:
            attrs.update(type="mesh", mesh=name + "_collision")
        ET.SubElement(body, "geom", attrs)
        for joint in children.get(name, []):
            child = joint.find("child").get("link")
            origin = joint.find("origin")
            quat_xyzw = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy"), sep=" ")
            ).as_quat()
            sub = ET.SubElement(
                body,
                "body",
                name=child,
                pos=origin.get("xyz"),
                quat=fmt(quat_xyzw[[3, 0, 1, 2]]),
            )
            hinge = ET.SubElement(
                sub,
                "joint",
                name=joint.get("name"),
                type="hinge",
                pos="0 0 0",
                axis=joint.find("axis").get("xyz"),
                limited="false",
            )
            limit = joint.find("limit")
            if joint.get("type") == "revolute" and limit is not None:
                hinge.set("limited", "true")
                hinge.set("range", f"{limit.get('lower')} {limit.get('upper')}")
            row = (reference or {"joints": {}})["joints"].get(joint.get("name"), {})
            if "armature" in row:
                hinge.set("armature", str(row["armature"]))
            populate(sub, child)

    populate(root_body, "base_link")
    # The shin and foot are separated in the tree by a small ankle-pitch body.
    # Their joint housings overlap in the CAD assembly, so treat these connected
    # assembly pairs like parent/child bodies. All other self-collisions stay on.
    contact = ET.SubElement(model, "contact")
    for side in ("left", "right"):
        ET.SubElement(
            contact,
            "exclude",
            body1=f"{side}_knee_link",
            body2=f"{side}_ankle_roll_link",
        )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=BUNDLE.parent)
    parser.add_argument(
        "--urdf-source",
        type=Path,
        help="authoritative URDF; defaults to irmv_v3_2611.urdf",
    )
    parser.add_argument("--source-package", type=Path,
                        help="CAD package supplying both URDF and meshes")
    parser.add_argument("--asset-dir", type=Path, default=ASSET,
                        help="Output asset directory; use a separate directory for a new revision")
    parser.add_argument("--report-dir", type=Path, default=BUNDLE / "reports")
    args = parser.parse_args()
    asset = args.asset_dir.resolve()
    sources = [args.source_package.resolve()] * 2 if args.source_package else [
        args.source_root / "IRMV_Humanoid_v1.1",
        args.source_root / "IRMV_Humanoid_v1.1 2",
    ]
    legacy_urdf = sources[1] / "urdf" / (sources[1].name + ".urdf") if args.source_package else sources[1] / "urdf/IRMV_Humanoid_v1.1.urdf"
    original_urdf = args.urdf_source or (
        legacy_urdf if args.source_package
        else args.source_root / "irmv_v3_2611.urdf")
    assert (
        legacy_urdf.read_bytes()
        == (legacy_urdf if args.source_package else sources[0] / "urdf/IRMV_Humanoid_v1.1.urdf").read_bytes()
    )
    for directory in (
        "urdf",
        "mjcf",
        "meshes/visual",
        "meshes/collision",
        "config",
        "provenance",
    ):
        (asset / directory).mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(original_urdf, asset / "provenance/original.urdf")
    script = args.source_root / "irmv_v3.py"
    if script.is_file():
        shutil.copy2(script, asset / "provenance/irmv_v3.py")
    shutil.copy2(legacy_urdf, asset / "provenance/legacy_v1_1.urdf")
    shutil.copy2(sources[1] / "package.xml", asset / "provenance/original_package.xml")
    urdf = ET.parse(original_urdf).getroot()
    reference = load_reference(asset)
    apply_urdf_limits(urdf, reference)
    config_path = asset / "config/robot_parameters.yaml"
    if config_path.is_file():
        apply_passive_dynamics(urdf, yaml.safe_load(config_path.read_text()))
    urdf.set("name", "irmv_humanoid")
    extension = urdf.find("mujoco")
    if extension is not None:
        urdf.remove(extension)
    mapping = {
        link.get("name"): renamed(link.get("name")) for link in urdf.findall("link")
    }
    bounds, comparison, hull_faces = {}, [], 0
    for link in urdf.findall("link"):
        old = link.get("name")
        name = mapping[old]
        link.set("name", name)
        file = old + ".stl"
        fine, simple = [stl_info(d / "meshes" / file) for d in sources]
        mesh = trimesh.load_mesh(sources[1] / "meshes" / file)
        hull = mesh.convex_hull
        hull.export(asset / "meshes/collision" / (name + ".stl"))
        hull_faces += len(hull.faces)
        bounds[name] = simple["bounds"]
        comparison.append(
            dict(
                link=old,
                fine=fine,
                simplified=simple,
                convex_hull_triangles=len(hull.faces),
                max_bounds_difference_m=float(
                    np.abs(np.array(fine["bounds"]) - simple["bounds"]).max()
                ),
            )
        )
        shutil.copy2(sources[1] / "meshes" / file, asset / "meshes/visual" / file)
        link.find("visual/geometry/mesh").set("filename", "../meshes/visual/" + file)
        link.find("collision/geometry/mesh").set(
            "filename", f"../meshes/collision/{name}.stl"
        )
        material = link.find("visual/material")
        if material is not None and not material.get("name"):
            material.set("name", name + "_material")
        print(
            name,
            "visual",
            simple["triangles"],
            "collision",
            len(hull.faces),
            flush=True,
        )
    joints = urdf.findall("joint")
    for joint in joints:
        for tag in ("parent", "child"):
            element = joint.find(tag)
            element.set("link", mapping[element.get("link")])
    # MuJoCo ignores relative directories in URDF mesh paths unless strippath is false.
    extension = ET.SubElement(urdf, "mujoco")
    ET.SubElement(
        extension,
        "compiler",
        strippath="false",
        discardvisual="false",
        fusestatic="false",
    )
    write_xml(urdf, asset / "urdf/irmv_humanoid.urdf")
    primitive_urdf = copy.deepcopy(urdf)
    for link in primitive_urdf.findall("link"):
        lo, hi = np.array(bounds[link.get("name")])
        collision = link.find("collision")
        collision.find("origin").set("xyz", fmt((lo + hi) / 2))
        geometry = collision.find("geometry")
        geometry.clear()
        ET.SubElement(geometry, "box", size=fmt(hi - lo))
    write_xml(primitive_urdf, asset / "urdf/irmv_humanoid_primitive.urdf")
    positions = {"base_link": np.zeros(3)}
    for joint in joints:
        positions[joint.find("child").get("link")] = positions[
            joint.find("parent").get("link")
        ] + np.fromstring(joint.find("origin").get("xyz"), sep=" ")
    lowest = min(positions[n][2] + b[0][2] for n, b in bounds.items())
    root_height = float(
        -lowest
    )  # neutral CAD pose: lowest mesh point at z=0; not a tuned standing pose
    for primitive in (False, True):
        suffix = "_primitive" if primitive else ""
        write_xml(
            mjcf(urdf, bounds, primitive, root_height, reference),
            asset / f"mjcf/irmv_humanoid{suffix}.xml",
        )
    metadata = dict(
        robot="irmv",
        root_body="base_link",
        source_link_to_body=mapping,
        joint_names=[j.get("name") for j in joints],
        joint_types={j.get("name"): j.get("type") for j in joints},
        authoritative_urdf=original_urdf.name,
        authoritative_urdf_sha256=hashlib.sha256(
            original_urdf.read_bytes()
        ).hexdigest(),
        geometry_source=sources[1].name,
        training_parameter_source=reference.get("source"),
        training_parameter_source_sha256=reference.get("source_sha256"),
        geometry_version_match=("Same supplied CAD package" if args.source_package
                                else "UNVERIFIED: v3 mesh files were not supplied"),
        tracked_bodies=[
            "base_link",
            "left_hip_roll_link",
            "left_knee_link",
            "left_ankle_roll_link",
            "right_hip_roll_link",
            "right_knee_link",
            "right_ankle_roll_link",
            "torso_link",
            "left_shoulder_roll_link",
            "left_elbow_link",
            "left_wrist_end_link",
            "right_shoulder_roll_link",
            "right_elbow_link",
            "right_wrist_end_link",
            "head_link",
        ],
        neutral_root_height_m=root_height,
        units=dict(length="m", mass="kg", angle="rad"),
        upstream_repo="https://github.com/Roboparty/PartyMimic",
        upstream_commit=UPSTREAM,
        mirror_augmentation=False,
        mirror_reason="Disabled pending full physical symmetry validation; axis mirror signs are audited separately.",
    )
    (asset / "config/robot_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    params = dict(
        description="Fill with measured/manufacturer IRMV parameters. null means unknown, never a default.",
        collision_model="convex",
        initial_root_height_m=None,
        defaults={
            k: None
            for k in (
                "lower",
                "upper",
                "effort",
                "velocity",
                "stiffness",
                "damping",
                "armature",
                "passive_damping",
                "frictionloss",
                "default_pos",
            )
        },
        joints={j.get("name"): {} for j in joints},
    )
    param_path = asset / "config/robot_parameters.yaml"
    if not param_path.exists():
        param_path.write_text(yaml.safe_dump(params, sort_keys=False))
    params = yaml.safe_load(param_path.read_text())
    for joint in joints:
        row = params["joints"].setdefault(joint.get("name"), {})
        limit = joint.find("limit")
        for key in ("lower", "upper", "effort", "velocity"):
            # Source-provided fields win. Missing values remain explicit unknowns.
            row[key] = (
                float(limit.get(key))
                if limit is not None and limit.get(key) is not None
                else None
            )
        dynamics = joint.find("dynamics")
        if dynamics is not None:
            for source, target in (
                ("damping", "passive_damping"),
                ("friction", "frictionloss"),
            ):
                if dynamics.get(source) is not None:
                    row[target] = float(dynamics.get(source))
    param_path.write_text(yaml.safe_dump(params, sort_keys=False))
    for name, row in reference["joints"].items():
        params["joints"][name].update(row)
    if "initial_root_height_m" in reference:
        params["initial_root_height_m"] = reference["initial_root_height_m"]
    param_path.write_text(yaml.safe_dump(params, sort_keys=False))
    # The base MJCF keeps all movable joints for inspection. The separate
    # training generator locks configured joints and creates its own ordering.
    for primitive in (False, True):
        suffix = "_primitive" if primitive else ""
        path = asset / f"mjcf/irmv_humanoid{suffix}.xml"
        model = ET.parse(path).getroot()
        for joint in model.findall(".//body/joint"):
            row = {**params.get("defaults", {}), **params["joints"][joint.get("name")]}
            for source, target in (
                ("passive_damping", "damping"),
                ("frictionloss", "frictionloss"),
            ):
                if row.get(source) is not None:
                    joint.set(target, str(row[source]))
        write_xml(model, path)
    (asset / "config/lower_body_reference.json").write_text(
        json.dumps(reference, indent=2) + "\n"
    )
    report = dict(
        selected_source=sources[1].name,
        legacy_urdfs_identical=True,
        authoritative_urdf=original_urdf.name,
        link_count=28,
        joint_count=27,
        total_mass_kg=sum(
            float(link.find("inertial/mass").get("value"))
            for link in urdf.findall("link")
        ),
        fine_triangles=sum(c["fine"]["triangles"] for c in comparison),
        simplified_triangles=sum(c["simplified"]["triangles"] for c in comparison),
        collision_hull_triangles=hull_faces,
        fine_mesh_bytes=sum(c["fine"]["bytes"] for c in comparison),
        simplified_mesh_bytes=sum(c["simplified"]["bytes"] for c in comparison),
        meshes=comparison,
    )
    (args.report_dir / "source_comparison.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    apply_hand_overlay(asset)


if __name__ == "__main__":
    main()
