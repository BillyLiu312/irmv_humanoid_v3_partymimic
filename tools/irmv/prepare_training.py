"""Resolve real robot parameters and generate bounded, actuated training assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import yaml

from training_reference import load_reference
from hand_overlay import apply_hand_overlay, load_hand_replacement

BUNDLE = Path(__file__).resolve().parents[2]
ASSET = BUNDLE / "assets/irmv_humanoid"
FIELDS = (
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


def resolve_parameters(asset=ASSET):
    config = yaml.safe_load((asset / "config/robot_parameters.yaml").read_text())
    metadata = json.loads((asset / "config/robot_metadata.json").read_text())
    names = metadata["joint_names"]
    source = ET.parse(asset / "provenance/original.urdf").getroot()
    source_joints = {j.get("name"): j for j in source.findall("joint")}
    reference = load_reference(asset)
    errors, resolved = [], {}
    if config.get("collision_model") not in ("convex", "primitive"):
        errors.append("collision_model must be convex or primitive")
    height = config.get("initial_root_height_m")
    if (
        not isinstance(height, (int, float))
        or isinstance(height, bool)
        or not math.isfinite(height)
        or height <= 0
    ):
        errors.append(
            "initial_root_height_m: supply a positive standing-pose root height"
        )
    if set(config.get("joints", {})) != set(names):
        errors.append("joints must contain exactly the 27 source joint names")
    if set(config.get("defaults", {})) - set(FIELDS):
        errors.append("unknown default parameter fields")
    fixed = config.get("fixed_joints", {})
    if set(fixed) - {"neck_yaw", "neck_pitch", "neck_yaw_joint", "neck_pitch_joint"} or any(
        value != 0 for value in fixed.values()
    ):
        errors.append("Only neck yaw/pitch joints fixed at zero are currently supported")
    for name in names:
        entry = config.get("joints", {}).get(name, {})
        if not isinstance(entry, dict):
            errors.append(f"{name}: expected a parameter mapping")
            continue
        if set(entry) - set(FIELDS):
            errors.append(f"{name}: unknown parameter fields")
        row = {**config.get("defaults", {}), **entry}
        limit = source_joints[name].find("limit")
        expected = dict(limit.attrib) if limit is not None else {}
        expected.update(reference["joints"].get(name, {}))
        for key in FIELDS:
            if key in expected and row.get(key) != float(expected[key]):
                errors.append(
                    f"{name}.{key}: differs from authoritative URDF/training reference"
                )
        for field in FIELDS:
            value = row.get(field)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                errors.append(f"{name}.{field}: missing finite number")
        if any(
            not isinstance(row.get(k), (int, float))
            or isinstance(row.get(k), bool)
            or not math.isfinite(row[k])
            for k in FIELDS
        ):
            for key in ("effort", "velocity", "stiffness"):
                if isinstance(row.get(key), (int, float)) and row[key] <= 0:
                    errors.append(
                        f"{name}.{key}: must be positive for the current 27-actuator adapter"
                    )
            continue
        if (
            not row["lower"] < row["upper"]
            or not row["lower"] <= row["default_pos"] <= row["upper"]
        ):
            errors.append(
                f"{name}: require lower <= default_pos <= upper and lower < upper"
            )
        if any(row[k] <= 0 for k in ("effort", "velocity", "stiffness")):
            errors.append(f"{name}: effort, velocity and stiffness must be positive")
        if any(
            row[k] < 0
            for k in ("damping", "armature", "passive_damping", "frictionloss")
        ):
            errors.append(
                f"{name}: damping, armature and frictionloss cannot be negative"
            )
        resolved[name] = row
    return config, resolved, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate parameters without generating files",
    )
    parser.add_argument("--asset-dir", type=Path, default=ASSET)
    parser.add_argument("--allow-provisional", action="store_true",
                        help="Generate geometry-review assets while latest limits are pending; never use for training")
    args = parser.parse_args()
    asset = args.asset_dir.resolve()
    revision_path = asset / "config/source_revision.json"
    if revision_path.is_file():
        revision = json.loads(revision_path.read_text())
        if revision.get("limits_status") != "confirmed" and not args.allow_provisional:
            raise SystemExit("Latest waist/red-marked limits are pending; this candidate is for geometry review only")
    config, params, errors = resolve_parameters(asset)
    if errors:
        print(f"TRAINING PARAMETERS INCOMPLETE: {len(errors)} issue(s)")
        for error in errors[:14]:
            print("  " + error)
        if len(errors) > 14:
            print(
                f"  ... and {len(errors) - 14} more; see defaults/joints in robot_parameters.yaml"
            )
        raise SystemExit(2)
    if args.check:
        print(
            "Training parameter schema PASS (values still require hardware verification)"
        )
        return
    suffix = "_primitive" if config["collision_model"] == "primitive" else ""
    apply_hand_overlay(asset)
    urdf = ET.parse(asset / f"urdf/irmv_humanoid{suffix}.urdf").getroot()
    for joint in urdf.findall("joint"):
        row = params[joint.get("name")]
        if joint.get("name") in config.get("fixed_joints", {}):
            joint.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics"):
                element = joint.find(tag)
                if element is not None:
                    joint.remove(element)
            continue
        joint.set("type", "revolute")
        limit = joint.find("limit")
        if limit is None:
            limit = ET.SubElement(joint, "limit")
        limit.attrib.update(
            {k: str(row[k]) for k in ("lower", "upper", "effort", "velocity")}
        )
        dynamics = joint.find("dynamics")
        if dynamics is None:
            dynamics = ET.SubElement(joint, "dynamics")
        dynamics.attrib.update(
            damping=str(row["passive_damping"]), friction=str(row["frictionloss"])
        )
    model = ET.parse(asset / f"mjcf/irmv_humanoid{suffix}.xml").getroot()
    model.find("worldbody/body").set("pos", f"0 0 {config['initial_root_height_m']}")
    fixed = config.get("fixed_joints", {})
    params = {name: row for name, row in params.items() if name not in fixed}
    for body in model.findall(".//body"):
        for joint in list(body.findall("joint")):
            if joint.get("name") in fixed:
                body.remove(joint)
    for joint in model.findall(".//body/joint"):
        row = params[joint.get("name")]
        joint.attrib.update(
            limited="true",
            range=f"{row['lower']} {row['upper']}",
            damping=str(row["passive_damping"]),
            frictionloss=str(row["frictionloss"]),
            armature=str(row["armature"]),
        )
    # These position actuators make the training MJCF usable on CPU too. mjlab's EntityCfg
    # replaces them with equivalent BuiltinPositionActuatorCfg entries.
    actuators = ET.SubElement(model, "actuator")
    for name, row in params.items():
        ET.SubElement(
            actuators,
            "position",
            name=name + "_actuator",
            joint=name,
            kp=str(row["stiffness"]),
            kv=str(row["damping"]),
            forcelimited="true",
            forcerange=f"{-row['effort']} {row['effort']}",
        )
    import numpy as np

    values = {
        "joint_names": list(params),
        "parameters": params,
        "fixed_joints": fixed,
        "parameter_sha256": hashlib.sha256(
            (asset / "config/robot_parameters.yaml").read_bytes()
        ).hexdigest(),
        "source_sha256": hashlib.sha256(
            (asset / "provenance/original.urdf").read_bytes()
        ).hexdigest(),
        "training_source_sha256": load_reference(asset).get("source_sha256"),
        "upper_body_source_sha256": load_reference(asset).get(
            "upper_body_source_sha256"
        ),
        "initial_root_height_m": config["initial_root_height_m"],
        "collision_model": config["collision_model"],
    }
    if load_hand_replacement(asset) is not None:
        values["hand_replacement_sha256"] = hashlib.sha256(
            (asset / "config/hand_replacement.json").read_bytes()).hexdigest()
    # Check the in-memory result before updating any generated training files.
    xml = ET.tostring(model, encoding="unicode")
    check_model = mujoco.MjModel.from_xml_string(
        xml,
        assets={
            str(p.relative_to(asset)): p.read_bytes()
            for p in (asset / "meshes").rglob("*.stl")
        },
    )
    count = len(params)
    assert (
        check_model.nq == count + 7
        and check_model.nv == count + 6
        and check_model.nu == count
    )
    assert np.isfinite(check_model.body_inertia).all()
    metadata = json.loads((asset / "config/robot_metadata.json").read_text())
    # PartyMimic FK skips fixed bodies, so do not track the now rigid head.
    values["tracked_bodies"] = [
        name
        for name in metadata["tracked_bodies"]
        if check_model.body_jntnum[check_model.body(name).id] > 0
    ]
    values["source_joint_names"] = metadata["joint_names"]
    values["root_body"] = metadata["root_body"]
    alignment = asset / "config/description_alignment.json"
    if alignment.is_file():
        values["description_alignment_sha256"] = hashlib.sha256(alignment.read_bytes()).hexdigest()
    assert tuple(
        check_model.joint(i).name for i in range(1, check_model.njnt)
    ) == tuple(params)
    for root, path in (
        (urdf, asset / "urdf/irmv_humanoid_train.urdf"),
        (model, asset / "mjcf/irmv_humanoid_train.xml"),
    ):
        ET.indent(root, space="  ")
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    (asset / "config/resolved_parameters.json").write_text(
        json.dumps(values, indent=2) + "\n"
    )
    print("Generated training URDF, MJCF and resolved_parameters.json")


if __name__ == "__main__":
    main()
