"""Read explicit Isaac Lab settings without importing or executing the source script.

URDF supplies geometry, axes, inertia and angle limits. The supplied training
script supplies actuator limits, gains and armature for matched joints only.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import re


def expression(node, constants):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return constants[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [expression(item, constants) for item in node.elts]
    if isinstance(node, ast.Dict):
        return {
            expression(k, constants): expression(v, constants)
            for k, v in zip(node.keys, node.values)
        }
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -expression(node.operand, constants)
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "math"
        and node.attr == "pi"
    ):
        return math.pi
    if isinstance(node, ast.BinOp):
        left, right = (
            expression(node.left, constants),
            expression(node.right, constants),
        )
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Pow):
            return left**right
    raise ValueError(f"Unsupported configuration expression: {ast.dump(node)}")


def load_reference(asset: Path):
    path = asset / "provenance/irmv_v3.py"
    if not path.is_file():
        return {"joints": {}}
    tree = ast.parse(path.read_text())
    constants = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            if node.targets[0].id != "IRMV_V3_CFG":
                constants[node.targets[0].id] = expression(node.value, constants)
    # Select the active IRMV configuration, not unused constructor expressions.
    cfg = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "IRMV_V3_CFG" for t in node.targets)
    )
    kwargs = {item.arg: item.value for item in cfg.keywords}
    actuator_calls = kwargs["actuators"]
    initial = {item.arg: item.value for item in kwargs["init_state"].keywords}
    pose = expression(initial["joint_pos"], constants)
    import xml.etree.ElementTree as ET

    names = [
        j.get("name")
        for j in ET.parse(asset / "provenance/original.urdf").getroot().findall("joint")
    ]
    rows, groups, covered_pose_patterns = {}, [], set()
    fields = {
        "effort_limit_sim": "effort",
        "velocity_limit_sim": "velocity",
        "stiffness": "stiffness",
        "damping": "damping",
        "armature": "armature",
    }
    for group_key, call in zip(actuator_calls.keys, actuator_calls.values):
        if not isinstance(call.func, ast.Name) or call.func.id != "ImplicitActuatorCfg":
            raise ValueError("Expected an explicit ImplicitActuatorCfg")
        values = {item.arg: expression(item.value, constants) for item in call.keywords}
        matched = []
        for name in names:
            # Only the suffix differs between the old locomotion config and this URDF.
            isaac_name = name if name.endswith("_joint") else name + "_joint"
            if not any(
                re.fullmatch(pat, isaac_name) for pat in values["joint_names_expr"]
            ):
                continue
            if name in rows:
                raise ValueError(f"Multiple actuator groups match {name}")
            row = {}
            # Isaac Lab initializes the joint position buffer to zero, then
            # overwrites only the patterns in cfg.init_state.joint_pos.
            row["default_pos"] = 0.0
            for source, target in fields.items():
                value = values[source]
                if isinstance(value, dict):
                    matches = [
                        v for pat, v in value.items() if re.fullmatch(pat, isaac_name)
                    ]
                    if len(matches) != 1:
                        raise ValueError(
                            f"{name}.{target}: expected one parameter match"
                        )
                    value = matches[0]
                row[target] = float(value)
            for pat, value in pose.items():
                if re.fullmatch(pat, isaac_name):
                    row["default_pos"] = float(value)
                    covered_pose_patterns.add(pat)
            rows[name] = row
            matched.append(name)
        if not matched:
            raise ValueError("An actuator group matched no URDF joints")
        groups.append({"group": expression(group_key, constants), "joints": matched})
    if covered_pose_patterns != set(pose):
        raise ValueError(
            "Some explicit initial-pose patterns matched no actuated joint"
        )
    pos = expression(initial["pos"], constants)
    if pos[:2] != [0.0, 0.0]:
        raise ValueError("Nonzero initial xy requires an explicit root-pose adapter")
    user_path = asset / "config/upper_body_reference.json"
    supplemental = {}
    if user_path.is_file():
        user = json.loads(user_path.read_text())
        for name in user["joint_names"]:
            if name not in names or name in rows:
                raise ValueError(
                    f"Invalid/overlapping upper-body reference joint: {name}"
                )
            rows[name] = {
                **user["parameters"],
                "armature": float(constants[user["armature_constant"]]),
            }
        joint_types = {}
        for name, override in user.get("joint_overrides", {}).items():
            if name not in user["joint_names"]:
                raise ValueError(f"Override joint outside upper-body group: {name}")
            rows[name].update(override.get("parameters", {}))
            if "armature_constant" in override:
                rows[name]["armature"] = float(constants[override["armature_constant"]])
            if "joint_type" in override:
                if override["joint_type"] != "revolute":
                    raise ValueError(
                        "Only an explicit bounded revolute override is supported"
                    )
                joint_types[name] = override["joint_type"]
        groups.append({"group": "upper_body_user", "joints": user["joint_names"]})
        supplemental = {
            "joint_type_overrides": joint_types,
            "upper_body_source": str(user_path.relative_to(asset)),
            "upper_body_source_sha256": hashlib.sha256(
                user_path.read_bytes()
            ).hexdigest(),
        }
    return dict(
        source=path.name,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        initial_root_height_m=float(pos[2]),
        joints=rows,
        groups=groups,
        **supplemental,
        default_position_semantics="Isaac Lab zero-initialized joint buffer, overwritten by explicit matching joint_pos patterns",
        note="Lower-body prior simulation settings plus explicit user upper-body settings. Pose/height not calibrated for whole-body v3.",
    )


def apply_urdf_limits(root, reference):
    for joint in root.findall("joint"):
        if joint.get("name") in reference.get("joint_type_overrides", {}):
            joint.set("type", reference["joint_type_overrides"][joint.get("name")])
        row = reference["joints"].get(joint.get("name"), {})
        for field in ("lower", "upper", "effort", "velocity"):
            if field in row:
                limit = joint.find("limit")
                if limit is None:
                    import xml.etree.ElementTree as ET

                    limit = ET.SubElement(joint, "limit")
                limit.set(field, str(row[field]))


def apply_passive_dynamics(root, parameters):
    """Write explicit user-configured passive losses without confusing them with Kd."""
    import xml.etree.ElementTree as ET

    for joint in root.findall("joint"):
        row = {
            **parameters.get("defaults", {}),
            **parameters["joints"][joint.get("name")],
        }
        values = {
            target: str(row[source])
            for source, target in (
                ("passive_damping", "damping"),
                ("frictionloss", "friction"),
            )
            if row.get(source) is not None
        }
        if values:
            dynamics = joint.find("dynamics")
            if dynamics is None:
                dynamics = ET.SubElement(joint, "dynamics")
            dynamics.attrib.update(values)
