"""Migrate a frozen IRMV embodiment and its motions to the upstream naming and wrist signs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

from training_reference import load_reference

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "42c884ad1f09a1784c6a774aa6c6131aa504891d"
REVERSED = ("left_forearm_yaw", "right_forearm_yaw", "right_forearm_pitch")
AUTHORIZATION = "依据最新的urdf改动训练urdf的三个关节方向，并统一link和joint名称和云端最新的urdf一致（最终的yaml json文件中的名称也一致），保持其他不变，重新做retargeting（如果需要）、训练和pico bridge修改并发布；手部以当前训练urdf为准。"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_xml(root, path):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def canonical_joint(name):
    return name.replace("torso_yaw", "waist_yaw").replace("forearm_yaw", "wrist_roll").replace("forearm_pitch", "wrist_pitch") + "_joint"


def canonical_body(name):
    return {"base_link": "pelvis", "head_link": "neck_pitch_link"}.get(
        name, name.replace("forearm_yaw_link", "wrist_roll_link").replace("wrist_end_link", "wrist_pitch_link")
    )


def rename_value(value, mapping):
    if isinstance(value, dict):
        return {mapping.get(key, key): rename_value(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [rename_value(item, mapping) for item in value]
    if isinstance(value, str):
        return mapping.get(value, value)
    return value


def rename_xml(root, mapping, reversed_names):
    for element in root.iter():
        for key, value in list(element.attrib.items()):
            element.set(key, mapping.get(value, value))
    for joint in root.findall("joint") + root.findall(".//body/joint"):
        if joint.get("name") in reversed_names:
            axis = joint.find("axis")
            if axis is not None:
                axis.set("xyz", " ".join(format(-float(value), ".15g") if float(value) else "0" for value in axis.get("xyz").split()))
            elif joint.get("axis") is not None:
                joint.set("axis", " ".join(format(-float(value), ".15g") if float(value) else "0" for value in joint.get("axis").split()))
    return root


def migrate_asset(baseline, upstream, asset):
    shutil.copytree(baseline, asset)
    old_metadata = json.loads((baseline / "config/robot_metadata.json").read_text())
    joints = {name: canonical_joint(name) for name in old_metadata["joint_names"]}
    bodies = {name: canonical_body(name) for name in old_metadata["source_link_to_body"].values()}
    mapping = {**joints, **bodies}
    for name, replacement in list(bodies.items()):
        for suffix in ("_visual", "_collision"):
            mapping[name + suffix] = replacement + suffix
    for name, replacement in joints.items():
        mapping[name + "_actuator"] = replacement + "_actuator"
    reversed_names = {joints[name] for name in REVERSED}
    cloud = ET.parse(upstream).getroot()
    assert set(joints.values()) == {joint.get("name") for joint in cloud.findall("joint")}
    assert set(bodies.values()) == {link.get("name") for link in cloud.findall("link")}
    for folder in ("urdf", "mjcf"):
        for path in (asset / folder).glob("*"):
            if path.suffix in (".xml", ".urdf"):
                write_xml(rename_xml(ET.parse(path).getroot(), mapping, reversed_names), path)
    source_path = asset / "provenance/original.urdf"
    shutil.copy2(source_path, source_path.with_name("previous_trained_original.urdf"))
    shutil.copy2(upstream, source_path.with_name("upstream_description_42c884a.urdf"))
    source_mapping = {**mapping, **{name: bodies[body] for name, body in old_metadata["source_link_to_body"].items()}}
    write_xml(rename_xml(ET.parse(source_path).getroot(), source_mapping, reversed_names), source_path)
    for path in (asset / "config").glob("*.json"):
        if path.name != "resolved_parameters.json":
            write(path, rename_value(json.loads(path.read_text()), source_mapping))
    params_path = asset / "config/robot_parameters.yaml"
    params_path.write_text(yaml.safe_dump(rename_value(yaml.safe_load(params_path.read_text()), mapping), sort_keys=False))
    metadata_path = asset / "config/robot_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["source_link_to_body"] = {name: name for name in bodies.values()}
    metadata["authoritative_urdf"] = "original.urdf"
    metadata["authoritative_urdf_sha256"] = sha(source_path)
    metadata["upstream_description_commit"] = COMMIT
    write(metadata_path, metadata)
    hand_path = asset / "config/hand_replacement.json"
    hand = json.loads(hand_path.read_text())
    for row in hand["source_files"]:
        row["sha256"] = sha(asset / row["path"])
    write(hand_path, hand)
    alignment = {"source_repository": "https://github.com/tianzong-cheng/irmv-humanoid-v3-description", "source_commit": COMMIT,
        "source_urdf_sha256": sha(upstream), "baseline_training_urdf_sha256": sha(baseline / "urdf/irmv_humanoid_train.urdf"),
        "joint_name_map": joints, "body_name_map": bodies, "reversed_joints": sorted(reversed_names),
        "joint_coordinate_rule": "q_new = sign * q_old; sign is -1 only for reversed_joints; joint order unchanged",
        "left_hip_frame": "Preserve the previous trained origins, axes, visual frames and inertial frames; upstream +/-60 degree intermediate-frame change deliberately excluded by user scope",
        "preserved": ["rubber palms", "visual and collision mesh bytes", "mass and inertia", "joint origins", "all other axes", "limits", "PD", "armature", "default pose", "fixed neck", "contact exclusions"]}
    write(asset / "config/description_alignment.json", alignment)
    revision_path = asset / "config/source_revision.json"
    revision = json.loads(revision_path.read_text())
    revision.update(status="USER_AUTHORIZED_DESCRIPTION_ALIGNMENT", limits_status="confirmed", training_authorized=True,
        source_commit=COMMIT, user_statement=AUTHORIZATION,
        retargeting_approval="User authorized exact coordinate conversion, retraining and publication on 2026-12-10")
    write(revision_path, revision)
    write(asset / "config/lower_body_reference.json", load_reference(asset))
    subprocess.run([sys.executable, str(ROOT / "tools/irmv/prepare_training.py"), "--asset-dir", str(asset)], check=True)
    for path in (baseline / "meshes").rglob("*"):
        if path.is_file():
            assert sha(path) == sha(asset / path.relative_to(baseline)), path
    latest = ET.parse(asset / "urdf/irmv_humanoid_train.urdf").getroot()
    source_joints = {joint.get("name"): joint for joint in cloud.findall("joint")}
    for joint in latest.findall("joint"):
        if joint.get("name") in reversed_names:
            np.testing.assert_allclose(np.fromstring(joint.find("axis").get("xyz"), sep=" "),
                                       np.fromstring(source_joints[joint.get("name")].find("axis").get("xyz"), sep=" "), atol=1e-12)
    return alignment


def make_presets(old_presets, presets, asset, mapping, reversed_names):
    target = presets / "irmv"
    target.mkdir(parents=True)
    for name in ("robot.yaml", "r2r_calibration_g1.yaml"):
        value = rename_value(yaml.safe_load((old_presets / "irmv" / name).read_text()), mapping)
        if name == "robot.yaml":
            value["mesh_search_paths"] = [str(asset / "meshes")]
        (target / name).write_text(yaml.safe_dump(value, sort_keys=False))
    root = rename_xml(ET.parse(old_presets / "irmv/irmv.urdf").getroot(), mapping, reversed_names)
    for mesh in root.findall(".//mesh"):
        mesh.set("filename", str(asset / "meshes/collision" / Path(mesh.get("filename")).name))
    write_xml(root, target / "irmv.urdf")


def convert_motions(source, output, baseline, asset, alignment, presets):
    output.mkdir(parents=True)
    prior_manifest = json.loads((source / "manifest.json").read_text())
    previous = json.loads((baseline / "config/resolved_parameters.json").read_text())
    resolved = json.loads((asset / "config/resolved_parameters.json").read_text())
    old_names = previous["joint_names"]
    names = resolved["joint_names"]
    indices = [old_names.index(name) for name in REVERSED]
    old_model = mujoco.MjModel.from_xml_path(str(baseline / "mjcf/irmv_humanoid_train.xml"))
    model = mujoco.MjModel.from_xml_path(str(asset / "mjcf/irmv_humanoid_train.xml"))
    old_data, data = mujoco.MjData(old_model), mujoco.MjData(model)
    assert [alignment["body_name_map"][old_model.body(index).name] for index in range(1, old_model.nbody)] == [model.body(index).name for index in range(1, model.nbody)]
    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "geom_pos", "geom_quat", "geom_size", "geom_friction", "jnt_range", "dof_armature", "dof_damping", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "exclude_signature"):
        np.testing.assert_array_equal(getattr(old_model, field), getattr(model, field), err_msg=field)
    clips, max_position, max_rotation, contact_samples = [], 0.0, 0.0, 0
    for row in prior_manifest["clips"]:
        name = row["name"]
        source_npz, source_csv = source / (name + ".npz"), source / (name + ".csv")
        assert sha(source_npz) == row["npz_sha256"] and sha(source_csv) == row["csv_sha256"]
        with np.load(source_npz, allow_pickle=False) as loaded:
            values = {key: loaded[key].copy() for key in loaded.files}
        assert values["joint_names"].tolist() == old_names
        old_q = values["joint_pos"].copy()
        values["joint_pos"][:, indices] *= -1
        values["joint_names"] = np.array(names)
        for key in ("joint_vel", "joint_acc", "joint_effort"):
            if key in values:
                values[key][:, indices] *= -1
        if "body_names" in values:
            values["body_names"] = np.array([alignment["body_name_map"][name] for name in values["body_names"].tolist()])
        destination = output / source_npz.name
        np.savez_compressed(destination, **values)
        with source_csv.open() as reader, destination.with_suffix(".csv").open("w") as writer:
            for line in reader:
                if line.startswith("#"):
                    writer.write(line)
                elif line.startswith("root_x,"):
                    columns = line.strip().split(",")
                    assert columns[7:] == ["dof_" + joint for joint in old_names]
                    writer.write(",".join(columns[:7] + ["dof_" + joint for joint in names]) + "\n")
                else:
                    columns = line.rstrip("\n").split(",")
                    assert len(columns) == 32
                    for index in indices:
                        token = columns[7 + index]
                        columns[7 + index] = token[1:] if token.startswith("-") else "-" + token
                    writer.write(",".join(columns) + "\n")
        for frame in range(len(old_q)):
            root = np.r_[values["body_pos_w"][frame, 0], values["body_quat_w"][frame, 0]]
            old_data.qpos[:] = np.r_[root, old_q[frame]]
            data.qpos[:] = np.r_[root, values["joint_pos"][frame]]
            mujoco.mj_kinematics(old_model, old_data)
            mujoco.mj_kinematics(model, data)
            max_position = max(max_position, float(np.abs(old_data.xpos - data.xpos).max()))
            max_rotation = max(max_rotation, float(np.abs(old_data.xmat - data.xmat).max()))
            if frame % 500 == 0:
                mujoco.mj_forward(old_model, old_data)
                mujoco.mj_forward(model, data)
                assert old_data.ncon == data.ncon
                np.testing.assert_allclose(old_data.contact.dist, data.contact.dist, atol=1e-10, rtol=0)
                contact_samples += 1
        clips.append({"name": name, "frames": len(old_q), "fps": float(values["fps"].reshape(-1)[0]),
            "source_sha256": row["source_sha256"], "parent_npz_sha256": sha(source_npz), "parent_csv_sha256": sha(source_csv),
            "npz_sha256": sha(destination), "csv_sha256": sha(destination.with_suffix(".csv")),
            "resolved_parameters_sha256": sha(asset / "config/resolved_parameters.json"),
            "target_model_sha256": sha(presets / "irmv/irmv.urdf"), "robot_config_sha256": sha(presets / "irmv/robot.yaml"),
            "calibration_sha256": sha(presets / "irmv/r2r_calibration_g1.yaml"), "root_xyz_exactly_preserved": True,
            "raw_ik_root_xyz_sha256": row["raw_ik_root_xyz_sha256"], "exported_root_xyz_sha256": row["exported_root_xyz_sha256"],
            "selection": "all original frames; no filtering, resampling or root postprocessing"})
        write(destination.with_suffix(".json"), clips[-1])
        print(f"Converted and FK-checked {name}: {len(old_q)} frames", flush=True)
    assert max_position < 1e-10 and max_rotation < 1e-10
    manifest = {"mode": "exact_joint_coordinate_conversion_of_approved_IRMV_IK", "count": len(clips), "clips": clips,
        "source_motion_dir": str(source), "source_manifest_sha256": sha(source / "manifest.json"),
        "source_commit": COMMIT, "reversed_joints": alignment["reversed_joints"], "ik_resolved_again": False}
    write(output / "manifest.json", manifest)
    return {"status": "PASS", "motion_count": len(clips), "total_frames": sum(row["frames"] for row in clips),
        "all_frames_fk_checked": True, "max_body_position_error_m": max_position, "max_rotation_element_error": max_rotation,
        "contact_samples": contact_samples, "contact_distances_unchanged": True, "body_inertia_and_geoms_unchanged": True,
        "method": manifest["mode"], "root_and_timing_unchanged": True, "ik_resolved_again": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--upstream-urdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--motion-dir", type=Path, required=True)
    parser.add_argument("--presets-root", type=Path, required=True)
    args = parser.parse_args()
    out, motions, presets = args.out.resolve(), args.motion_dir.resolve(), args.presets_root.resolve()
    if out.exists() or motions.exists() or presets.exists():
        raise RuntimeError("Choose fresh output, motion and preset directories")
    baseline_run = args.baseline_run.resolve()
    baseline = baseline_run / "inputs/asset_snapshot"
    old_args = json.loads((baseline_run / "args.json").read_text())
    source_motions = Path(old_args["motion_dir"])
    out.mkdir(parents=True)
    asset = out / "candidate_asset"
    alignment = migrate_asset(baseline, args.upstream_urdf.resolve(), asset)
    old_preset = json.loads((baseline_run / "inputs/model_approval.json").read_text())["presets_root"]
    mapping = {**alignment["joint_name_map"], **alignment["body_name_map"]}
    make_presets(Path(old_preset), presets, asset, mapping, set(alignment["reversed_joints"]))
    validation = convert_motions(source_motions, motions, baseline, asset, alignment, presets)
    write(out / "retarget_validation.json", validation)
    subprocess.run([sys.executable, str(ROOT / "tools/irmv/validate_assets.py"), "--asset-dir", str(asset), "--out", str(out / "asset_validation.json")], check=True)
    manifest = {path.relative_to(asset).as_posix(): sha(path) for path in sorted(asset.rglob("*")) if path.is_file()}
    write(out / "approved_asset_manifest.json", manifest)
    request = {"status": "USER_AUTHORIZED_COORDINATE_MIGRATION", "approved_urdf": str(asset / "urdf/irmv_humanoid_train.urdf"),
        "approved_urdf_sha256": sha(asset / "urdf/irmv_humanoid_train.urdf"), "motion_dir": str(motions),
        "motion_manifest_sha256": sha(motions / "manifest.json"), "motion_count": validation["motion_count"],
        "total_frames": validation["total_frames"], "source_commit": COMMIT, "training_authorized": True}
    write(out / "approval_request.json", request)
    write(out / "model_approval.json", {"user_statement": AUTHORIZATION, "approval_basis": "Current explicit user request, 2026-12-10",
        "training_authorized": True, "asset_dir": str(asset), "presets_root": str(presets), "baseline_run": str(baseline_run)})
    write(out / "training_approval.json", {"training_authorized": True, "user_statement": AUTHORIZATION,
        "approved_review_request_sha256": sha(out / "approval_request.json"), "basis": "Current explicit authorization; exact body poses, contact geometry and dynamics preserved"})
    write(out / "review_validation.json", {**validation, "user_authorized_training_and_publication": True,
        "new_manual_video_review_claimed": False, "unchanged_mesh_bytes": True, "baseline_run": str(baseline_run)})
    print(json.dumps({"status": "PASS", "asset": str(asset), "review": str(out), **validation}, indent=2))


if __name__ == "__main__":
    main()
