"""Export source-backed joint and inference metadata for a frozen trained run."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rename_conventions(value, mapping):
    if isinstance(value, dict):
        return {mapping.get(key, key): rename_conventions(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [rename_conventions(item, mapping) for item in value]
    if isinstance(value, str):
        for old, new in sorted(mapping.items(), key=lambda item: -len(item[0])):
            value = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(old) + r"(?![A-Za-z0-9_])", new, value)
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    run = args.run.resolve()
    deploy = run / "deploy"
    asset = run / "inputs/asset_snapshot"
    template = json.loads((ROOT / "deploy/irmv_humanoid_v3/irmv_wbc.sdk_manifest.json").read_text())
    alignment_path = asset / "config/description_alignment.json"
    alignment = json.loads(alignment_path.read_text()) if alignment_path.is_file() else None
    if alignment is not None:
        template = rename_conventions(template, {**alignment["joint_name_map"], **alignment["body_name_map"]})
    config = json.loads((asset / "config/resolved_parameters.json").read_text())
    cfg = json.loads((run / "args.json").read_text())
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    assert ck["args"] == cfg and ck["iteration"] == cfg["iterations"]
    model = onnx.load(str(deploy / "irmv_wbc.onnx"))
    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(deploy / "irmv_wbc.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    expected = {"proprio": [810], "root_quat_hist": [80], "ref_joint_pos": [300], "ref_root": [84]}
    assert {x.name: x.shape for x in session.get_inputs()} == expected
    assert [(x.name, x.shape) for x in session.get_outputs()] == [("action", [25])]
    sample = np.load(deploy / "irmv_wbc.check.npz")
    actual = session.run(None, {x.name: sample[x.name] for x in session.get_inputs()})[0]
    np.testing.assert_allclose(actual, sample["action"], atol=2e-4, rtol=1e-4)
    parsed = yaml.safe_load((deploy / "irmv_wbc.yaml").read_text())
    assert parsed["policy_joint_names"] == config["joint_names"]
    joints = {j.get("name"): j for j in ET.parse(asset / "urdf/irmv_humanoid_train.urdf").findall("joint")}
    manifest = copy.deepcopy(template)
    manifest.update(run_id=run.name, checkpoint_iteration=ck["iteration"], checkpoint="last.pt",
        policy_ema_coefficient_during_training=cfg["pi_ema"], model={"path": "irmv_wbc.onnx", "sha256": sha(deploy / "irmv_wbc.onnx"), "opset": model.opset_import[0].version})
    manifest["source_files"] = {name: sha(run / name) for name in ("last.pt", "args.json", "deploy/irmv_wbc.yaml",
        "inputs/resolved_parameters.json", "inputs/asset_snapshot/urdf/irmv_humanoid_train.urdf",
        "inputs/asset_snapshot/mjcf/irmv_humanoid_train.xml", "inputs/asset_snapshot/config/hand_replacement.json")}
    manifest["reference_conventions"]["motion_source_dir"] = cfg["motion_dir"]
    manifest["fixed_joints"] = config["fixed_joints"]
    if alignment is not None:
        manifest["description_alignment"] = {
            "source_commit": alignment["source_commit"], "reversed_joints": alignment["reversed_joints"],
            "left_hip_frame": alignment["left_hip_frame"], "configuration_sha256": sha(alignment_path),
        }
    manifest["hands"] = {"kind": "IRMV v1.2 connectors plus matching left/right G1 rubber palms only",
        "g1_wrist_support_included": False, "active_hand_or_finger_channels": 0, "palm_rpy_rad": [0, 0, 0],
        "connector_mass_kg_each": .075654, "rubber_palm_mass_kg_each": .17, "terminal_mass_kg_each": .245654}
    manifest["joints"] = []
    for i, name in enumerate(config["joint_names"]):
        p, joint = config["parameters"][name], joints[name]
        assert p["default_pos"] == parsed["default_joint_pos"][name]
        assert p["stiffness"] == parsed["joint_kp"][name] and p["damping"] == parsed["joint_kd"][name]
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ").tolist()
        xyz = np.fromstring(joint.find("origin").get("xyz"), sep=" ").tolist()
        rpy = np.fromstring(joint.find("origin").get("rpy"), sep=" ").tolist()
        manifest["joints"].append({"index": i, "name": name, "default_pos_rad": p["default_pos"],
            "action_scale_rad": parsed["action_scale"][name], "kp_Nm_per_rad": p["stiffness"], "kd_Nm_s_per_rad": p["damping"],
            "training_effort_limit_Nm": p["effort"], "configured_velocity_limit_rad_s": p["velocity"],
            "training_joint_limits_rad": [p["lower"], p["upper"]], "urdf_parent_link": joint.find("parent").get("link"),
            "urdf_child_link": joint.find("child").get("link"), "urdf_axis_in_joint_frame": axis,
            "urdf_origin_xyz_m": xyz, "urdf_origin_rpy_rad": rpy,
            "sdk_mapping": {"motor_id": None, "policy_sign_from_sdk": None, "sdk_zero_rad": None, "sdk_units": None, "gear_ratio_if_motor_side": None}})
    parity = json.loads((deploy / "irmv_wbc.parity.json").read_text())
    final = json.loads((run / "final_validation.json").read_text())
    verification = {"status": "PASS", "run_id": run.name, "checkpoint_args_equal_args_json": True,
        "checkpoint_iteration": ck["iteration"], "onnx_checker": "PASS", "onnx_shapes": expected,
        "onnx_sha256": sha(deploy / "irmv_wbc.onnx"), "checkpoint_sha256": sha(run / "last.pt"),
        "onnxruntime_version": ort.__version__, "provider": "CPUExecutionProvider",
        "parity_cases": parity["cases"], "max_absolute_action_error": parity["max_absolute_action_error"],
        "golden_sample_max_absolute_action_error": float(np.abs(actual-sample["action"]).max()),
        "joint_names_parameters_and_axes": "PASS", "hardware_mapping_values_invented": False,
        "scope": "Frozen checkpoint, ONNX numerical interface and robot source metadata; no hardware interface established"}
    manifest["validation"] = verification
    manifest["scope_limits"] = ["Real robot SDK mapping and live Pico input have not been verified",
        f"Training-library nominal evaluation completed {final['completed_rollouts']}/{final['evaluation_rollouts']}; all motions were used in training",
        "Reference endpoint-window behavior retains existing exporter limitations"]
    for name, value in (("irmv_wbc.sdk_manifest.json", manifest), ("irmv_wbc.sdk_verification.json", verification)):
        (deploy / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
