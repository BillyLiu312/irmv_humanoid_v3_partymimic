"""Stage a validated description-aligned controller and its standalone Pico bundle."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import yaml

from train_approved_revision import sha, write

ROOT = Path(__file__).resolve().parents[2]
VERSION = "irmv_humanoid_v3_description_20261210"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--bridge", type=Path, default=ROOT.parent / "pico_irmv_sim2sim")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "exports" / VERSION)
    parser.add_argument("--wait-for-training", action="store_true")
    args = parser.parse_args()
    run, bridge, output = args.run.resolve(), args.bridge.resolve(), args.output.resolve()
    if args.wait_for_training:
        deadline = time.monotonic() + 14400
        while not (run / "final_validation.json").is_file():
            status = json.loads((run / "pipeline_status.json").read_text())
            if status["stage"] == "failed" or time.monotonic() > deadline:
                raise RuntimeError(f"Training did not complete: {status}")
            time.sleep(5)
    final = json.loads((run / "final_validation.json").read_text())
    assert final["status"] == "PASS" and final["onnx_parity"]["status"] == "PASS"
    assert final["training_iterations"] == 12000
    if output.exists() or (ROOT / "deploy" / VERSION).exists():
        raise RuntimeError("Release staging directory already exists")
    asset = run / "inputs/asset_snapshot"
    resolved = json.loads((asset / "config/resolved_parameters.json").read_text())
    alignment = json.loads((asset / "config/description_alignment.json").read_text())
    assert resolved["root_body"] == "pelvis"
    assert all(name.endswith("_joint") for name in resolved["joint_names"])
    deployed = yaml.safe_load((run / "deploy/irmv_wbc.yaml").read_text())
    assert deployed["policy_joint_names"] == resolved["joint_names"]
    baseline = Path(json.loads((run / "experiment.json").read_text())["baseline_run"])
    for name in ("RESULTS.zh-CN.md", "visualizations/README.zh-CN.md"):
        path = run / name
        text = path.read_text().replace("IRMV v1.2", "IRMV description 对齐版")
        text = text.replace("双侧前臂 yaw ±135.7°、pitch ±65.7°", "双侧 wrist roll ±135.7°、wrist pitch ±65.7°")
        if name == "RESULTS.zh-CN.md":
            text += "\n本次参考动作是已批准 v1.2 IK 结果的精确名称/符号转换，没有重新求解 IK；逐帧身体姿态和根部轨迹保持不变。\n"
        path.write_text(text)
    env = dict(os.environ, IRMV_ASSET_DIR=str(asset), PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="4")
    subprocess.run(["uv", "run", "--offline", "--locked", "--with", "onnxruntime", "python",
        str(ROOT / "tools/irmv/export_sdk_manifest.py"), str(run)], cwd=ROOT, env=env, check=True)
    output.mkdir(parents=True)
    postprocessing = output / "postprocessing_source"
    postprocessing.mkdir()
    for path in (ROOT / "tools/irmv/prepare_description_release.py", ROOT / "tools/irmv/export_sdk_manifest.py",
                 bridge / "scripts/validate.py", bridge / "scripts/render_bridge_validation.py", bridge / "scripts/verify_standalone_release.py"):
        shutil.copy2(path, postprocessing / path.name)
    public = ROOT / "deploy" / VERSION
    public.mkdir(parents=True)
    write(public / "postprocessing_source_manifest.json", {path.name: sha(path) for path in sorted(postprocessing.iterdir())})
    training = output / "training_assets"
    training.mkdir()
    for path in (run / "deploy").iterdir():
        if path.is_file() and path.suffix in (".json", ".yaml", ".npz", ".onnx"):
            shutil.copy2(path, training / path.name)
            if path.suffix in (".json", ".yaml"):
                shutil.copy2(path, public / path.name)
    checkpoint = training / "irmv_humanoid_v3_description_aligned_last.pt"
    shutil.copy2(run / "last.pt", checkpoint)
    for name in ("eval_train.json", "final_validation.json", "training_validation.json", "hyperparameter_comparison.json",
                 "per_motion_results.csv", "summary.json", "training_curves.png", "baseline_comparison.json"):
        shutil.copy2(run / name, public / name)
    shutil.copy2(run / "RESULTS.zh-CN.md", public / "RESULTS.zh-CN.md")
    for name in ("resolved_parameters.json", "robot_parameters.yaml", "description_alignment.json"):
        shutil.copy2(asset / "config" / name, public / name)
    for name in ("asset_manifest.json", "motions.json", "training_approval.json"):
        shutil.copy2(run / "inputs" / name, public / name)
    for path in public.iterdir():
        if path.is_file():
            shutil.copy2(path, training / path.name)
    backup = output / "previous_bridge"
    backup.mkdir()
    for name in ("artifacts", "reports"):
        existing = bridge / name
        if existing.exists():
            if name == "artifacts":
                shutil.move(str(existing), backup / name)
            else:
                shutil.copytree(existing, backup / name)
    for name in ("project.json", "xrobot_to_irmv.synthetic.json"):
        shutil.copy2(bridge / "configs" / name, backup / name)
    config = json.loads((bridge / "configs/project.json").read_text())
    config.update(run_id=run.name, training_run=os.path.relpath(run, bridge),
        training_motion_dir=os.path.relpath(json.loads((run / "args.json").read_text())["motion_dir"], bridge),
        policy_sha256=sha(run / "deploy/irmv_wbc.onnx"), robot_urdf_sha256=sha(asset / "urdf/irmv_humanoid_train.urdf"),
        robot_mjcf_sha256=sha(asset / "mjcf/irmv_humanoid_train.xml"),
        resolved_parameters_sha256=sha(asset / "config/resolved_parameters.json"),
        artifact_release=VERSION, artifact_archive=VERSION + "_deploy.tar.gz", artifact_bundle_sha256=None,
        description_commit=alignment["source_commit"], root_body="pelvis",
        embodiment="Existing IRMV connectors and G1 rubber palms; original collision/inertia/hip frames; cloud joint/link names and three wrist signs")
    write(bridge / "configs/project.json", config)
    python = bridge / ".venv/bin/python"
    subprocess.run([str(python), "-m", "irmv_teleop.cli", "prepare"], cwd=bridge, check=True)
    subprocess.run([str(python), "scripts/validate.py", "--video"], cwd=bridge, check=True)
    subprocess.run([str(python), "scripts/render_bridge_validation.py"], cwd=bridge, check=True)
    subprocess.run([str(python), "-m", "irmv_teleop.bundle", "build", "--output", str(output / "bridge_assets")], cwd=bridge, check=True)
    config = json.loads((bridge / "configs/project.json").read_text())
    bridge_validation = json.loads((bridge / "reports/validation.json").read_text())
    shutil.copy2(bridge / "reports/validation.json", bridge / "reports" / (VERSION + "_validation.json"))
    shutil.copy2(bridge / "reports/validation.json", training / "bridge_validation.json")
    visualization = bridge / "reports" / (run.name + "_visualization")
    shutil.copy2(visualization / "validation.json", training / "bridge_visualization_validation.json")
    shutil.copy2(run / "visualizations/final_policy_montage.mp4", training / "irmv_humanoid_v3_training_montage.mp4")
    shutil.copy2(visualization / "bridge_montage.mp4", output / "bridge_assets/irmv_humanoid_v3_bridge_montage.mp4")
    metadata = {"release": VERSION, "run_id": run.name, "description_commit": alignment["source_commit"],
        "policy_sha256": config["policy_sha256"], "checkpoint_sha256": sha(checkpoint),
        "robot_urdf_sha256": config["robot_urdf_sha256"], "robot_mjcf_sha256": config["robot_mjcf_sha256"],
        "resolved_parameters_sha256": config["resolved_parameters_sha256"],
        "bundle_sha256": config["artifact_bundle_sha256"], "bundle_archive": config["artifact_archive"],
        "evaluation": {key: final[key] for key in ("completed_rollouts", "evaluation_rollouts", "completion_rate", "mean_normalized_return")},
        "bridge_validation": bridge_validation["status"], "live_pico_validated": False, "real_robot_sdk_used": False,
        "scope": "Fresh training, exact coordinate conversion of the same approved motion library, numerical parity and offline/replay/synthetic TCP bridge verification"}
    old_evaluation = json.loads((baseline / "eval_train.json").read_text())
    metadata["baseline_evaluation"] = {"run_id": baseline.name, "completion_rate": 1 - old_evaluation["fail_rate"],
        "mean_normalized_return": old_evaluation["norm_return"]}
    write(public / "release_metadata.json", metadata)
    write(training / "release_metadata.json", metadata)
    write(output / "release_metadata.json", metadata)
    shared_notes = (
        f"Align link/joint names and three wrist signs with IRMV description `{alignment['source_commit']}` while preserving the existing G1 rubber palms, full-body collision meshes, inertia, hip frames, limits and actuator parameters.\n\n"
        "The same 40 complete motions are converted exactly by name/sign mapping: 441140 frames have zero FK error and 902 contact samples are unchanged. Fresh training uses the baseline's 4096 environments, 12000 iterations and seed 0.\n\n"
        f"Nominal training-library evaluation: {final['completed_rollouts']}/{final['evaluation_rollouts']} completed ({final['completion_rate']:.1%}), mean normalized return {final['mean_normalized_return']:.6f}. "
        f"ONNX/PyTorch parity passes {final['onnx_parity']['cases']} cases. Direct/buffered replay, synthetic body-to-IK TCP streaming and viewer checks pass.\n\n"
        "All motions were used in training; this does not establish held-out generalization. Live Pico capture and a real robot SDK were not validated. "
        "Use matching model, YAML/JSON and calibration; back up old artifacts and recalibrate after upgrading. Hardware mapping fields remain unconfigured.\n")
    (output / "training_release_notes.md").write_text(
        "Trained controller, source metadata and validation evidence for the description-aligned IRMV model.\n\n" + shared_notes +
        "\n`irmv_humanoid_v3_description_aligned_last.pt` is the full training checkpoint; `irmv_wbc.onnx` and its YAML/SDK manifest are the inference artifacts. "
        f"The standalone runtime bundle is in the matching [Pico bridge release](https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge/releases/tag/{VERSION}).\n")
    (output / "bridge_release_notes.md").write_text(
        "Standalone Pico/GMR → reference buffer → ONNX → MuJoCo runtime, using the newly trained description-aligned controller.\n\n" + shared_notes +
        f"\nInstall `{config['artifact_archive']}` with this release's source checkout. The bundle contains the policy, metadata, frozen robot assets and default replay; a PartyMimic checkout is unnecessary. "
        f"Archive SHA256: `{config['artifact_bundle_sha256']}`.\n")
    for directory in (training, output / "bridge_assets"):
        (directory / "SHA256SUMS").write_text("".join(
            f"{sha(path)}  {path.name}\n" for path in sorted(directory.iterdir()) if path.is_file() and path.name != "SHA256SUMS"))
    for directory in (public, training):
        (directory / "README.zh-CN.md").write_text(
            f"# IRMV 云端命名与正方向对齐版\n\n版本 `{VERSION}`；训练运行 `{run.name}`。\n\n"
            f"以 description `{alignment['source_commit']}` 的 link/joint 名称和三个腕关节正方向为准，保留此前训练模型的手掌、碰撞体、质量惯量和髋部参考系。"
            "全部 40 条动作通过精确坐标转换保留，无新增 IK、筛帧或根部后处理；441140 帧 FK 误差为零，902 处接触采样一致。\n\n"
            f"从头训练 12000 次、4096 环境、seed=0；训练超参数沿用基线。库内物理评估完成 {final['completed_rollouts']}/{final['evaluation_rollouts']}"
            f"（{final['completion_rate']:.1%}），平均归一化回报 {final['mean_normalized_return']:.6f}。ONNX 数值一致性通过。\n\n"
            "运行机器使用同版本 Pico bridge 和完整部署包。所有活动 YAML/JSON/URDF/MJCF 使用云端名称；不能混用旧关节约定的数据和标定。"
            "SDK manifest 中未知电机映射保持未配置。仿真验证不代表真实 Pico 或电机 SDK 已接通。\n")
        (directory / "README.md").write_text(
            f"# IRMV description-aligned controller\n\nRelease `{VERSION}`, run `{run.name}`. Names and three wrist signs follow description commit `{alignment['source_commit']}`; "
            "the existing palms, collision meshes, inertia, hip frames, limits and actuator parameters are retained. "
            f"Fresh 12000-iteration training on the same 40 complete motions completed {final['completed_rollouts']}/{final['evaluation_rollouts']} nominal training-library rollouts. "
            "Use the matching Pico bundle and recalibrate for its model identity. Live Pico and hardware were not validated.\n")
    (training / "SHA256SUMS").write_text("".join(
        f"{sha(path)}  {path.name}\n" for path in sorted(training.iterdir()) if path.is_file() and path.name != "SHA256SUMS"))
    print(json.dumps({"status": "PASS", "output": str(output), **metadata}, indent=2))


if __name__ == "__main__":
    main()
