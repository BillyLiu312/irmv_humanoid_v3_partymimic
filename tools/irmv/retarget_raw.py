"""Solve IRMV IK and serialize its output directly, without grounding/export shifts."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HHT = ROOT / "external/human-humanoid-tools"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT / "data/r2r_input/lafan")
    ap.add_argument("--out", type=Path, default=ROOT / "data/r2r_output/lafan_raw_v2")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--clip", action="append")
    ap.add_argument("--asset-dir", type=Path, default=ROOT / "assets/irmv_humanoid")
    ap.add_argument("--presets-root", type=Path, default=ROOT / "data/hhtools_robots")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    presets = args.presets_root.resolve()
    asset = args.asset_dir.resolve()
    revision = asset / "config/source_revision.json"
    if revision.is_file() and json.loads(revision.read_text())["limits_status"] != "confirmed":
        raise RuntimeError("Retargeting requires the confirmed latest waist/red-marked limits")
    os.environ["HHTOOLS_ROBOT_PATH"] = str(presets)
    spec = importlib.util.spec_from_file_location("irmv_upstream_batch", HHT / "scripts/batch_r2r_retarget.py")
    upstream = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = upstream
    spec.loader.exec_module(upstream)
    src, out = args.src.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = upstream._R2rConfig(source_robot="g1", target_robot="irmv", in_root=src, out_root=out,
                              profile="mimic", backend="newton", calibration=None, ik_iterations=24,
                              limit_frames=None, fmt="csv", csv_header=True, fps=50.0, source_fps=30.0,
                              clip_floor_snap=False)
    runtime = upstream._build_runtime(cfg)
    pipeline = upstream._ensure_newton_pipeline(cfg, runtime)
    assert not pipeline.config.clip_floor_snap
    assert not pipeline.config.post_ik_foot_clamps
    assert not pipeline.config.apply_feet_stabilizer
    assert pipeline.config.ground_collision_weight == 0
    assert runtime.calib["left_elbow"] == runtime.calib["right_elbow"] == 0
    names = json.loads((asset / "config/resolved_parameters.json").read_text())["joint_names"]
    target_urdf = presets / "irmv/irmv.urdf"
    dependencies = {str(target_urdf): sha(target_urdf)}
    for node in ET.parse(target_urdf).findall(".//mesh"):
        path = (target_urdf.parent / node.get("filename")).resolve()
        dependencies[str(path)] = sha(path)
    model_sha = hashlib.sha256(json.dumps(dependencies, sort_keys=True).encode()).hexdigest()
    sources = sorted(src.glob("*.csv"))
    if args.clip:
        sources = [p for p in sources if p.stem in args.clip]
    sources = sources[args.shard_index::args.shard_count]
    for index, source in enumerate(sources, 1):
        csv_path, npz_path, evidence = (out / (source.stem + suffix) for suffix in (".csv", ".npz", ".json"))
        config_sha = sha(presets / "irmv/robot.yaml")
        calibration_sha = sha(presets / "irmv/r2r_calibration_g1.yaml")
        if evidence.is_file():
            old = json.loads(evidence.read_text())
            if (old["source_sha256"] == sha(source) and old["robot_config_sha256"] == config_sha
                    and old["calibration_sha256"] == calibration_sha
                    and old.get("target_model_sha256") == model_sha
                    and old["csv_sha256"] == sha(csv_path) and old["npz_sha256"] == sha(npz_path)):
                print(f"EXISTS {source.stem}", flush=True)
                continue
            raise RuntimeError(f"Existing output differs: {evidence}; use a new output directory")
        print(f"[{index}/{len(sources)}] IK {source.stem}", flush=True)
        started = time.time()
        motion = upstream._prepare_source_motion(source, cfg, runtime, profile="mimic", has_scene=False, backend="newton")
        result = pipeline.run(motion)
        assert result.root_coord_count == 7
        assert list(result.dof_names) == names
        q = np.asarray(result.joint_q, dtype=np.float32)
        assert q.ndim == 2 and q.shape[1] == 32 and len(q) > 1 and np.isfinite(q).all()
        # Only quaternion layout changes: Newton xyzw -> PartyMimic wxyz.
        # Root XYZ and joint angles are copied exactly from the IK result.
        exported = np.c_[q[:, :3], q[:, [6, 3, 4, 5]], q[:, 7:]]
        header = ["root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz"]
        header += [f"dof_{name}" for name in names]
        with csv_path.open("w") as f:
            f.write(f"# sample_rate: {result.sample_rate:.9g}\n# robot: irmv\n")
            f.write("# export_mode: raw_ik_no_root_postprocessing\n")
            f.write(",".join(header) + "\n")
            np.savetxt(f, exported, delimiter=",", fmt="%.9g")
        np.savez_compressed(npz_path, fps=np.array([result.sample_rate]), joint_names=np.asarray(names),
                            joint_pos=q[:, 7:], body_pos_w=q[:, None, :3], body_quat_w=q[:, None, [6, 3, 4, 5]])
        reloaded = np.load(npz_path)
        assert np.array_equal(reloaded["body_pos_w"][:, 0], q[:, :3])
        assert np.array_equal(np.loadtxt(csv_path, delimiter=",", skiprows=4)[:, :3].astype(np.float32), q[:, :3])
        row = dict(name=source.stem, frames=len(q), fps=float(result.sample_rate), source_sha256=sha(source),
                   robot_config_sha256=config_sha, calibration_sha256=calibration_sha,
                   target_model_sha256=model_sha, target_model_dependencies=dependencies,
                   resolved_parameters_sha256=sha(asset / "config/resolved_parameters.json"),
                   csv_sha256=sha(csv_path), npz_sha256=sha(npz_path),
                   raw_ik_root_xyz_sha256=hashlib.sha256(q[:, :3].copy().tobytes()).hexdigest(),
                   exported_root_xyz_sha256=hashlib.sha256(reloaded["body_pos_w"][:, 0].copy().tobytes()).hexdigest(),
                   root_xyz_exactly_preserved=True, floor_snap=False, playback_mesh_z_lift_applied=False,
                   feet_stabilizer=False, foot_postprocess=False, selection="all source frames; no QA filtering",
                   upstream_result_metadata=result.meta, wall_seconds=time.time()-started)
        evidence.write_text(json.dumps(row, indent=2))
        print(f"WROTE {source.stem}: {len(q)} frames, {time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
