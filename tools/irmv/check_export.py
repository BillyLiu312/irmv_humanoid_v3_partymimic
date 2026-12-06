"""Compare the IRMV joint-interface ONNX against its PyTorch deployment wrapper."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import export_deploy_onnx as exporter


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("onnx", type=Path)
    args = ap.parse_args()
    onnx.checker.check_model(str(args.onnx))
    pi, cfg = exporter.load(str(args.checkpoint))
    assert cfg.get("interface", "joint") == "joint" and cfg.get("obs_err", "none") == "none"
    wrapper = exporter.DeployBlink(pi, cfg["hist"], cfg["goal_frames"], exporter.SPEC.num_joints).eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"])
    names = [x.name for x in session.get_inputs()]
    sample = np.load(args.onnx.with_suffix(".check.npz"))
    rng = np.random.default_rng(0)
    worst = 0.0
    with torch.no_grad():
        for i in range(20):
            inputs = {n: sample[n].astype(np.float32).copy() for n in names}
            if i:
                inputs["proprio"] += rng.normal(0, 0.01, inputs["proprio"].shape).astype(np.float32)
                inputs["ref_joint_pos"] += rng.normal(0, 0.001, inputs["ref_joint_pos"].shape).astype(np.float32)
            ref = wrapper(*(torch.from_numpy(inputs[n]) for n in names)).numpy()
            actual = session.run(None, inputs)[0]
            assert ref.shape == actual.shape == (exporter.SPEC.num_joints,)
            assert np.isfinite(actual).all()
            worst = max(worst, float(np.max(np.abs(actual - ref))))
            np.testing.assert_allclose(actual, ref, atol=2e-4, rtol=1e-4)
    result = dict(status="PASS", cases=20, max_absolute_action_error=worst,
                  robot=exporter.SPEC.name, action_dimension=exporter.SPEC.num_joints,
                  sha256=hashlib.sha256(args.onnx.read_bytes()).hexdigest())
    args.onnx.with_suffix(".parity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
