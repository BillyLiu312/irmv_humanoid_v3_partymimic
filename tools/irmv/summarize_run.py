"""Summarize actual IRMV training and held-out physics results without quality claims."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    run = args.run_dir.resolve()
    rows = list(csv.DictReader((run / "train_log.csv").open()))
    if not rows:
        raise RuntimeError("No actual training metrics")
    data = {key: np.asarray([float(r[key]) for r in rows]) for key in rows[0]}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    axes[0, 0].plot(data["iteration"], data["ep_ret_norm"])
    axes[0, 0].set_title("Training episode return")
    axes[0, 1].plot(data["iteration"], data["term_frac"])
    axes[0, 1].set_title("Termination fraction")
    axes[1, 0].semilogy(data["iteration"], data["wm_loss"], label="World model")
    axes[1, 0].semilogy(data["iteration"], data["v_loss"], label="Critic")
    axes[1, 0].set_title("Learning losses")
    axes[1, 0].legend()
    axes[1, 1].plot(data["iteration"], data["it_per_s"])
    axes[1, 1].set_title("Iterations / second")
    for ax in axes.flat:
        ax.set_xlabel("Iteration")
        ax.grid(alpha=0.25)
    fig.savefig(run / "training_curves.png", dpi=150)
    plt.close(fig)
    summary = dict(scope="IRMV LAFAN baseline; generality limited to the tested references and simulation",
                   training=dict(last_logged_iteration=int(data["iteration"][-1]),
                                 final_training_episode_return=float(data["ep_ret_norm"][-1])), splits={})
    table = ["# IRMV PartyMimic baseline results", "",
             "Physical tracking from each clip's first frame. Completion is the share of rollouts without training termination.", "",
             "| Split / category | Clips | Mean normalized return | Completion |",
             "| --- | ---: | ---: | ---: |"]
    for split in ("train", "test"):
        result_path = run / f"eval_{split}.json"
        if not result_path.is_file():
            continue
        result = json.loads(result_path.read_text())
        per_clip, fail = result["per_clip"], result["per_clip_fail_rate"]
        categories = {}
        for name, ret in per_clip.items():
            cat = name.split("_")[0].rstrip("0123456789")
            categories.setdefault(cat, []).append((ret, 1 - fail.get(name, 0.0)))
        scores = {cat: dict(clips=len(v), mean_return=float(np.mean([a for a, _ in v])),
                            completion=float(np.mean([b for _, b in v]))) for cat, v in sorted(categories.items())}
        summary["splits"][split] = dict(clips=len(per_clip), mean_return=result["norm_return"],
                                         completion=1-result["fail_rate"], categories=scores)
        table.append(f"| {split}, all | {len(per_clip)} | {result['norm_return']:.4f} | {1-result['fail_rate']:.1%} |")
        for cat, v in scores.items():
            table.append(f"| {split}, {cat} | {v['clips']} | {v['mean_return']:.4f} | {v['completion']:.1%} |")
    parity = run / "deploy/irmv_wbc.parity.json"
    if parity.is_file():
        summary["onnx_parity"] = json.loads(parity.read_text())
        table += ["", f"ONNX parity: {summary['onnx_parity']['status']}; max absolute action error {summary['onnx_parity']['max_absolute_action_error']:.3g}."]
    table += ["", "This is a reference-conditioned controller. The evaluation covers simulation tracking, with no real-hardware validation.",
              "", "![Training curves](training_curves.png)", ""]
    if "test" not in summary["splits"]:
        summary["heldout_evaluation"] = "Not run; all approved motions are used for training"
        table += ["All approved motions are used for training. These scores do not measure held-out generalization.", ""]
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    (run / "RESULTS.md").write_text("\n".join(table))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
