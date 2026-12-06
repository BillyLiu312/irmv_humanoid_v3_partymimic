"""Render median-return clips from the run's actual evaluated motion library."""
import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--split", choices=("auto", "train", "test"), default="auto")
    ap.add_argument("--motion-dir", type=Path)
    args = ap.parse_args()
    run = args.run_dir.resolve()
    split = args.split
    if split == "auto":
        split = "test" if (run / "eval_test.json").is_file() else "train"
    scores = json.loads((run / f"eval_{split}.json").read_text())
    run_args = json.loads((run / "args.json").read_text())
    motion_dir = args.motion_dir
    if motion_dir is None:
        motion_dir = Path(run_args["motion_dir"])
        if split == "test":
            motion_dir = motion_dir.parent / "test"
    categories = collections.defaultdict(list)
    for name, score in scores["per_clip"].items():
        categories[name.split("_")[0].rstrip("0123456789")].append((score, name))
    chosen = []
    for cat, clips in sorted(categories.items()):
        score, name = sorted(clips)[len(clips) // 2]
        chosen.append(dict(category=cat, name=name, mean_return=score,
                           fail_rate=scores["per_clip_fail_rate"].get(name, 0)))
    subset = run / "preview_motions"
    subset.mkdir(exist_ok=True)
    for row in chosen:
        dest = subset / (row["name"] + ".npz")
        source = motion_dir / dest.name
        if not source.is_file():
            raise FileNotFoundError(source)
        if not dest.exists():
            dest.symlink_to(source.resolve())
    (run / "preview_selection.json").write_text(json.dumps(dict(
        rule="Median normalized return per evaluated category; deterministic lexicographic tiebreak; no best-clip selection",
        split=split, motion_dir=str(motion_dir.resolve()), clips=chosen), indent=2))
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src") + ":" + os.environ.get("PYTHONPATH", ""),
               OMP_NUM_THREADS="4", MUJOCO_GL="egl", PYTHONUNBUFFERED="1")
    traj = run / "preview_trajectory.npz"
    subprocess.run([sys.executable, "-m", "partymimic.evaluate", "--robot", "irmv",
                    "--run_dir", str(run), "--ckpt", str(run / "last.pt"), "--motion_dir", str(subset),
                    "--record", str(traj), "--out", str(run / "preview_evaluation.json")],
                   cwd=ROOT, env=env, check=True)
    raw_video = run / "preview_unlabeled.mp4"
    subprocess.run([sys.executable, str(ROOT / "tools/render.py"), str(traj),
                    str(raw_video), "--robot", "irmv",
                    "--width", "640", "--height", "360", "--seconds", "8", "--fps", "25",
                    "--distance", "2.8", "--clean"],
                   cwd=ROOT, env=env, check=True)
    overlays = ["drawtext=text='Gray policy - blue reference':x=12:y=h-th-12:fontsize=16:fontcolor=black:box=1:boxcolor=white@0.8"]
    for i, row in enumerate(chosen):
        label = row["category"] + f" - {split} median clip"
        overlays.append(f"drawtext=text='{label}':x=12:y=12:fontsize=18:fontcolor=black:box=1:boxcolor=white@0.8:enable='gte(t,{8*i})*lt(t,{8*(i+1)})'")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_video),
                    "-vf", ",".join(overlays), "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                    str(run / f"representative_{split}.mp4")], check=True)
    print(run / f"representative_{split}.mp4")


if __name__ == "__main__":
    main()
