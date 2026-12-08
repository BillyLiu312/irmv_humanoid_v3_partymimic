"""Run raw IRMV retargeting workers; retain every complete clip for user review."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def finalize(source, target):
    import json
    rows = [json.loads((target / (p.stem + ".json")).read_text()) for p in source]
    assert all(row["root_xyz_exactly_preserved"] for row in rows)
    assert all(row["raw_ik_root_xyz_sha256"] == row["exported_root_xyz_sha256"] for row in rows)
    (target / "manifest.json").write_text(json.dumps(dict(
        mode="raw IK, zero-elbow calibration, no root height postprocessing, no filtering",
        clips=rows, count=len(rows), review="User decides motion acceptance"), indent=2))
    print(f"All {len(rows)} full clips retained for user review: {target}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--src", type=Path, default=ROOT / "data/r2r_input/lafan")
    ap.add_argument("--out", type=Path, default=ROOT / "data/r2r_output/lafan_raw_v2")
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument("--asset-dir", type=Path, default=ROOT / "assets/irmv_humanoid")
    ap.add_argument("--presets-root", type=Path, default=ROOT / "data/hhtools_robots")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")
    hht = ROOT / "external/human-humanoid-tools"
    interpreter = hht / ".venv/bin/python"
    target = args.out.resolve()
    target.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "logs/irmv_retarget" / target.name
    logs.mkdir(parents=True, exist_ok=True)
    source = sorted(args.src.resolve().glob("*.csv"))
    if not source:
        raise RuntimeError(f"No source clips: {args.src}")
    if args.finalize_only:
        finalize(source, target)
        return
    env = dict(os.environ, HHTOOLS_ROBOT_PATH=str(args.presets_root.resolve()),
               OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"), PYTHONUNBUFFERED="1")
    children = []
    try:
        for i in range(args.workers):
            clips = source[i::args.workers]
            if not clips:
                continue
            log = (logs / f"worker_{i}.log").open("a")
            cmd = [str(interpreter), str(ROOT / "tools/irmv/retarget_raw.py"),
                   "--src", str(args.src.resolve()), "--out", str(target),
                   "--asset-dir", str(args.asset_dir.resolve()),
                   "--presets-root", str(args.presets_root.resolve()),
                   "--shard-index", str(i), "--shard-count", str(args.workers)]
            child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            children.append((child, log, cmd))
            print(f"Worker {i}: pid={child.pid}, clips={len(clips)}, log={log.name}", flush=True)
        codes = []
        for child_index, (child, log, cmd) in enumerate(children):
            code = child.wait()
            for attempt in range(1, 4):
                if code == 0:
                    break
                print(f"Retrying worker after exit {code}, attempt {attempt}; completed clips are reused", flush=True)
                child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                children[child_index] = (child, log, cmd)
                code = child.wait()
            codes.append(code)
        if any(codes):
            raise SystemExit(f"Retarget worker exit codes: {codes}; inspect {logs}")
    finally:
        import signal
        for p, log, _ in children:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
            log.close()
    finalize(source, target)


if __name__ == "__main__":
    main()
