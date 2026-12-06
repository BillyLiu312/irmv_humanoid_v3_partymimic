"""Create subject-separated train/test links from the accepted IRMV LAFAN clips."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "data/irmv_lafan")
    ap.add_argument("--heldout-subject", default="subject3")
    args = ap.parse_args()
    root = args.root.resolve()
    qa = json.loads((root / "qa.json").read_text())
    result = dict(rule=f"All accepted clips containing {args.heldout_subject} are held out", train=[], test=[])
    for split in ("train", "test"):
        folder = root / split
        folder.mkdir(exist_ok=True)
        # Remove only links made by an earlier split; preserve real files.
        for p in folder.glob("*.npz"):
            if p.is_symlink():
                p.unlink()
            else:
                raise RuntimeError(f"Refusing to replace real motion file {p}")
    for row in qa["clips"]:
        for clip in [row] if row["accepted"] else row.get("segments", []):
            p = root / "accepted" / f"{clip['name']}.npz"
            split = "test" if args.heldout_subject in p.stem else "train"
            (root / split / p.name).symlink_to(Path("../accepted") / p.name)
            result[split].append(dict(name=p.stem, source=row["name"], sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                      frames=clip["frames"], fps=clip["fps"]))
    temporary = root / "split.json.tmp"
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(root / "split.json")
    print(f"train={len(result['train'])}, test={len(result['test'])}; {result['rule']}")
    if not result["train"] or not result["test"]:
        raise SystemExit("Need nonempty train and held-out test sets for the general-tracking experiment")


if __name__ == "__main__":
    main()
