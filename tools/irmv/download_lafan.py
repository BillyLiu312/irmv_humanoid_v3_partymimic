"""Download the 40 public LAFAN1 G1 clips used by upstream, recording hashes."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset"


def main():
    out = ROOT / "data/lafan1_g1"
    out.mkdir(parents=True, exist_ok=True)
    api = BASE.replace("huggingface.co/datasets/", "huggingface.co/api/datasets/") + "/tree/main/g1"
    with urllib.request.urlopen(api, timeout=60) as r:
        rows = json.load(r)
    rows = [r for r in rows if r["path"].endswith(".csv")]
    if len(rows) != 40:
        raise RuntimeError(f"Upstream LAFAN index changed: expected 40 CSVs, got {len(rows)}")

    def get(row):
        path = out / Path(row["path"]).name
        if not path.is_file() or path.stat().st_size != row["size"]:
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(BASE + "/resolve/main/" + row["path"], timeout=120) as r:
                        content = r.read()
                    if len(content) != row["size"]:
                        raise RuntimeError(f"Size mismatch: {path}")
                    temp = path.with_suffix(".csv.part")
                    temp.write_bytes(content)
                    temp.replace(path)
                    break
                except Exception:
                    if attempt == 2:
                        raise
        return dict(path=row["path"], size=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(get, rows))
    (out / "source_manifest.json").write_text(json.dumps(dict(
        source=BASE, license="CC BY-NC-ND 4.0", files=files), indent=2))
    print(f"Downloaded/verified {len(files)} public LAFAN1 clips: {out}")


if __name__ == "__main__":
    main()
