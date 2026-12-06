"""Read the current IRMV run stage and actual training metrics."""
import csv
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
status = json.loads((ROOT / "reports/irmv/run_status.json").read_text())
run = Path(status["run_dir"])
log = run / "train_log.csv"
progress = dict(status, checked_at=time.strftime("%Y-%m-%d %H:%M:%S"))
if log.is_file():
    with log.open() as f:
        rows = list(csv.DictReader(f))
    if rows:
        row = rows[-1]
        args = json.loads((run / "args.json").read_text())
        iteration = int(row["iteration"])
        rate = float(row["it_per_s"])
        progress.update(iteration=iteration, target_iterations=args["iterations"],
                        iterations_per_second=rate,
                        estimated_remaining_training_minutes=(args["iterations"] - iteration) / max(rate, 1e-6) / 60,
                        training_episode_return=float(row["ep_ret_norm"]),
                        world_model_loss=float(row["wm_loss"]), critic_loss=float(row["v_loss"]))
output = ROOT / "reports/irmv/training_progress.json"
output.write_text(json.dumps(progress, indent=2))
print(json.dumps(progress, indent=2))
