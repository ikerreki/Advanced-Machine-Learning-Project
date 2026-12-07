"""Phase 5: choose the soft-sharing weight lambda on the validation set (seed 0 only).

  python src/analysis/select_lambda.py

Reads results/mtl_soft_l2_lam<lambda>_seed0.json (from jobs/phase5_mtl_soft_lambda.txt), scores
each lambda by its VAL delta_m against the single-task baselines of seed 0 (the same rule
train.py uses to pick epochs), and writes:
  docs/phase5_lambda_selection.md   the table, for the report
  jobs/phase5_mtl_soft_seeds.txt    seeds 1 and 2 with the chosen lambda
The test set is not read here, so the choice cannot leak test information.
Note: val has only 80 images, so small differences between lambdas may be noise; the table
shows the per-task changes so this can be judged.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.metrics import MAIN_METRIC, delta_m  # noqa: E402

NAME = re.compile(r"^mtl_soft_l2_lam(?P<lam>[0-9.e+-]+)_seed0$")
TASKS = ("seg", "depth", "normal")


def load_sweep(results_dir):
    """{lambda (float): (lambda as written in the name, run dict)} for the seed-0 sweep runs."""
    out = {}
    for p in sorted(Path(results_dir).glob("mtl_soft_l2_lam*_seed0.json")):
        m = NAME.match(p.stem)
        if m:
            out[float(m["lam"])] = (m["lam"], json.loads(p.read_text(encoding="utf8")))
    return out


def single_val(results_dir, seed=0):
    ref = {}
    for t in TASKS:
        p = Path(results_dir) / f"single_{t}_seed{seed}.json"
        if not p.exists():
            sys.exit(f"missing {p}: the single-task baselines (phase 3) are needed as the reference")
        ref[t] = json.loads(p.read_text(encoding="utf8"))["metrics"]["val"][t]
    return ref


def select(results_dir):
    """Returns (rows sorted by lambda, chosen row). Each row: lambda, its text, val deltas."""
    sweep = load_sweep(results_dir)
    if not sweep:
        sys.exit("no results/mtl_soft_l2_lam*_seed0.json yet; run jobs/phase5_mtl_soft_lambda.txt first")
    ref = single_val(results_dir)
    rows = []
    for lam, (text, run) in sorted(sweep.items()):
        val = run["metrics"]["val"]
        d = delta_m({t: val[t] for t in TASKS}, ref)
        rows.append({"lambda": lam, "text": text, "best_epoch": run.get("best_epoch"), **d,
                     **{f"val_{t}": val[t][MAIN_METRIC[t]] for t in TASKS}})
    best = max(rows, key=lambda r: r["delta_m"])
    return rows, best


def write_outputs(rows, best, docs_dir, jobs_dir):
    lines = ["# Phase 5: choice of the soft-sharing weight lambda (val, seed 0)", "",
             "delta = relative change of the main val metric against the single-task baseline of seed 0, "
             "in %, positive = better (mIoU up, abs rel down, mean angle down).", "",
             "| lambda | val mIoU (%) | val abs rel | val mean angle (°) | Δ seg | Δ depth | Δ normal | Δm | best epoch |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = " **(chosen)**" if r is best else ""
        lines.append(f"| {r['text']}{mark} | {100 * r['val_seg']:.2f} | {r['val_depth']:.4f} | {r['val_normal']:.2f} | "
                     f"{r['delta_seg']:+.2f} | {r['delta_depth']:+.2f} | {r['delta_normal']:+.2f} | "
                     f"{r['delta_m']:+.2f} | {r['best_epoch']} |")
    lines += ["", f"Chosen: lambda = {best['text']} (highest val Δm). Seeds 1 and 2 are then run with it; "
              "seed 0 of the final group is the sweep run itself.", "",
              "Val has 80 images, so differences of a few tenths of a percent are within noise."]
    if len(rows) > 2 and best in (rows[0], rows[-1]):
        lines += ["", f"**Warning:** the best lambda is at the edge of the grid ({best['text']}). The optimum may lie "
                  "outside it: add one more value beyond it (10x smaller or larger) before running seeds 1 and 2."]
    Path(docs_dir).mkdir(parents=True, exist_ok=True)
    (Path(docs_dir) / "phase5_lambda_selection.md").write_text("\n".join(lines) + "\n", encoding="utf8")

    jobs = [f"# Phase 5, step 2: seeds 1 and 2 with the lambda chosen on val ({best['text']}).",
            "# Written by src/analysis/select_lambda.py; seed 0 is the sweep run with the same lambda.",
            "# Run: bash scripts/queue.sh jobs/phase5_mtl_soft_seeds.txt 1", ""]
    jobs += [f"python src/train.py --name mtl_soft_l2_lam{best['text']}_seed{s} --model mtl_soft_l2 "
             f"--tasks seg depth normal --seed {s} --soft_lambda {best['text']}" for s in (1, 2)]
    Path(jobs_dir).mkdir(parents=True, exist_ok=True)
    (Path(jobs_dir) / "phase5_mtl_soft_seeds.txt").write_text("\n".join(jobs) + "\n", encoding="utf8")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default=str(ROOT / "results"))
    ap.add_argument("--docs_dir", default=str(ROOT / "docs"))
    ap.add_argument("--jobs_dir", default=str(ROOT / "jobs"))
    args = ap.parse_args(argv)
    rows, best = select(args.results_dir)
    sys.stdout.reconfigure(errors="replace")
    print(write_outputs(rows, best, args.docs_dir, args.jobs_dir))
    print(f"\nwrote {args.jobs_dir}/phase5_mtl_soft_seeds.txt")
    return best


if __name__ == "__main__":
    main()
