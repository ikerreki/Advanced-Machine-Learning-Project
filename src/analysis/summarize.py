"""Collects results/*.json into tables (mean and std over seeds) and training-curve plots.

  python src/analysis/summarize.py

Writes docs/results_phase3.md (markdown table for reading) and docs/tables/phase3_single.tex
(LaTeX table for the report), plus docs/figures/phase3_curves.png. Groups runs by name
without the _seed<k> suffix. Uses test metrics for the table (chosen epoch picked on val).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
METRICS = {"seg": ["miou", "pixel_acc"], "depth": ["abs_err", "abs_rel", "rmse", "delta1"],
           "normal": ["mean_angle", "median_angle", "within_11.25", "within_22.5", "within_30"]}
PERCENT = {"miou", "pixel_acc", "delta1", "within_11.25", "within_22.5", "within_30"}


def load_groups(prefix):
    groups = defaultdict(list)
    for p in sorted(RESULTS.glob(f"{prefix}*_seed*.json")):
        groups[re.sub(r"_seed\d+$", "", p.stem)].append(json.loads(p.read_text()))
    return groups


def fmt(values, metric):
    v = np.array(values) * (100 if metric in PERCENT else 1)
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def single_task_table():
    groups = load_groups("single_")
    md = ["| Task | Metric | Test (mean ± std) | Val | Trivial baseline (test) |", "|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{llcc}", r"\hline", r"Task & Metric & Single-task ResNet18 & Trivial baseline \\", r"\hline"]
    trivial_path = RESULTS / "trivial_baselines.json"
    trivial = json.loads(trivial_path.read_text())["metrics"]["test"] if trivial_path.exists() else None
    extra = []
    for task in ("seg", "depth", "normal"):
        runs = groups.get(f"single_{task}", [])
        if not runs:
            continue
        for m in METRICS[task]:
            test = fmt([r["metrics"]["test"][task][m] for r in runs], m)
            val = fmt([r["metrics"]["val"][task][m] for r in runs], m)
            triv = fmt([trivial[task][m]], m) if trivial else "-"
            md.append(f"| {task} | {m} | {test} | {val} | {triv} |")
            pm = r"$\pm$"  # kept outside the f-string so it also runs on Python < 3.12
            tex.append(f"{task} & {m.replace('_', ' ')} & {test.replace('±', pm)} & {triv} " + r"\\")
        r0 = runs[0]
        extra.append(f"| {task} | {len(runs)} seeds ({', '.join(str(r['seed']) for r in runs)}) | "
                     f"{r0['params_total'] / 1e6:.2f}M params | latency {r0['latency_ms_bs1'] or float('nan'):.1f} ms "
                     f"({r0['device']}) | best epochs {[r['best_epoch'] for r in runs]}, "
                     f"train time {np.mean([r['train_time_s'] for r in runs]) / 60:.1f} min |")
    tex += [r"\hline", r"\end{tabular}"]
    md += ["", "Percent metrics (mIoU, pixel acc, delta1, within-x) are shown x100.", "",
           "| Task | Seeds | Size | Latency (bs 1) | Other |", "|---|---|---|---|---|"] + extra
    (ROOT / "docs" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results_phase3.md").write_text("# Phase 3 results (auto-generated)\n\n" + "\n".join(md) + "\n",
                                                    encoding="utf8")
    (ROOT / "docs" / "tables" / "phase3_single.tex").write_text("\n".join(tex) + "\n", encoding="utf8")
    print("\n".join(md))
    return groups


def curves(groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = {"seg": "miou", "depth": "abs_rel", "normal": "mean_angle"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for c, task in enumerate(("seg", "depth", "normal")):
        for r in groups.get(f"single_{task}", []):
            ep = [h["epoch"] for h in r["history"]]
            axes[0, c].plot(ep, [h["train_loss"][task] for h in r["history"]], label=f"seed {r['seed']}")
            axes[1, c].plot(ep, [h["val"][task][main[task]] for h in r["history"]], label=f"seed {r['seed']}")
        axes[0, c].set_title(f"{task}: train loss"); axes[1, c].set_title(f"{task}: val {main[task]}")
        axes[1, c].set_xlabel("epoch"); axes[0, c].legend(fontsize=8)
    fig.tight_layout()
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "docs" / "figures" / "phase3_curves.png", dpi=110)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # Windows consoles may not have the ± character
    g = single_task_table()
    if any(g.values()):
        curves(g)
    else:
        print("no results/single_*_seed*.json yet", file=sys.stderr)
