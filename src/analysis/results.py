"""Loading run results (results/*.json) and turning them into tables.

Shared by the notebook (notebooks/project_overview.ipynb), src/analysis/summarize.py and
the plots, so every table and figure is computed the same way.

Run names follow one convention, which this module relies on:
  single_<task>_seed<k>                      phase 3 baselines
  mtl_hard_seed<k>, mtl_hard_uw_seed<k>      phase 4 (naive sum, uncertainty weighting)
  mtl_soft_seed<k>                           phase 5 cross-stitch
  teacher_<task>_seed<k>                     phase 6 DINOv2 teachers
  distill_<A>_from_<B>_<V>_seed<k>           phase 7 (V in v1..v4)
A "group" is a run name without the _seed<k> suffix; tables show mean and std over its seeds.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import HIGHER_IS_BETTER, MAIN_METRIC, relative_change

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
TASKS = ("seg", "depth", "normal")
METRICS = {"seg": ["miou", "pixel_acc"], "depth": ["abs_err", "abs_rel", "rmse", "delta1"],
           "normal": ["mean_angle", "median_angle", "within_11.25", "within_22.5", "within_30"]}
PERCENT = {"miou", "pixel_acc", "delta1", "within_11.25", "within_22.5", "within_30"}
PRETTY = {"miou": "mIoU (%)", "pixel_acc": "pixel acc (%)", "abs_err": "abs err (m)", "abs_rel": "abs rel",
          "rmse": "RMSE (m)", "delta1": "δ<1.25 (%)", "mean_angle": "mean angle (°)",
          "median_angle": "median angle (°)", "within_11.25": "<11.25° (%)", "within_22.5": "<22.5° (%)",
          "within_30": "<30° (%)"}


# ---------------------------------------------------------------- loading

def group_name(run_name: str) -> str:
    return re.sub(r"_seed\d+$", "", run_name)


def load_groups(pattern: str = "*", results_dir=RESULTS_DIR) -> dict:
    """{group: [run dicts sorted by seed]} for result files matching results/<pattern>_seed*.json."""
    groups = defaultdict(list)
    for p in sorted(Path(results_dir).glob(f"{pattern}_seed*.json")):
        run = json.loads(p.read_text(encoding="utf8"))
        run.setdefault("name", p.stem)
        groups[group_name(p.stem)].append(run)
    return {g: sorted(r, key=lambda x: x.get("seed", 0)) for g, r in sorted(groups.items())}


def load_trivial(results_dir=RESULTS_DIR):
    p = Path(results_dir) / "trivial_baselines.json"
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


def single_task_composite(groups: dict) -> list:
    """The three single-task baselines seen as one 'model' that solves all tasks:
    one pseudo-run per seed whose task metrics come from the matching single-task run.
    Parameters add up (three separate networks). Needs single_<task> groups."""
    by_task = {t: {r["seed"]: r for r in groups.get(f"single_{t}", [])} for t in TASKS}
    seeds = sorted(set.intersection(*[set(v) for v in by_task.values()])) if all(by_task.values()) else []
    out = []
    for s in seeds:
        runs = [by_task[t][s] for t in TASKS]
        out.append({
            "name": f"single_task_seed{s}", "seed": s,
            "metrics": {split: {t: by_task[t][s]["metrics"][split][t] for t in TASKS} for split in ("val", "test")},
            "params_total": sum(r["params_total"] for r in runs),
            "params_trainable": sum(r["params_trainable"] for r in runs),
            "latency_ms_bs1": (sum(r["latency_ms_bs1"] for r in runs) if all(r.get("latency_ms_bs1") for r in runs)
                               else None),
            "train_time_s": sum(r["train_time_s"] for r in runs),
        })
    return out


# ---------------------------------------------------------------- numbers

def values(runs, task, metric, split="test", scale=True):
    """Array of one metric over the runs of a group (x100 for percent metrics if scale)."""
    v = np.array([r["metrics"][split][task][metric] for r in runs if task in r["metrics"][split]], dtype=float)
    return v * 100 if (scale and metric in PERCENT) else v


def mean_std(v):
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))


def fmt(v, digits=2):
    m, s = mean_std(v)
    return f"{m:.{digits}f}" if np.isnan(s) else f"{m:.{digits}f} ± {s:.{digits}f}"


def metrics_table(rows: dict, tasks=TASKS, metrics=None, split="test", digits=2) -> pd.DataFrame:
    """rows: {row label: [runs]}. Cells are 'mean ± std' over seeds; '-' where a run lacks the task."""
    metrics = metrics or METRICS
    cols = [(t, m) for t in tasks for m in metrics[t]]
    data = {}
    for label, runs in rows.items():
        data[label] = [fmt(values(runs, t, m, split), digits) if len(values(runs, t, m, split)) else "-"
                       for t, m in cols]
    df = pd.DataFrame.from_dict(data, orient="index",
                                columns=pd.MultiIndex.from_tuples([(t, PRETTY[m]) for t, m in cols]))
    df.columns.names = ["task", "metric"]
    return df


def efficiency_table(rows: dict) -> pd.DataFrame:
    """Parameters, latency and training time per row (from the first run of each group)."""
    out = {}
    for label, runs in rows.items():
        r = runs[0]
        lat = r.get("latency_ms_bs1")
        out[label] = {"params (M)": r["params_total"] / 1e6,
                      "trainable (M)": r.get("params_trainable", r["params_total"]) / 1e6,
                      "latency bs1 (ms)": lat if lat is not None else np.nan,
                      "train time (min)": np.mean([x["train_time_s"] for x in runs]) / 60,
                      "seeds": len(runs)}
    return pd.DataFrame.from_dict(out, orient="index").round(2)


def delta_vs_reference(runs, reference_runs, tasks=None, split="test"):
    """Per-seed delta_m (in %, positive = better) of runs against the mean of reference_runs,
    using each task's main metric. Returns {'delta_<task>': array, 'delta_m': array}."""
    tasks = tasks or [t for t in TASKS if t in runs[0]["metrics"][split] and t in reference_runs[0]["metrics"][split]]
    ref = {t: np.mean([r["metrics"][split][t][MAIN_METRIC[t]] for r in reference_runs]) for t in tasks}
    per_task = {t: np.array([relative_change(r["metrics"][split][t][MAIN_METRIC[t]], ref[t], MAIN_METRIC[t])
                             for r in runs]) for t in tasks}
    out = {f"delta_{t}": v for t, v in per_task.items()}
    out["delta_m"] = np.mean(np.stack(list(per_task.values())), axis=0)
    return out


def delta_table(rows: dict, reference_runs, split="test") -> pd.DataFrame:
    """delta_m of every row against the reference (e.g. the single-task composite), mean ± std over seeds."""
    data = {}
    for label, runs in rows.items():
        d = delta_vs_reference(runs, reference_runs, split=split)
        data[label] = {k: fmt(v) for k, v in d.items()}
    return pd.DataFrame.from_dict(data, orient="index").fillna("-")


def significant(a, b) -> bool:
    """Rough check used in the text: is the gap between two groups' means larger than the
    sum of their seed standard deviations? (With 3 seeds a formal test has little power.)"""
    (ma, sa), (mb, sb) = mean_std(a), mean_std(b)
    return abs(ma - mb) > (np.nan_to_num(sa) + np.nan_to_num(sb))


def better(metric: str) -> str:
    return "higher is better" if HIGHER_IS_BETTER[metric] else "lower is better"


def to_latex(df: pd.DataFrame) -> str:
    """Plain LaTeX tabular (booktabs-free, no decoration) from a table above."""
    out = df.to_latex(escape=False)
    for a, b in (("%", r"\%"), ("±", r"$\pm$"), ("°", r"$^\circ$"), ("δ<", "@DELTA@"), ("<", r"$<$"),
                 ("@DELTA@", r"$\delta<$"), ("_", r"\_")):
        out = out.replace(a, b)
    return out  # needs \usepackage{booktabs}
