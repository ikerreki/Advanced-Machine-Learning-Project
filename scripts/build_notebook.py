"""Builds notebooks/project_overview.ipynb from the cells below (and optionally runs it).

Why generate the notebook: the cells live here as plain text, so changes are easy to review
in git, and the notebook can always be rebuilt cleanly.

  python scripts/build_notebook.py            # write the notebook
  python scripts/build_notebook.py --execute  # write it and run all cells (outputs saved in the file)

The notebook only reads saved results (results/*.json, data/nyuv2, optional checkpoints), so it
runs on a laptop without a GPU in about a minute. Sections whose results do not exist yet say so.
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "project_overview.ipynb"

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# How much does knowing one task help another?
### Cross-task distillation and multi-task learning on NYUv2 — project overview

Advanced Machine Learning, UAB, 2026.

This notebook walks through the whole project in the order of the report: the data, how we measure,
the single-task baselines, multi-task learning with hard and soft sharing, the DINOv2 teachers and the
cross-task distillation experiments. It **only reads saved results** (`results/*.json`), so it runs on a
laptop in about a minute; training happens in `src/train.py`.

Sections whose experiments have not been run yet print *pending*. Re-run all cells after new results are
pulled. Figures are also saved to `docs/figures/` for the report and slides.
""")

code("""
# Setup: run from the repository root whatever folder Jupyter was started in.
import os, sys, json
from pathlib import Path
root = Path.cwd()
while not (root / "src").exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from src.analysis import results as R, plots as P
from src.data import CLASS_NAMES, DATA_DIR
from src.metrics import MAIN_METRIC

%matplotlib inline
pd.set_option("display.max_columns", 30)
groups = R.load_groups()           # {run group: [runs over seeds]}
trivial = R.load_trivial()
SAVE = os.environ.get("NB_SAVE", "1") == "1"   # also write figures to docs/figures/

def pending(what):
    display(Markdown(f"> **Pending:** {what}"))

print("result groups found:", {g: len(r) for g, r in groups.items()} or "none yet")
""")

md("""
## 1. The data

**NYUv2**: 1,449 photos of indoor rooms (Kinect RGB-D), at 288×384 pixels, each with three labels:

| task | output per pixel | loss | main metric |
|---|---|---|---|
| semantic segmentation | one of 13 classes | cross-entropy | mIoU ↑ |
| depth | distance in metres | L1 | abs rel ↓ |
| surface normals | 3D unit vector | 1 − cosine | mean angle ↓ |

Split: 795 official training images → **715 train + 80 val** (fixed, seed 0); the **654 official test images**
are only used for final numbers. Every loss and metric ignores invalid pixels through one mask per task.
""")

code("""
if not (DATA_DIR / "train_image.npy").exists():
    pending("no converted data; run `python scripts/prepare_data.py`")
else:
    arrays = {s: {k: np.load(DATA_DIR / f"{s}_{k}.npy", mmap_mode="r") for k in ("image", "seg", "depth", "normal")}
              for s in ("train", "test")}
    P.data_examples(arrays["train"], [0, 159, 318, 477, 636, 794], save="nb_data_examples" if SAVE else None)
    plt.show()
""")

md("""
**What to notice.** Black areas in depth and normals are pixels where the Kinect returned no depth
(windows, shiny or dark surfaces, object edges); black in segmentation is unlabelled. Normals are shown as
colours: red = facing right, green and blue mix the vertical and towards-camera components.
""")

code("""
stats = json.loads(Path("docs/phase1_data_stats.json").read_text())
facts = pd.DataFrame({
    split: {"images": s["n_images"],
            "unlabelled seg pixels (%)": 100 * s["segmentation"]["pixel_fraction_per_value"]["-1"],
            "missing depth pixels (%)": 100 * s["depth"]["zero_fraction"],
            "max depth (m)": s["depth"]["max"],
            "zero-vector normals (%)": 100 * s["normal"]["zero_vector_fraction"]}
    for split, s in (("train (official)", stats["train"]), ("test (official)", stats["val"]))}).round(2)
display(facts)
P.class_legend_and_frequency(stats["train"]["segmentation"]["pixel_fraction_per_value"], CLASS_NAMES,
                             save="nb_class_frequency" if SAVE else None)
plt.show()
""")

md("""
**Class imbalance.** Wall, furniture, objects and floor cover about 70% of the labelled pixels; books, TV and
ceiling under 1% each. mIoU averages over classes, so rare classes weigh as much as common ones: this is why
mIoU is much lower than pixel accuracy.
""")

code("""
if (DATA_DIR / "train_depth.npy").exists():
    per_image = {s: (np.asarray(arrays[s]["depth"])[:, 0] == 0).reshape(len(arrays[s]["depth"]), -1).mean(1)
                 for s in ("train", "test")}
    P.invalid_fraction_hist(per_image, save="nb_missing_depth" if SAVE else None)
    plt.show()
""")

md("""
### The flip rule
Our only augmentation is a horizontal flip. Flipping mirrors the scene, so a wall that faced right now faces
left: the **horizontal component of every normal must change sign**. We verified it on a synthetic plane (unit
test) and on 100 real images (normals recomputed from depth agree equally well before and after a flip with our
rule, 35.7° vs 58.7° with the naive rule; see `docs/phase1_data.md`).
""")

code("""
if (DATA_DIR / "train_image.npy").exists():
    i = 264
    P.flip_demo(np.asarray(arrays["train"]["image"][i]).transpose(1, 2, 0) / 255, arrays["train"]["normal"][i],
                save="nb_flip_rule" if SAVE else None)
    plt.show()
""")

md("""
## 2. Measuring, and what "no learning" scores

Metrics are accumulated over the whole split on valid pixels (mIoU from one confusion matrix).
To know what a "good" number is, we score three **trivial predictors** that use no image at all:
always the most frequent class (wall), always the mean training depth, always the mean training normal.
Any trained model must be far from these.
""")

code("""
if trivial is None:
    pending("results/trivial_baselines.json; run `python scripts/trivial_baselines.py`")
else:
    rows = []
    for split in ("val", "test"):
        for task, ms in trivial["metrics"][split].items():
            for m, v in ms.items():
                rows.append({"split": split, "task": task, "metric": R.PRETTY[m],
                             "value": v * 100 if m in R.PERCENT else v})
    display(pd.DataFrame(rows).pivot_table(index=["task", "metric"], columns="split", values="value").round(3))
    c = trivial["constants"]
    print(f"constants: majority class = {CLASS_NAMES[c['majority_class']]}, mean depth = {c['mean_depth_m']:.2f} m, "
          f"mean normal = {np.round(c['mean_normal'], 2).tolist()}")
""")

md("""
## 3. Single-task baselines (phase 3)

One network per task: ResNet18 (ImageNet weights, fully fine-tuned) + a light FPN decoder; about 11.5M
parameters each, so **34M for the three tasks**. Same protocol for every model in the project
(AdamW, lr 1e-4 encoder / 1e-3 head, cosine schedule, batch 16, 100 epochs, flip augmentation);
the epoch is chosen on val, numbers are on test, mean ± std over 3 seeds.
""")

code("""
singles = {t: groups.get(f"single_{t}", []) for t in R.TASKS}
if not any(singles.values()):
    pending("results/single_<task>_seed<k>.json (run jobs/phase3_single_task.txt)")
else:
    for t, runs in singles.items():
        if runs:
            display(Markdown(f"**{P.TASK_LABEL[t]}** ({len(runs)} seeds)"))
            table = R.metrics_table({"single-task ResNet18": runs}, tasks=[t])
            if trivial:
                triv = {"metrics": {"test": {t: trivial["metrics"]["test"][t]}}}
                table = pd.concat([table, R.metrics_table({"trivial (constant)": [triv]}, tasks=[t])])
            display(table)
    display(R.efficiency_table({f"single_{t}": r for t, r in singles.items() if r}))
""")

code("""
for t, runs in singles.items():
    if runs:
        P.training_curves({f"single_{t}": runs}, t, save=f"nb_curves_single_{t}" if SAVE else None)
        plt.show()
""")

md("""
**Sanity check.** Each baseline must be far better than its trivial predictor; if not, something is broken
and must be fixed before any comparison (it would invalidate every Δ below).
""")

code("""
if any(singles.values()) and trivial:
    for t, runs in singles.items():
        if not runs:
            continue
        m = MAIN_METRIC[t]
        model = R.mean_std(R.values(runs, t, m))[0]
        base = trivial["metrics"]["test"][t][m] * (100 if m in R.PERCENT else 1)
        ok = model > base * 1.5 if m in R.PERCENT else model < base * 0.75
        print(f"{t:7s} {R.PRETTY[m]:16s} model {model:7.3f} vs trivial {base:7.3f} -> {'OK' if ok else 'CHECK THIS'}")
""")

md("""
## 4. Multi-task learning with hard sharing (phase 4)

One ResNet18 encoder shared by the three task heads (about 11.5M parameters, **a third of the three baselines**),
trained with the plain sum of the three losses. Δ is the relative change of each task's main metric against its
single-task baseline (positive = better); Δm averages the three.
""")

code("""
composite = R.single_task_composite(groups)
mtl_rows = {"single-task (3 nets)": composite, "hard sharing (sum)": groups.get("mtl_hard", []),
            "hard sharing (uncertainty w.)": groups.get("mtl_hard_uw", []), "cross-stitch (soft)": groups.get("mtl_soft", [])}
mtl_rows = {k: v for k, v in mtl_rows.items() if v}
if len(mtl_rows) < 2 or not composite:
    pending("results/mtl_hard_seed<k>.json and all three single-task baselines")
else:
    display(R.metrics_table(mtl_rows))
    display(R.delta_table({k: v for k, v in mtl_rows.items() if k != "single-task (3 nets)"}, composite))
    display(R.efficiency_table(mtl_rows))
    P.delta_bars({k: R.delta_vs_reference(v, composite) for k, v in mtl_rows.items() if k != "single-task (3 nets)"},
                 save="nb_mtl_delta" if SAVE else None)
    plt.show()
""")

code("""
if groups.get("mtl_hard"):
    P.loss_scales(groups["mtl_hard"], save="nb_mtl_loss_scales" if SAVE else None); plt.show()
    if groups["mtl_hard"][0].get("grad_cos"):
        P.gradient_conflict(groups["mtl_hard"], save="nb_mtl_gradient_conflict" if SAVE else None); plt.show()
else:
    pending("hard-sharing runs (loss scales and gradient conflict)")
""")

md("""
**Reading the gradient plot.** Every few hundred steps we compute each task's gradient on the shared encoder and
the cosine between pairs. Near 1: the tasks want the same change. Below 0: they pull the shared weights in
opposite directions (gradient conflict), a common explanation for negative transfer.
""")

md("""
## 5. Soft sharing: cross-stitch networks (phase 5)

Three ResNet18s (about 3× the parameters of hard sharing) that exchange features after every stage through learned
3×3 mixing matrices, initialised at 0.9 on the diagonal. The final matrices show which task borrows from which.
""")

code("""
if groups.get("mtl_soft"):
    P.alpha_matrices(groups["mtl_soft"][0], save="nb_cross_stitch_alpha" if SAVE else None); plt.show()
else:
    pending("results/mtl_soft_seed<k>.json")
""")

md("""
## 6. DINOv2 teachers (phase 6)

Frozen DINOv2 ViT-B/14 (86M parameters, none trained) with a small head per task trained on NYUv2.
The teacher should beat the ResNet18 baseline of the same task; if it does not, distillation from it makes little sense.
""")

code("""
teachers = {t: groups.get(f"teacher_{t}", []) for t in R.TASKS}
if not any(teachers.values()):
    pending("results/teacher_<task>_seed<k>.json")
else:
    for t in R.TASKS:
        if teachers[t]:
            rows = {"single-task ResNet18": singles[t], "DINOv2 teacher (frozen)": teachers[t]}
            display(Markdown(f"**{P.TASK_LABEL[t]}**")); display(R.metrics_table({k: v for k, v in rows.items() if v}, tasks=[t]))
            P.metric_bars({k: v for k, v in rows.items() if v}, t, save=f"nb_teacher_{t}" if SAVE else None); plt.show()
""")

md("""
## 7. Cross-task distillation (phase 7, the core question)

A ResNet18 student learns task **A** from its labels. It also has an auxiliary head for task **B**, trained to
imitate the **teacher of B** — the student never sees B's labels (enforced by an assert in the data loader).

| variant | signal | question it answers |
|---|---|---|
| V1 | labels of A | baseline |
| V2 | labels of A + teacher of A | plain distillation |
| V3 | labels of A + teacher of **B** | **is there cross-task transfer?** |
| V4 | labels of A + labels of B | is the teacher as good as real labels of B? |

Caveat for the report: the teacher of B was trained with B's labels on the same training images, so V3 receives
information about B indirectly; the correct claim is *no direct supervision from B's labels*.
""")

code("""
VARIANTS = {"v1": "V1 labels A", "v2": "V2 + teacher A", "v3": "V3 + teacher B", "v4": "V4 + labels B"}
directions = [("seg", "depth"), ("depth", "seg"), ("seg", "normal"), ("depth", "normal")]
found = False
for a, b in directions:
    rows = {lab: groups.get(f"distill_{a}_from_{b}_{v}", []) for v, lab in VARIANTS.items()}
    rows = {k: v for k, v in rows.items() if v}
    if not rows:
        continue
    found = True
    display(Markdown(f"### student: {P.TASK_LABEL[a]}, other task: {P.TASK_LABEL[b]}"))
    display(R.metrics_table(rows, tasks=[a]))
    if "V1 labels A" in rows:
        ref = rows["V1 labels A"]
        display(R.delta_table({k: v for k, v in rows.items() if k != "V1 labels A"}, ref))
        main = MAIN_METRIC[a]
        for x, y in (("V3 + teacher B", "V1 labels A"), ("V3 + teacher B", "V4 + labels B"), ("V3 + teacher B", "V2 + teacher A")):
            if x in rows and y in rows:
                vx, vy = R.values(rows[x], a, main), R.values(rows[y], a, main)
                gap = "larger" if R.significant(vx, vy) else "NOT larger"
                print(f"{x} vs {y}: {R.fmt(vx)} vs {R.fmt(vy)} -> difference {gap} than seed variation")
    P.metric_bars(rows, a, save=f"nb_distill_{a}_from_{b}" if SAVE else None,
                  title=f"{P.TASK_LABEL[a]} student, helped by {P.TASK_LABEL[b]}"); plt.show()
if not found:
    pending("results/distill_<A>_from_<B>_<variant>_seed<k>.json")
""")

md("""
## 8. What the models actually predict

Predictions on fixed test images, from the seed-0 checkpoints if they are on this machine
(checkpoints are not in git; copy `checkpoints/<run>/best.pt` from the machine that trained them).
""")

code("""
from src.analysis.predict import load_model, predict
show = [7, 120, 333, 512]
models = {t: load_model(f"single_{t}_seed0") for t in R.TASKS}
models = {k: m for k, m in models.items() if m is not None}
if not models:
    pending("checkpoints/single_<task>_seed0/best.pt on this machine")
else:
    samples = predict({f"single_{t}": m for t, m in models.items()}, show)
    cols = [("image", "image", "photo")]
    for t, kind in (("seg", "seg"), ("depth", "depth"), ("normal", "normal")):
        cols += [(f"{t}_gt", kind, f"{P.TASK_LABEL[t]}: truth"), (f"single_{t}_{t}", kind, f"{P.TASK_LABEL[t]}: single-task")]
    P.prediction_grid(samples, cols, save="nb_predictions_single" if SAVE else None); plt.show()
""")

md("""
## 9. Everything in one table

All groups found in `results/`, test set, mean ± std over seeds (cells show "-" where a model does not solve that task).
""")

code("""
everything = {g: r for g, r in groups.items()}
if composite:
    everything = {"single-task (3 nets)": composite, **everything}
if everything:
    display(R.metrics_table(everything))
    display(R.efficiency_table(everything))
else:
    pending("any results")
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out", default=None, help="write somewhere else (e.g. for test runs)")
    args = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if args.execute:
        import asyncio
        import sys
        if sys.platform == "win32":  # the Jupyter kernel can hang on Windows' default event loop
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    out = Path(args.out) if args.out else OUT
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
