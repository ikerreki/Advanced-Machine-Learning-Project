"""All figures for the report and the talks, in one place.

The notebook and the scripts call these functions, so a figure looks the same wherever it
is made. Every function returns the matplotlib Figure; pass save="name" to also write
docs/figures/<name>.png. Colours: one fixed colour per task and per method family.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.results import PERCENT, PRETTY, TASKS, mean_std, values
from src.metrics import HIGHER_IS_BETTER, MAIN_METRIC

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "docs" / "figures"
TASK_COLOR = {"seg": "#4C72B0", "depth": "#DD8452", "normal": "#55A868"}
TASK_LABEL = {"seg": "segmentation", "depth": "depth", "normal": "normals"}
PAIR_COLOR = {"depth-seg": "#8172B3", "normal-seg": "#937860", "depth-normal": "#DA8BC3"}


def style():
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                         "font.size": 10, "axes.titlesize": 11, "legend.frameon": False})


style()


def _save(fig, save):
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / f"{save}.png", bbox_inches="tight")
    return fig


# ---------------------------------------------------------------- data

def normals_to_rgb(n):
    """(3, H, W) unit normals -> (H, W, 3) colours; invalid (zero) pixels black."""
    n = np.asarray(n, dtype=np.float32)
    valid = np.abs(n).sum(0) > 0
    return np.where(valid[..., None], (n.transpose(1, 2, 0) + 1) / 2, 0).clip(0, 1)


def show_depth(ax, d, vmax=None):
    d = np.asarray(d, dtype=np.float32).squeeze()
    im = ax.imshow(np.ma.masked_where(d <= 0, d), cmap="plasma", vmin=0, vmax=vmax or max(float(d.max()), 1e-3))
    ax.set_facecolor("black")
    return im


def data_examples(arrays, indices, save=None):
    """Photo / segmentation / depth / normals for a few images (arrays: {image, seg, depth, normal})."""
    from src.data import seg_colormap
    fig, axes = plt.subplots(len(indices), 4, figsize=(12, 2.35 * len(indices)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(indices):
        seg = np.asarray(arrays["seg"][i]).astype(np.int64)
        seg[seg == 255] = -1
        axes[r, 0].imshow(np.asarray(arrays["image"][i]).transpose(1, 2, 0))
        axes[r, 1].imshow(seg_colormap(seg))
        im = show_depth(axes[r, 2], arrays["depth"][i])
        fig.colorbar(im, ax=axes[r, 2], fraction=0.035, label="m" if r == 0 else None)
        axes[r, 3].imshow(normals_to_rgb(arrays["normal"][i]))
        for c, t in enumerate(["photo", "segmentation (13 classes)", "depth (m)", "surface normals"]):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([]); axes[r, c].grid(False)
            if r == 0:
                axes[r, c].set_title(t)
    fig.tight_layout()
    return _save(fig, save)


def class_legend_and_frequency(freq: dict, class_names, save=None):
    """Bar chart of class frequencies (share of labelled pixels), bars in the class colours."""
    from src.data import _PALETTE
    ids = list(range(len(class_names)))
    share = np.array([freq[str(i)] for i in ids])
    share = share / share.sum() * 100
    order = np.argsort(share)[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(range(len(ids)), share[order], color=_PALETTE[[i + 1 for i in order]] / 255, edgecolor="black", lw=0.5)
    ax.set_xticks(range(len(ids)), [class_names[i] for i in order], rotation=40, ha="right")
    ax.set_ylabel("% of labelled pixels")
    ax.set_title("Class frequencies (train split): strongly imbalanced")
    ax.grid(axis="x")
    fig.tight_layout()
    return _save(fig, save)


def invalid_fraction_hist(per_image: dict, save=None):
    """Histogram of the share of missing-depth pixels per image, one series per split."""
    fig, ax = plt.subplots(figsize=(6, 3))
    for split, v in per_image.items():
        ax.hist(np.asarray(v) * 100, bins=30, alpha=0.6, label=f"{split} (mean {np.mean(v) * 100:.1f}%)")
    ax.set_xlabel("% of pixels without depth (and normals) in an image")
    ax.set_ylabel("images")
    ax.legend()
    ax.set_title("Missing depth per image")
    fig.tight_layout()
    return _save(fig, save)


def flip_demo(image, normal, save=None):
    """Why normals need a sign change when an image is flipped left-right."""
    from src.data import hflip_normal
    normal = np.asarray(normal, dtype=np.float32)
    panels = [(image, "photo"), (normals_to_rgb(normal), "normals"), (image[:, ::-1], "flipped photo"),
              (normals_to_rgb(hflip_normal(normal)), "flipped, x negated (correct)"),
              (normals_to_rgb(normal[:, :, ::-1]), "flipped, naive (wrong)")]
    fig, axes = plt.subplots(1, 5, figsize=(16, 2.8))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(np.clip(im, 0, 1)); ax.set_title(title); ax.axis("off")
    fig.tight_layout()
    return _save(fig, save)


# ---------------------------------------------------------------- training

def training_curves(groups: dict, task, metric=None, save=None, title=None):
    """Train loss (top) and val metric (bottom) per epoch; one colour per group, one line per seed."""
    metric = metric or MAIN_METRIC[task]
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True)
    cmap = plt.get_cmap("tab10")
    for k, (label, runs) in enumerate(groups.items()):
        for j, r in enumerate(runs):
            h = [x for x in r["history"] if task in x["train_loss"]]
            ep = [x["epoch"] for x in h]
            kw = dict(color=cmap(k), alpha=0.85, lw=1.2, label=label if j == 0 else None)
            axes[0].plot(ep, [x["train_loss"][task] for x in h], **kw)
            scale = 100 if metric in PERCENT else 1
            axes[1].plot(ep, [x["val"][task][metric] * scale for x in h if task in x["val"]], **kw)
    axes[0].set_ylabel(f"train loss ({TASK_LABEL[task]})")
    axes[1].set_ylabel(f"val {PRETTY[metric]}")
    axes[1].set_xlabel("epoch")
    axes[0].legend(fontsize=8)
    axes[0].set_title(title or f"{TASK_LABEL[task]}: training curves (one line per seed)")
    fig.tight_layout()
    return _save(fig, save)


def metric_bars(rows: dict, task, metric=None, split="test", reference=None, save=None, title=None, colors=None):
    """Mean over seeds with std error bars, one bar per row, seeds as dots.
    reference: optional {label: value} drawn as dashed horizontal lines (e.g. trivial baseline)."""
    metric = metric or MAIN_METRIC[task]
    labels = [l for l, runs in rows.items() if len(values(runs, task, metric, split))]
    fig, ax = plt.subplots(figsize=(max(4, 1.1 * len(labels) + 2), 3.4))
    for x, label in enumerate(labels):
        v = values(rows[label], task, metric, split)
        m, s = mean_std(v)
        ax.bar(x, m, yerr=0 if np.isnan(s) else s, capsize=4, alpha=0.85,
               color=(colors or {}).get(label, TASK_COLOR[task]), edgecolor="black", lw=0.5)
        ax.scatter(np.full(len(v), x) + np.linspace(-0.12, 0.12, len(v)), v, color="black", s=10, zorder=3)
    for name, val in (reference or {}).items():
        ax.axhline(val, ls="--", color="grey", lw=1)
        ax.text(len(labels) - 0.5, val, f" {name}", va="bottom", ha="right", fontsize=8, color="grey")
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    arrow = "↑" if HIGHER_IS_BETTER[metric] else "↓"
    ax.set_ylabel(f"{split} {PRETTY[metric]} {arrow}")
    ax.set_title(title or f"{TASK_LABEL[task]} ({split}, mean ± std over seeds)")
    ax.grid(axis="x")
    vals = np.concatenate([values(rows[l], task, metric, split) for l in labels]) if labels else np.array([0])
    lo, hi = vals.min(), vals.max()
    pad = (hi - lo) * 0.6 + 1e-6
    if not reference:
        ax.set_ylim(max(0, lo - pad), hi + pad)
    fig.tight_layout()
    return _save(fig, save)


def delta_bars(deltas: dict, save=None, title="Change vs single-task baselines (positive = better)"):
    """deltas: {row label: {'delta_seg': array, 'delta_depth': ..., 'delta_m': array}} -> grouped bars."""
    rows = list(deltas)
    keys = [k for k in ("delta_seg", "delta_depth", "delta_normal", "delta_m") if any(k in d for d in deltas.values())]
    colors = {"delta_seg": TASK_COLOR["seg"], "delta_depth": TASK_COLOR["depth"],
              "delta_normal": TASK_COLOR["normal"], "delta_m": "#333333"}
    w = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(rows) + 2), 3.4))
    for j, k in enumerate(keys):
        for i, r in enumerate(rows):
            if k not in deltas[r]:
                continue
            m, s = mean_std(deltas[r][k])
            ax.bar(i + (j - (len(keys) - 1) / 2) * w, m, w, yerr=0 if np.isnan(s) else s, capsize=3,
                   color=colors[k], label=k.replace("delta_", "Δ ") if i == 0 else None, edgecolor="black", lw=0.4)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(rows)), rows, rotation=15, ha="right")
    ax.set_ylabel("relative change (%)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=len(keys))
    ax.grid(axis="x")
    fig.tight_layout()
    return _save(fig, save)


def loss_scales(runs, tasks=TASKS, save=None):
    """Per-task training loss over epochs in one multi-task run (mean over seeds): does one task dominate?"""
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for t in tasks:
        curves = [[x["train_loss"][t] for x in r["history"]] for r in runs if t in r["history"][0]["train_loss"]]
        if not curves:
            continue
        n = min(map(len, curves))
        c = np.array([cv[:n] for cv in curves])
        ax.plot(range(1, n + 1), c.mean(0), color=TASK_COLOR[t], label=TASK_LABEL[t])
        ax.fill_between(range(1, n + 1), c.min(0), c.max(0), color=TASK_COLOR[t], alpha=0.2)
    ax.set_yscale("log")
    ax.set_xlabel("epoch"); ax.set_ylabel("train loss (log scale)")
    ax.set_title("Loss scales in the summed multi-task loss")
    ax.legend()
    fig.tight_layout()
    return _save(fig, save)


def gradient_conflict(runs, save=None, smooth=5):
    """Cosine similarity between task gradients on the shared encoder over training.
    Below 0 = the tasks pull the shared weights in opposite directions."""
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    pairs = [k for k in runs[0]["grad_cos"][0] if k != "step"] if runs and runs[0]["grad_cos"] else []
    for p in pairs:
        n = min(len(r["grad_cos"]) for r in runs)
        steps = np.array([g["step"] for g in runs[0]["grad_cos"][:n]])
        c = np.array([[g[p] for g in r["grad_cos"][:n]] for r in runs])
        # centred moving average that shrinks at the ends (no artificial dip at the edges)
        roll = lambda x: pd.Series(x).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
        color = PAIR_COLOR.get(p, None)
        ax.plot(steps, roll(c.mean(0)), label=p.replace("-", " / "), color=color)
        ax.fill_between(steps, roll(c.min(0)), roll(c.max(0)), alpha=0.15, color=color)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("training step"); ax.set_ylabel("cosine of task gradients")
    ax.set_title("Gradient agreement on the shared encoder (band = range over seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, save)


def alpha_matrices(run, tasks=TASKS, save=None):
    """Learned cross-stitch mixing weights (last epoch), one 3x3 matrix per ResNet stage.
    Row = task receiving features, column = task they come from."""
    alphas = np.array(run["history"][-1]["alpha"])
    fig, axes = plt.subplots(1, len(alphas), figsize=(3.1 * len(alphas), 3))
    names = [{"seg": "seg", "depth": "depth", "normal": "normals"}[t] for t in tasks]
    for k, (ax, a) in enumerate(zip(axes, alphas)):
        ax.imshow(a, cmap="Blues", vmin=0, vmax=max(1.0, a.max()))
        for i in range(len(a)):
            for j in range(len(a)):
                ax.text(j, i, f"{a[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if a[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(a)), names); ax.set_yticks(range(len(a)), names)
        ax.set_title(f"stage {k + 1}"); ax.grid(False)
    axes[0].set_ylabel("receives")
    fig.suptitle("Cross-stitch weights after training (start: 0.90 diagonal, 0.05 elsewhere)")
    fig.tight_layout()
    return _save(fig, save)


# ---------------------------------------------------------------- predictions

def prediction_grid(samples, columns, save=None, title=None):
    """samples: list of dicts with the keys named in columns; columns: [(key, kind, title)] where kind is
    'image', 'seg', 'depth' or 'normal'. Missing keys are left blank."""
    from src.data import seg_colormap
    fig, axes = plt.subplots(len(samples), len(columns), figsize=(2.9 * len(columns), 2.3 * len(samples)))
    axes = np.atleast_2d(axes)
    for r, s in enumerate(samples):
        vmax = float(np.max(s["depth_gt"])) if "depth_gt" in s else None
        for c, (key, kind, ctitle) in enumerate(columns):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if r == 0:
                ax.set_title(ctitle, fontsize=9)
            if key not in s:
                ax.axis("off")
                continue
            v = np.asarray(s[key])
            if kind == "image":
                ax.imshow(v)
            elif kind == "seg":
                ax.imshow(seg_colormap(v))
            elif kind == "depth":
                show_depth(ax, v, vmax)
            elif kind == "normal":
                ax.imshow(normals_to_rgb(v))
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, save)


# ---------------------------------------------------------------- multi-task (phases 4-5)

def pair_transfer_matrix(pair_deltas: dict, save=None,
                         title="Task pairs with hard sharing: change of the row task (%, + = better)"):
    """pair_deltas: {(task A, task B): {'delta_A': array, 'delta_B': array}} from the pair runs.
    Cell (row A, column B) = mean change of task A's main metric when it shares the encoder with B,
    against A's single-task baseline. Diagonal = the baseline itself (0)."""
    names = [t for t in TASKS if any(t in pair for pair in pair_deltas)]
    m = np.full((len(names), len(names)), np.nan)
    s = np.full_like(m, np.nan)
    for i in range(len(names)):
        m[i, i], s[i, i] = 0.0, 0.0
    for pair, d in pair_deltas.items():
        for a in pair:
            b = pair[1] if a == pair[0] else pair[0]
            if f"delta_{a}" in d:
                m[names.index(a), names.index(b)], s[names.index(a), names.index(b)] = mean_std(d[f"delta_{a}"])
    lim = max(1.0, np.nanmax(np.abs(m)))
    fig, ax = plt.subplots(figsize=(1.4 * len(names) + 2.2, 1.2 * len(names) + 1.4))
    im = ax.imshow(m, cmap="RdBu", vmin=-lim, vmax=lim)
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                ax.text(j, i, "baseline", ha="center", va="center", fontsize=8, color="grey")
            elif not np.isnan(m[i, j]):
                sd = "" if np.isnan(s[i, j]) else f"\n± {s[i, j]:.1f}"
                ax.text(j, i, f"{m[i, j]:+.1f}{sd}", ha="center", va="center", fontsize=9,
                        color="white" if abs(m[i, j]) > 0.6 * lim else "black")
    labels = [TASK_LABEL[t] for t in names]
    ax.set_xticks(range(len(names)), [f"with {l}" for l in labels])
    ax.set_yticks(range(len(names)), labels)
    ax.set_ylabel("task evaluated"); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Δ main metric (%)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, save)


def lambda_sweep(rows, save=None, title="Soft sharing: choice of λ on val (seed 0)"):
    """rows: output of src/analysis/select_lambda.select (one dict per lambda, val deltas in %)."""
    lams = [r["lambda"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for key, color, label in (("delta_seg", TASK_COLOR["seg"], "Δ seg"), ("delta_depth", TASK_COLOR["depth"], "Δ depth"),
                              ("delta_normal", TASK_COLOR["normal"], "Δ normals"), ("delta_m", "#333333", "Δm")):
        ax.plot(lams, [r[key] for r in rows], marker="o", color=color, label=label, lw=2 if key == "delta_m" else 1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("λ (weight of the L2 penalty between encoders)")
    ax.set_ylabel("val change vs single-task (%)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return _save(fig, save)
