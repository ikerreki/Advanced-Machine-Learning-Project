"""Phases 4-5 analysis on fake results: lambda chosen on val only, summary tables and figures.
The fake result files live in a temporary folder only."""
import json

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from src.analysis import plots as P  # noqa: E402
from src.analysis import summarize as S  # noqa: E402
from src.analysis.select_lambda import main as select_main, select  # noqa: E402

BASE = {"seg": {"miou": 0.40, "pixel_acc": 0.65},
        "depth": {"abs_err": 0.50, "abs_rel": 0.20, "rmse": 0.70, "delta1": 0.70},
        "normal": {"mean_angle": 30.0, "median_angle": 25.0, "within_11.25": 0.2, "within_22.5": 0.45, "within_30": 0.6}}


def run(name, seed, tasks, val_gain=0.0, test_gain=0.0, grad_cos=None):
    """Fake result. gain > 0 = better on every task (mIoU up, errors down) by that fraction."""
    def scaled(g):
        out = {}
        for t in tasks:
            out[t] = {k: v * (1 + g) if k in ("miou", "pixel_acc", "delta1") or k.startswith("within")
                      else v * (1 - g) for k, v in BASE[t].items()}
        return out
    val, test = scaled(val_gain), scaled(test_gain + 0.001 * seed)
    hist = [{"epoch": e, "train_loss": {t: 1.0 / e for t in tasks}, "val": val} for e in range(1, 4)]
    return {"name": f"{name}_seed{seed}", "seed": seed, "metrics": {"val": val, "test": test}, "history": hist,
            "best_epoch": 3, "params_total": 11_447_745, "params_trainable": 11_447_745,
            "latency_ms_bs1": 3.0, "train_time_s": 600.0, "grad_cos": grad_cos or []}


@pytest.fixture()
def results(tmp_path, monkeypatch):
    d = tmp_path / "results"
    d.mkdir()

    def write(r):
        (d / f"{r['name']}.json").write_text(json.dumps(r))
    for s in range(3):
        for t in ("seg", "depth", "normal"):
            write(run(f"single_{t}", s, [t]))
        gc = [{"step": k * 50, "depth-normal": 0.3, "depth-seg": -0.1, "normal-seg": 0.05} for k in range(10)]
        write(run("mtl_hard", s, ["seg", "depth", "normal"], 0.01, 0.01, gc))
        for a, b in (("seg", "depth"), ("seg", "normal"), ("depth", "normal")):
            write(run(f"mtl_hard_{a}_{b}", s, [a, b], 0.0, 0.02 if a == "seg" else -0.01))
    # lambda sweep on seed 0: 0.01 is best on val, 1 is best on TEST (must not matter)
    for lam, gv, gt in (("0.001", 0.00, 0.0), ("0.01", 0.03, 0.0), ("0.1", 0.01, 0.0), ("1", -0.02, 0.5)):
        write(run(f"mtl_soft_l2_lam{lam}", 0, ["seg", "depth", "normal"], gv, gt))
    for s in (1, 2):
        write(run("mtl_soft_l2_lam0.01", s, ["seg", "depth", "normal"], 0.03, 0.02))
    a = (np.full((3, 3), 0.05) + np.eye(3) * 0.85).tolist()
    for s in range(3):
        r = run("mtl_soft", s, ["seg", "depth", "normal"], 0.02, 0.015)
        for h in r["history"]:
            h["alpha"] = [a] * 4
        write(r)
    monkeypatch.setattr(P, "FIG_DIR", tmp_path / "figures")
    return tmp_path


def test_lambda_is_chosen_on_val_not_test(results):
    rows, best = select(results / "results")
    assert [r["lambda"] for r in rows] == [0.001, 0.01, 0.1, 1.0]
    assert best["text"] == "0.01"                      # best on val, although lambda = 1 is best on test
    assert best["delta_m"] == pytest.approx(3.0)
    select_main(["--results_dir", str(results / "results"), "--docs_dir", str(results / "docs"),
                 "--jobs_dir", str(results / "jobs")])
    jobs = (results / "jobs" / "phase5_mtl_soft_seeds.txt").read_text()
    assert "--name mtl_soft_l2_lam0.01_seed1" in jobs and "--soft_lambda 0.01" in jobs and "_seed0" not in jobs
    assert "(chosen)" in (results / "docs" / "phase5_lambda_selection.md").read_text()


def test_phase45_summary_tables_and_figures(results):
    md = "\n".join(S.phase45(results_dir=results / "results", docs_dir=results / "docs"))
    for section in ("## All three tasks", "## Change against the single-task", "## Size and cost",
                    "## Gradient conflict", "## E6: task pairs", "## Cross-stitch: how much", "lambda chosen on val (seed 0): 0.01"):
        assert section in md
    assert "soft sharing L2 (λ=0.01)" in md            # the lambda group with 3 seeds is the final one
    assert "hard: seg + depth" in md and "soft sharing: cross-stitch" in md
    assert "| 1 | 0.100 | 0.100 | 0.100 |" in md                    # 0.05 + 0.05 off-diagonal at init
    for f in ("phase45_delta", "phase45_bars_seg", "phase4_loss_scales", "phase4_grad_conflict",
              "phase4_pairs", "phase5_lambda", "phase5_alpha"):
        assert (results / "figures" / f"{f}.png").exists(), f
    assert (results / "docs" / "results_phase4_5.md").exists()


def test_pair_matrix_signs():
    # seg gains 2% next to depth; depth loses 1% next to seg
    fig = P.pair_transfer_matrix({("seg", "depth"): {"delta_seg": np.array([2.0, 2.0]),
                                                     "delta_depth": np.array([-1.0, -1.0])}})
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert any(t.startswith("+2.0") for t in texts) and any(t.startswith("-1.0") for t in texts)
