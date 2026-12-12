"""Tables and plots run on fake results shaped like every planned phase, so the notebook does
not break when real results arrive. The fake files live in a temporary folder only."""
import json

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from src.analysis import plots as P  # noqa: E402
from src.analysis import results as R  # noqa: E402

BASE = {"seg": {"miou": 0.40, "pixel_acc": 0.65},
        "depth": {"abs_err": 0.50, "abs_rel": 0.20, "rmse": 0.70, "delta1": 0.70},
        "normal": {"mean_angle": 30.0, "median_angle": 25.0, "within_11.25": 0.2, "within_22.5": 0.45, "within_30": 0.6}}


def fake_run(name, seed, tasks, factor=1.0, extra=None):
    m = {t: {k: v * factor * (1 + 0.01 * seed) for k, v in BASE[t].items()} for t in tasks}
    hist = [{"epoch": e, "train_loss": {t: 1.0 / e for t in tasks}, "val": m} for e in range(1, 6)]
    run = {"name": f"{name}_seed{seed}", "seed": seed, "metrics": {"val": m, "test": m}, "history": hist,
           "params_total": 11_447_745 * (3 if "soft" in name else 1), "params_trainable": 11_447_745,
           "latency_ms_bs1": 3.0, "train_time_s": 600.0, "grad_cos": []}
    run.update(extra or {})
    return run


@pytest.fixture()
def results_dir(tmp_path):
    def write(run):
        (tmp_path / f"{run['name']}.json").write_text(json.dumps(run))
    for s in range(3):
        for t in R.TASKS:
            write(fake_run(f"single_{t}", s, [t]))
        gc = [{"step": k * 200, "depth-normal": 0.3, "depth-seg": -0.05 * s, "normal-seg": 0.1} for k in range(20)]
        write(fake_run("mtl_hard", s, R.TASKS, 0.98, {"grad_cos": gc}))
        run = fake_run("mtl_soft", s, R.TASKS, 1.02)
        for h in run["history"]:
            h["alpha"] = [np.eye(3).tolist()] * 4
        write(run)
        for v, f in (("v1", 1.0), ("v2", 1.01), ("v3", 1.02), ("v4", 1.03)):
            write(fake_run(f"distill_seg_from_depth_{v}", s, ["seg"], f))
    return tmp_path


def test_tables(results_dir):
    g = R.load_groups(results_dir=results_dir)
    assert len(g["single_seg"]) == 3 and "mtl_hard" in g
    comp = R.single_task_composite(g)
    assert len(comp) == 3 and comp[0]["params_total"] == 3 * 11_447_745
    rows = {"single-task": comp, "hard": g["mtl_hard"], "soft": g["mtl_soft"]}
    t = R.metrics_table(rows)
    assert t.shape == (3, 11) and "±" in t.iloc[0, 0]
    d = R.delta_vs_reference(g["mtl_hard"], comp)
    # mtl_hard metrics were scaled by 0.98: lower mIoU (worse) but lower errors (better)
    assert d["delta_m"].shape == (3,)
    assert np.all(d["delta_seg"] < 0) and np.all(d["delta_depth"] > 0) and np.all(d["delta_normal"] > 0)
    assert R.delta_table(rows, comp).shape[0] == 3
    assert R.efficiency_table(rows).loc["soft", "params (M)"] > 30
    assert "pm" in R.to_latex(t)
    d3 = R.delta_vs_reference(g["distill_seg_from_depth_v3"], g["distill_seg_from_depth_v1"])
    assert set(d3) == {"delta_seg", "delta_m"} and np.all(d3["delta_seg"] > 0)


def test_plots(results_dir):
    g = R.load_groups(results_dir=results_dir)
    comp = R.single_task_composite(g)
    figs = [
        P.training_curves({"single": g["single_seg"], "hard": g["mtl_hard"]}, "seg"),
        P.metric_bars({"single": g["single_depth"], "hard": g["mtl_hard"]}, "depth", reference={"trivial": 0.44}),
        P.delta_bars({"hard": R.delta_vs_reference(g["mtl_hard"], comp), "soft": R.delta_vs_reference(g["mtl_soft"], comp)}),
        P.loss_scales(g["mtl_hard"]),
        P.gradient_conflict(g["mtl_hard"]),
        P.alpha_matrices(g["mtl_soft"][0]),
    ]
    rng = np.random.default_rng(0)
    sample = {"image": rng.random((24, 32, 3)), "seg_gt": rng.integers(-1, 13, (24, 32)),
              "depth_gt": rng.random((24, 32)) + 0.5, "normal_gt": rng.normal(size=(3, 24, 32))}
    figs.append(P.prediction_grid([sample, sample], [("image", "image", "photo"), ("seg_gt", "seg", "gt"),
                                                    ("depth_gt", "depth", "depth"), ("normal_gt", "normal", "n"),
                                                    ("missing", "seg", "missing")]))
    assert all(f is not None for f in figs)
    matplotlib.pyplot.close("all")
