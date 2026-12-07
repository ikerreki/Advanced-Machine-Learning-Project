"""Generic training and evaluation loop for every ResNet18 experiment.

One script covers single-task baselines, hard and soft multi-task models, and the
distillation students, so that they all share exactly the same protocol. What
differs between runs is only which heads exist and which signal trains each head:

  --tasks          heads in the model
  --label_tasks    heads trained with real labels (the only labels the loader returns)
  --teacher_tasks  heads trained to imitate a cached teacher (weight --kd_alpha)
  --eval_tasks     tasks evaluated on val/test and used to pick the best epoch
                   (default: the main task, i.e. the first of --tasks, for --model student;
                   label_tasks otherwise). This keeps V1-V4 strictly comparable: every
                   student variant is selected and reported on its main task only.

Examples
  single-task:   --model single --tasks seg
  hard MTL:      --model mtl_hard --tasks seg depth normal
  soft MTL (L2): --model mtl_soft_l2 --tasks seg depth normal --soft_lambda 1e-2
  V3 (seg<-depth teacher): --model student --tasks seg depth --label_tasks seg --teacher_tasks depth
  V4 (seg + real depth):   --model student --tasks seg depth --label_tasks seg depth

Distillation loss: L = L_A(real labels) + kd_alpha * L_KD (P5 used (1-a)*hard + a*soft;
here kd_alpha is a free weight so the weight on task A is the same in V1 to V4).

Cached teacher outputs (cache/teacher/<task>/train.npy) must be (795, C, h, w), indexed
like the Hugging Face train split (the same index the images use), and hold the final
teacher outputs (seg logits, depth in metres, unit normals). If h, w differ from the
image size they are bilinearly upsampled here (normals re-normalised afterwards).

Training is resumable: checkpoints/<name>/last.pt is written every few epochs and
picked up automatically if the run is restarted.
"""
import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import NYUv2, NUM_CLASSES, TASKS, load_splits  # noqa: E402
from src.losses import KD_LOSS, TASK_LOSS  # noqa: E402
from src.metrics import MAIN_METRIC, DepthMeter, NormalMeter, SegMeter, delta_m, HIGHER_IS_BETTER  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils import count_params, measure_latency, save_result, set_seed  # noqa: E402

TEACHER_DIR = ROOT / "cache" / "teacher"


# ---------------------------------------------------------------- setup

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "protocol.yaml"))
    ap.add_argument("--name", required=True, help="run name; results/<name>.json")
    ap.add_argument("--model", default="single", choices=["single", "mtl_hard", "mtl_soft_l2", "mtl_soft", "student"])
    ap.add_argument("--soft_lambda", type=float, default=1e-2,
                    help="weight of the L2 penalty between task encoders (mtl_soft_l2 only)")
    ap.add_argument("--tasks", nargs="+", required=True, choices=TASKS)
    ap.add_argument("--label_tasks", nargs="*", default=None)
    ap.add_argument("--teacher_tasks", nargs="*", default=[])
    ap.add_argument("--eval_tasks", nargs="*", default=None)
    ap.add_argument("--kd_alpha", type=float, default=1.0)
    ap.add_argument("--kd_T", type=float, default=2.0)
    # "sum" is the naive MTL loss used for every reported result. "uncertainty" (Kendall et al.,
    # 2018) is kept only as an optional extra: it was not covered in the lectures.
    ap.add_argument("--weighting", default="sum", choices=["sum", "uncertainty"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select_on", default="val", choices=["val"], help="checkpoint selection split (never test)")
    ap.add_argument("--ref_prefix", default="single", help="results/<ref_prefix>_<task>_seed<k>.json give the "
                                                            "single-task val numbers used to rank multi-task epochs")
    # overrides of the protocol file (normally left alone)
    for key, typ in [("epochs", int), ("batch_size", int), ("lr_encoder", float), ("lr_head", float),
                     ("weight_decay", float), ("warmup_epochs", float), ("color_jitter", float),
                     ("num_workers", int), ("ckpt_every", int), ("grad_log_every", int)]:
        ap.add_argument(f"--{key}", type=typ, default=None)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--limit_batches", type=int, default=None, help="debug: stop each epoch early")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    for k in list(cfg):
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    if args.no_amp:
        cfg["amp"] = False
    args.label_tasks = list(args.tasks) if args.label_tasks is None else args.label_tasks
    if args.eval_tasks is None:
        # A student is judged only on its main task in every variant (V1-V4). Otherwise V4,
        # which has labels for two tasks, would pick its epoch by the joint delta_m while
        # V1-V3 pick it by task A alone, and the comparison would be unfair.
        args.eval_tasks = [args.tasks[0]] if args.model == "student" else list(args.label_tasks)
    for t in args.label_tasks + args.teacher_tasks + args.eval_tasks:
        assert t in args.tasks, f"task {t} has no head; add it to --tasks"
    return args, cfg


def setup_logging(name):
    (ROOT / "logs").mkdir(exist_ok=True)
    tag = os.environ.get("SLURM_JOB_ID") or os.environ.get("RUN_ID") or time.strftime("%Y%m%d-%H%M%S")
    log_file = ROOT / "logs" / f"{name}_{tag}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)], force=True)
    return log_file


def teacher_arrays(teacher_tasks, source):
    """Cached teacher predictions for the given source ('train' covers train+val)."""
    out = {}
    for t in teacher_tasks:
        path = TEACHER_DIR / t / f"{source}.npy"
        assert path.exists(), f"missing teacher cache {path}; run src/cache_dino.py first (phase 6)"
        out[f"teacher_{t}"] = path  # opened lazily inside each worker
    return out


def make_loaders(args, cfg):
    splits = load_splits()
    train_ds = NYUv2("train", augment=True, tasks=args.label_tasks, splits=splits,
                     extra=teacher_arrays(args.teacher_tasks, "train"), color_jitter=cfg["color_jitter"])
    kw = dict(num_workers=cfg["num_workers"], pin_memory=args.device.startswith("cuda"),
              persistent_workers=cfg["num_workers"] > 0)
    train = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, **kw)
    val = make_eval_loader("val", args, cfg, splits)
    return train, val


def make_eval_loader(split, args, cfg, splits=None):
    """Only the labels of the evaluated tasks are loaded. The test loader is built only
    after training, so nothing during training can look at the test set."""
    ds = NYUv2(split, tasks=args.eval_tasks, splits=splits or load_splits())
    return DataLoader(ds, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
                      pin_memory=args.device.startswith("cuda"))


def make_optimizer(model, cfg, extra_params=()):
    """Two learning rates: pretrained encoder(s) small, new heads and mixing units large."""
    enc, rest = [], []
    for n, p in model.named_parameters():
        (enc if n.startswith("encoder") else rest).append(p)
    groups = [{"params": enc, "lr": cfg["lr_encoder"]}, {"params": rest + list(extra_params), "lr": cfg["lr_head"]}]
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def make_scheduler(opt, cfg, steps_per_epoch):
    total = cfg["epochs"] * steps_per_epoch
    warm = max(1, int(cfg["warmup_epochs"] * steps_per_epoch))

    def factor(step):  # linear warmup, then cosine decay to 0
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


# ---------------------------------------------------------------- losses

class UncertaintyWeights(torch.nn.Module):
    """Kendall et al. (2018): L = sum_t exp(-s_t) L_t + s_t with learned s_t = log sigma_t^2."""

    def __init__(self, tasks):
        super().__init__()
        self.log_vars = torch.nn.ParameterDict({t: torch.nn.Parameter(torch.zeros(())) for t in tasks})

    def forward(self, losses):
        return sum(torch.exp(-self.log_vars[t]) * l + self.log_vars[t] for t, l in losses.items())


def match_size(target, size, task):
    """Bilinearly resizes a cached teacher output (B, C, h, w) to the student output size.
    Does nothing when the cache is already at full resolution."""
    if tuple(target.shape[-2:]) == tuple(size):
        return target
    target = F.interpolate(target, size=size, mode="bilinear", align_corners=False)
    return F.normalize(target, dim=1) if task == "normal" else target


def compute_losses(out, batch, args):
    """Returns ({label task: loss}, {teacher task: kd loss})."""
    label = {t: TASK_LOSS[t](out[t], batch[t], batch[f"{t}_valid"]) for t in args.label_tasks}
    kd = {}
    for t in args.teacher_tasks:
        target = match_size(batch[f"teacher_{t}"].float(), out[t].shape[-2:], t)
        everywhere = torch.ones(target.shape[0], *target.shape[-2:], dtype=torch.bool, device=target.device)
        # The teacher predicts every pixel, so no ground-truth mask of task t is used here.
        kd[t] = KD_LOSS[t](out[t], target, everywhere, args.kd_T) if t == "seg" else KD_LOSS[t](out[t], target, everywhere)
    return label, kd


def gradient_cosines(model, losses):
    """Pairwise cosine between task gradients on the shared encoder (hard sharing only)."""
    shared = [p for p in model.shared_parameters() if p.requires_grad]
    grads = {}
    for t, l in losses.items():
        g = torch.autograd.grad(l, shared, retain_graph=True, allow_unused=True)
        grads[t] = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(g, shared)])
    names = sorted(grads)
    return {f"{a}-{b}": float(F.cosine_similarity(grads[a], grads[b], dim=0))
            for i, a in enumerate(names) for b in names[i + 1:]}


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(model, loader, tasks, device, amp_dtype=None, limit=None):
    model.eval()
    meters = {"seg": SegMeter(NUM_CLASSES), "depth": DepthMeter(), "normal": NormalMeter()}
    for b, batch in enumerate(loader):
        if limit and b >= limit:
            break
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        for t in tasks:
            meters[t].update(out[t].float(), batch[t].to(device), batch[f"{t}_valid"].to(device))
    return {t: meters[t].compute() for t in tasks}


def selection_score(metrics, reference):
    """Higher is better. One task: its main metric (sign-adjusted).
    Several tasks: delta_m against the single-task val numbers (or the first epoch if those are missing)."""
    if len(metrics) == 1:
        t = next(iter(metrics))
        m = MAIN_METRIC[t]
        return metrics[t][m] if HIGHER_IS_BETTER[m] else -metrics[t][m]
    return delta_m(metrics, reference)["delta_m"]


def load_reference(args):
    ref = {}
    for t in args.eval_tasks:
        p = ROOT / "results" / f"{args.ref_prefix}_{t}_seed{args.seed}.json"
        if p.exists():
            ref[t] = json.loads(p.read_text())["metrics"]["val"][t]
    return ref if len(ref) == len(args.eval_tasks) else None


# ---------------------------------------------------------------- main

def main(argv=None):
    args, cfg = parse_args(argv)
    log_file = setup_logging(args.name)
    set_seed(args.seed)
    device = args.device
    # bf16 autocast only on GPUs with native bf16 (Ampere or newer); older GPUs train in fp32.
    native_bf16 = device.startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if (cfg["amp"] and native_bf16) else None
    logging.info("run %s | args %s | protocol %s | amp %s", args.name, vars(args), cfg, amp_dtype)
    train_loader, val_loader = make_loaders(args, cfg)

    model = build_model(args.model, args.tasks).to(device)
    weighter = UncertaintyWeights(args.label_tasks).to(device) if args.weighting == "uncertainty" else None
    opt = make_optimizer(model, cfg, weighter.parameters() if weighter else ())
    steps_per_epoch = len(train_loader) if not args.limit_batches else min(len(train_loader), args.limit_batches)
    sched = make_scheduler(opt, cfg, steps_per_epoch)

    ckpt_dir = ROOT / "checkpoints" / args.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {"epoch": 0, "step": 0, "best_score": -float("inf"), "best_epoch": -1, "history": [],
             "grad_cos": [], "reference": load_reference(args), "train_time": 0.0}
    last = ckpt_dir / "last.pt"
    best_path = ckpt_dir / "best.pt"
    best_state = None  # CPU copy of the best-on-val weights; also stored inside last.pt
    if last.exists():  # resume after a crash or a time limit
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if weighter:
            weighter.load_state_dict(ck["weighter"])
        state = ck["state"]
        torch.set_rng_state(ck["rng_cpu"]); np.random.set_state(ck["rng_np"])
        # best.pt on disk may come from epochs after this checkpoint, i.e. from the run that
        # was interrupted and is now being redone. Restore the best weights that belong to
        # the resumed state, so the final evaluation and best_epoch always agree.
        best_state = ck.get("best_model")
        if best_state is not None:
            torch.save(best_state, best_path)
        elif best_path.exists():
            best_path.unlink()
        logging.info("resumed from %s at epoch %d (best so far: epoch %d)", last, state["epoch"], state["best_epoch"])

    log_grads = args.model == "mtl_hard" and len(args.label_tasks) > 1
    while state["epoch"] < cfg["epochs"]:
        epoch = state["epoch"]
        model.train()
        t0 = time.time()
        sums, n = {}, 0
        for b, batch in enumerate(train_loader):
            if args.limit_batches and b >= args.limit_batches:
                break
            for t in TASKS:  # hard guarantee for V3: no labels of non-label tasks reach the model
                assert t in args.label_tasks or t not in batch, f"labels of {t} leaked into training"
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(batch["image"])
            out = {t: v.float() for t, v in out.items()}
            label, kd = compute_losses(out, batch, args)
            total = (weighter(label) if weighter else sum(label.values())) + args.kd_alpha * sum(kd.values())
            extra = {}
            if args.model == "mtl_soft_l2":  # Lecture 5: + lambda * sum_{i<j} ||theta_i - theta_j||^2
                extra["sharing_penalty"] = model.sharing_penalty()
                total = total + args.soft_lambda * extra["sharing_penalty"]
            if log_grads and state["step"] % cfg["grad_log_every"] == 0:
                state["grad_cos"].append({"step": state["step"], **gradient_cosines(model, label)})
            opt.zero_grad(set_to_none=True)
            total.backward()
            opt.step()
            sched.step()
            state["step"] += 1
            n += 1
            for k, v in {**label, **{f"kd_{t}": v for t, v in kd.items()}, **extra, "total": total}.items():
                sums[k] = sums.get(k, 0.0) + float(v)
        state["train_time"] += time.time() - t0

        val = evaluate(model, val_loader, args.eval_tasks, device, amp_dtype, args.limit_batches)
        if state["reference"] is None and len(args.eval_tasks) > 1:
            state["reference"] = val  # fallback: rank epochs by change versus the first epoch
            logging.info("no single-task reference found; using epoch-1 val metrics as reference")
        score = selection_score(val, state["reference"])
        row = {"epoch": epoch + 1, "train_loss": {k: v / max(n, 1) for k, v in sums.items()},
               "val": {t: {k: v for k, v in m.items() if k != "iou_per_class"} for t, m in val.items()},
               "score": score, "lr": [g["lr"] for g in opt.param_groups]}
        if weighter:
            row["log_vars"] = {t: float(p) for t, p in weighter.log_vars.items()}
        if args.model == "mtl_soft":
            row["alpha"] = model.alpha_matrices()
        state["history"].append(row)
        if score > state["best_score"]:
            state["best_score"], state["best_epoch"] = score, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, best_path)
        logging.info("epoch %d | loss %s | val %s | score %.4f (best %.4f @ %d) | %.0fs", epoch + 1,
                     {k: round(v, 4) for k, v in row["train_loss"].items()},
                     {t: {k: round(v, 4) for k, v in m.items()} for t, m in row["val"].items()},
                     score, state["best_score"], state["best_epoch"], time.time() - t0)
        state["epoch"] += 1
        if state["epoch"] % cfg["ckpt_every"] == 0 or state["epoch"] == cfg["epochs"]:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "weighter": weighter.state_dict() if weighter else None, "state": state,
                        "best_model": best_state,
                        "rng_cpu": torch.get_rng_state(), "rng_np": np.random.get_state()}, last)

    # final evaluation of the best-on-val checkpoint
    model.load_state_dict(torch.load(best_path, map_location=device))
    metrics = {"val": evaluate(model, val_loader, args.eval_tasks, device, amp_dtype, args.limit_batches),
               "test": evaluate(model, make_eval_loader("test", args, cfg), args.eval_tasks, device, amp_dtype,
                                args.limit_batches)}
    latency = measure_latency(model, device=device) if device.startswith("cuda") else None
    result = {
        "name": args.name, "seed": args.seed, "args": vars(args), "protocol": cfg,
        "metrics": metrics, "best_epoch": state["best_epoch"],
        "selection_rule": "best val main metric (one task) or best val delta_m vs single-task val (several tasks)",
        "params_total": count_params(model), "params_trainable": count_params(model, trainable_only=True),
        "latency_ms_bs1": latency, "device": torch.cuda.get_device_name() if device.startswith("cuda") else "cpu",
        "torch_version": torch.__version__, "amp_dtype": str(amp_dtype),
        "train_time_s": state["train_time"], "history": state["history"], "grad_cos": state["grad_cos"],
        "log_file": str(log_file.relative_to(ROOT)),
    }
    path = save_result(args.name, result)
    logging.info("test %s", {t: {k: v for k, v in m.items() if k != "iou_per_class"} for t, m in metrics["test"].items()})
    logging.info("wrote %s", path)
    return result


if __name__ == "__main__":
    main()
