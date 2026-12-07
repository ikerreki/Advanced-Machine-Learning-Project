"""Phase 6: train one DinoHead per task on the cached, frozen DINOv2 features.

  python src/train_teacher.py --task seg --seed 0

Each task gets its own head, trained independently (no interference between tasks by
construction). Only the head is trained; the 86M backbone parameters never change.
Same rules as src/train.py: the same masked losses, AdamW with a cosine schedule, the best
epoch is chosen on val (main metric of the task), the test set is evaluated once at the end,
and the result file has the same layout (results/teacher_<task>_seed<k>.json), so
src/analysis/summarize.py can read both.

Augmentation: with probability 0.5 a training sample uses the features of the flipped
image (cache/dino/train_flip.npy) together with flipped labels (normals: x negated), i.e. a
real horizontal flip, exactly as for the ResNet models.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import NUM_CLASSES, NYUv2, hflip_sample, load_splits  # noqa: E402
from src.losses import TASK_LOSS  # noqa: E402
from src.metrics import DepthMeter, NormalMeter, SegMeter  # noqa: E402
from src.models.heads import DinoHead  # noqa: E402
from src.train import make_scheduler, selection_score, setup_logging  # noqa: E402
from src.utils import count_params, measure_latency, save_result, set_seed  # noqa: E402

FEAT_DIR = ROOT / "cache" / "dino"
IMAGE_SIZE = (288, 384)


class FeatureDataset(Dataset):
    """Cached DINOv2 features + the labels of one task, for 'train', 'val' or 'test'.
    feats: {'plain': path or array, 'flip': path or array} indexed like the source images."""

    def __init__(self, split, task, augment=False, splits=None, feats=None, arrays=None):
        self.task, self.augment = task, augment
        self.labels = NYUv2(split, tasks=(task,), splits=splits or load_splits(), arrays=arrays)
        source = "test" if split == "test" else "train"
        self.feat_sources = feats or {"plain": FEAT_DIR / f"{source}.npy", "flip": FEAT_DIR / f"{source}_flip.npy"}
        if not augment:
            self.feat_sources = {"plain": self.feat_sources["plain"]}
        for v in self.feat_sources.values():
            assert not isinstance(v, Path) or v.exists(), f"missing {v}; run python src/cache_dino.py features"
        self._feats = None

    @property
    def feats(self):  # opened lazily inside each worker (see NYUv2 for why)
        if self._feats is None:
            self._feats = {k: (np.load(v, mmap_mode="r") if isinstance(v, (str, Path)) else v)
                           for k, v in self.feat_sources.items()}
        return self._feats

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_feats"] = None
        return state

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        s = self.labels.load_raw(i)
        del s["image"]  # the head never sees pixels, only backbone features
        j = int(self.labels.indices[i])
        flip = self.augment and bool(torch.rand(()) < 0.5)
        if flip:
            s = hflip_sample(s)  # labels mirrored (normals: x negated) to match the flipped features
        f = self.feats["flip" if flip else "plain"][j]
        out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in s.items()}
        out["feat"] = torch.from_numpy(np.asarray(f, dtype=np.float32))   # (3072, 20, 27)
        return out


@torch.no_grad()
def evaluate_head(head, loader, task, device):
    head.eval()
    meter = {"seg": SegMeter(NUM_CLASSES), "depth": DepthMeter(), "normal": NormalMeter()}[task]
    for batch in loader:
        y = head(batch["feat"].to(device), out_size=IMAGE_SIZE)
        meter.update(y, batch[task].to(device), batch[f"{task}_valid"].to(device))
    return {task: meter.compute()}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["seg", "depth", "normal"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=str(ROOT / "configs" / "teacher.yaml"))
    ap.add_argument("--name", default=None, help="default teacher_<task>_seed<k>")
    for key, typ in [("epochs", int), ("batch_size", int), ("lr", float), ("weight_decay", float),
                     ("warmup_epochs", float), ("num_workers", int)]:
        ap.add_argument(f"--{key}", type=typ, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    for k in list(cfg):
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    args.name = args.name or f"teacher_{args.task}_seed{args.seed}"
    return args, cfg


def main(argv=None, feats=None, arrays=None, splits=None):
    """feats / arrays / splits are only passed by tests (synthetic data)."""
    args, cfg = parse_args(argv)
    log_file = setup_logging(args.name)
    set_seed(args.seed)
    device, task = args.device, args.task
    logging.info("run %s | args %s | config %s", args.name, vars(args), cfg)

    splits = splits or load_splits()
    kw = dict(num_workers=cfg["num_workers"], pin_memory=device.startswith("cuda"))
    train_ds = FeatureDataset("train", task, augment=True, splits=splits,
                              feats=feats and feats["train"], arrays=arrays and arrays["train"])
    val_ds = FeatureDataset("val", task, splits=splits, feats=feats and feats["train"],
                            arrays=arrays and arrays["train"])
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], **kw)

    head = DinoHead(task, in_channels=train_ds[0]["feat"].shape[0]).to(device)   # 3072 for ViT-B
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = make_scheduler(opt, cfg, len(train_loader))
    loss_fn = TASK_LOSS[task]

    ckpt_dir = ROOT / "checkpoints" / args.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_score, best_epoch, history, train_time = -float("inf"), -1, [], 0.0
    for epoch in range(cfg["epochs"]):
        head.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for batch in train_loader:
            y = head(batch["feat"].to(device, non_blocking=True), out_size=IMAGE_SIZE)
            loss = loss_fn(y, batch[task].to(device), batch[f"{task}_valid"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum, n = loss_sum + float(loss), n + 1
        train_time += time.time() - t0
        val = evaluate_head(head, val_loader, task, device)
        score = selection_score(val, None)
        history.append({"epoch": epoch + 1, "train_loss": {task: loss_sum / max(n, 1)},
                        "val": {t: {k: v for k, v in m.items() if k != "iou_per_class"} for t, m in val.items()},
                        "score": score})
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            torch.save(head.state_dict(), ckpt_dir / "best.pt")
        logging.info("epoch %d | loss %.4f | val %s | best @ %d | %.0fs", epoch + 1, loss_sum / max(n, 1),
                     history[-1]["val"][task], best_epoch, time.time() - t0)

    # final evaluation of the best-on-val head; the test loader is built only now
    head.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device))
    test_ds = FeatureDataset("test", task, splits=splits, feats=feats and feats["test"],
                             arrays=arrays and arrays["test"])
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], **kw)
    metrics = {"val": evaluate_head(head, val_loader, task, device), "test": evaluate_head(head, test_loader, task, device)}

    params_backbone, latency = None, None
    if device.startswith("cuda"):  # full teacher on a raw image: backbone + head
        from src.models.dino_teacher import DinoBackbone, DinoTeacher
        teacher = DinoTeacher((task,), DinoBackbone()).to(device)
        teacher.heads[task].load_state_dict(head.state_dict())
        params_backbone = count_params(teacher.backbone)
        latency = measure_latency(teacher, device=device)
    result = {
        "name": args.name, "seed": args.seed, "args": vars(args), "protocol": cfg, "metrics": metrics,
        "best_epoch": best_epoch, "selection_rule": "best val main metric of the task",
        "params_total": (params_backbone or 0) + count_params(head), "params_trainable": count_params(head),
        "params_backbone_frozen": params_backbone, "latency_ms_bs1": latency,
        "device": torch.cuda.get_device_name() if device.startswith("cuda") else "cpu",
        "torch_version": torch.__version__, "train_time_s": train_time, "history": history,
        "log_file": str(Path(log_file).relative_to(ROOT)),
    }
    path = save_result(args.name, result)
    logging.info("test %s", {t: {k: v for k, v in m.items() if k != "iou_per_class"} for t, m in metrics["test"].items()})
    logging.info("wrote %s", path)
    return result


if __name__ == "__main__":
    main()
