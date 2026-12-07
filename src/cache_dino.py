"""Phase 6 caches: frozen DINOv2 features (once) and teacher predictions (after head training).

  python src/cache_dino.py features                 # 1. before training the heads
  python src/cache_dino.py predict --seed 0         # 2. after src/train_teacher.py

1. features: runs the frozen backbone once over every image and stores the (3072, 20, 27)
   feature grids as float16 under cache/dino/:
     train.npy       (795, 3072, 20, 27)  all 795 official train images (our train + val)
     train_flip.npy  (795, ...)           the same images flipped left-right (real flip
                                          augmentation for the heads, not an approximation)
     test.npy        (654, ...)
   About 3.3 MB per image, so about 7.4 GB in total. The disk space is checked first.
   Because the backbone is frozen, this is exactly what it would compute at every epoch;
   caching turns head training from hours into minutes.

2. predict: loads the trained head of each task (checkpoints/teacher_<task>_seed<k>/best.pt)
   and stores the teacher outputs that src/train.py distils from, indexed like the images:
     cache/teacher/seg/{train,test}.npy     logits at 80x108 (float16). src/train.py upsamples
                                            them bilinearly, which gives exactly the
                                            full-resolution logits (last head op is bilinear).
     cache/teacher/depth/{train,test}.npy   depth in metres at 288x384 (float16)
     cache/teacher/normal/{train,test}.npy  unit normals at 288x384 (float16)
   Distillation flips these cached maps together with the image (src/data.py). That is an
   approximation of running the teacher on the flipped image; it is stated in the docs.

Both steps are skipped if their output already exists (delete the folder to redo them).
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
sys.path.insert(0, str(ROOT))

from src.data import NYUv2  # noqa: E402
from src.models.dino_teacher import GRID, DinoBackbone  # noqa: E402
from src.models.heads import DinoHead  # noqa: E402

FEAT_DIR = ROOT / "cache" / "dino"
TEACHER_DIR = ROOT / "cache" / "teacher"
N_SOURCE = {"train": 795, "test": 654}


def all_images_splits():
    """Splits that cover every image of each source, in source order (index j = position j)."""
    return {"train": list(range(N_SOURCE["train"])), "val": [], "test": list(range(N_SOURCE["test"]))}


def image_loader(source, batch_size, num_workers, data_dir=None, arrays=None):
    kw = {"data_dir": data_dir} if data_dir else {}
    ds = NYUv2(source, augment=False, tasks=(), splits=all_images_splits(), arrays=arrays, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def check_disk(path, n_bytes):
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    print(f"need about {n_bytes / 2**30:.1f} GB in {path}, free {free / 2**30:.1f} GB")
    if free < 1.05 * n_bytes:
        sys.exit("not enough disk space; free some space or point cache/ to a bigger disk (symlink)")


@torch.no_grad()
def cache_features(backbone, device, batch_size=16, num_workers=4, out_dir=FEAT_DIR, arrays=None):
    c = backbone.out_channels
    per_image = c * GRID[0] * GRID[1] * 2  # float16
    jobs = [("train", False), ("train", True), ("test", False)]
    todo = [(s, f) for s, f in jobs if not (out_dir / f"{s}{'_flip' if f else ''}.done").exists()]
    check_disk(out_dir, per_image * sum(N_SOURCE[s] for s, _ in todo))
    backbone.to(device).eval()
    for source, flip in todo:
        name = f"{source}{'_flip' if flip else ''}"
        n = N_SOURCE[source] if arrays is None else len(arrays[source]["image"])
        out = np.lib.format.open_memmap(out_dir / f"{name}.npy", "w+", np.float16, (n, c, *GRID))
        loader = image_loader(source, batch_size, num_workers, arrays=arrays and arrays[source])
        for batch in loader:
            x = batch["image"].to(device)                       # (B, 3, 288, 384), normalised
            if flip:
                x = torch.flip(x, dims=[-1])                    # flipping commutes with normalisation
            out[batch["index"].numpy()] = backbone(x).half().cpu().numpy()
        out.flush()
        del out
        (out_dir / f"{name}.done").write_text("ok")
        print(f"cached {name}: {n} images -> {out_dir / name}.npy")


def load_head(task, seed, device, ckpt_root=ROOT / "checkpoints", in_channels=3072):
    head = DinoHead(task, in_channels)
    head.load_state_dict(torch.load(ckpt_root / f"teacher_{task}_seed{seed}" / "best.pt", map_location=device))
    return head.to(device).eval()


@torch.no_grad()
def cache_predictions(tasks, seed, device, batch_size=16, feat_dir=FEAT_DIR, out_dir=TEACHER_DIR,
                      ckpt_root=ROOT / "checkpoints"):
    channels = np.load(feat_dir / "train.npy", mmap_mode="r").shape[1]   # 3072 for ViT-B
    for task in tasks:
        head = load_head(task, seed, device, ckpt_root, in_channels=channels)
        (out_dir / task).mkdir(parents=True, exist_ok=True)
        for source in ("train", "test"):
            path = out_dir / task / f"{source}.npy"
            if path.exists():
                print(f"skip {path} (exists)")
                continue
            feats = np.load(feat_dir / f"{source}.npy", mmap_mode="r")
            n = len(feats)
            shape = (n, 13, 4 * GRID[0], 4 * GRID[1]) if task == "seg" else \
                    (n, 1 if task == "depth" else 3, 288, 384)
            out = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), "w+", np.float16, shape)
            for i in range(0, n, batch_size):
                f = torch.from_numpy(np.array(feats[i:i + batch_size], dtype=np.float32)).to(device)
                y = head(f, low_res=True) if task == "seg" else head(f, out_size=(288, 384))
                out[i:i + len(f)] = y.half().cpu().numpy()
            out.flush()
            del out
            path.with_suffix(".tmp.npy").replace(path)   # only complete files get the final name
            print(f"cached teacher {task} {source}: {shape} -> {path}")
        (out_dir / task / "info.json").write_text(json.dumps(
            {"task": task, "head_seed": seed, "checkpoint": f"checkpoints/teacher_{task}_seed{seed}/best.pt",
             "format": "seg: logits at 80x108; depth: metres; normal: unit vectors"}, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["features", "predict"])
    ap.add_argument("--tasks", nargs="+", default=["seg", "depth", "normal"])
    ap.add_argument("--seed", type=int, default=0, help="which trained head to use for the predictions")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if args.step == "features":
        cache_features(DinoBackbone(), args.device, args.batch_size, args.num_workers)
    else:
        cache_predictions(args.tasks, args.seed, args.device, args.batch_size)


if __name__ == "__main__":
    main()
