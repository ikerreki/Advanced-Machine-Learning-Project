"""NYUv2 data: one-off conversion from Hugging Face, cleaning, splits, augmentation.

Why a conversion step: the Hugging Face copy (`tanganke/nyuv2`) stores everything as
float32 lists (6.4 GB once loaded). We convert it once to plain .npy arrays under
data/nyuv2/, which are smaller, load with memory mapping, and are easy to copy to the
cluster without the `datasets` library.

Naming: HF "train" (795 images) -> our "train" + "val" (fixed 90/10 split, data/splits.json).
        HF "val"   (654 images) -> our "test" (only for final numbers).

Cleaning rules (verified facts and reasons in docs/phase1_data.md):
  * segmentation: 13 classes 0..12; RAW_SEG_IGNORE marks unlabelled pixels -> invalid.
  * depth: metres, not normalised; zero or non-finite -> invalid (set to 0).
  * normals: zero or non-finite vectors -> invalid (set to 0); valid ones re-normalised.
  * image: [0,1] RGB, then ImageNet mean/std normalisation.
Every sample carries one bool valid mask per task; every loss and metric uses them.

Horizontal flip: image, seg, depth and masks are mirrored; normals are mirrored AND the
horizontal component (channel NORMAL_X_CHANNEL) is negated. Verified in tests/test_data.py
and scripts/check_flip.py.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nyuv2"
SPLITS_FILE = ROOT / "data" / "splits.json"

NUM_CLASSES = 13
RAW_SEG_IGNORE = -1          # value used by tanganke/nyuv2 for unlabelled pixels (verified, see docs)
STORED_SEG_IGNORE = 255      # we store seg as uint8, so the ignore value becomes 255
NORMAL_X_CHANNEL = 0         # channel holding the horizontal component (verified, see docs)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
TASKS = ("seg", "depth", "normal")

CLASS_NAMES = ["bed", "books", "ceiling", "chair", "floor", "furniture", "objects",
               "picture", "sofa", "table", "tv", "wall", "window"]  # standard NYUv2-13 order


# ---------------------------------------------------------------- cleaning

def clean_seg(seg_raw):
    """(H, W) raw labels -> (labels int64 with invalid set to 0, valid bool)."""
    seg = np.asarray(seg_raw).astype(np.int64)
    valid = (seg >= 0) & (seg < NUM_CLASSES)  # catches -1, 255 and anything unexpected
    return np.where(valid, seg, 0), valid


def clean_depth(depth_raw):
    """(1, H, W) metres -> (depth with invalid set to 0, valid bool (H, W))."""
    d = np.asarray(depth_raw, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0)
    return np.where(valid, d, 0.0).astype(np.float32), valid[0]


def clean_normal(normal_raw):
    """(3, H, W) -> (unit normals with invalid set to 0, valid bool (H, W))."""
    n = np.asarray(normal_raw, dtype=np.float32)
    finite = np.isfinite(n).all(0)
    n = np.where(finite[None], n, 0.0)
    norm = np.linalg.norm(n, axis=0)
    valid = finite & (norm > 1e-3)
    n = np.where(valid[None], n / np.maximum(norm, 1e-6)[None], 0.0)
    return n.astype(np.float32), valid


def clean_image(image_raw):
    """(3, H, W) RGB -> float32 in [0, 1]. Non-finite values become 0."""
    img = np.nan_to_num(np.asarray(image_raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if img.max() > 1.5:  # stored as 0..255
        img = img / 255.0
    return np.clip(img, 0.0, 1.0)


# ---------------------------------------------------------------- flip

def hflip_normal(normal):
    """Mirror a (3, H, W) normal map left-right and negate its horizontal component.

    Mirroring the scene turns a surface facing left into one facing right, so the
    x component changes sign; y (vertical) and z (depth axis) are unchanged."""
    out = normal[..., ::-1].copy()
    out[NORMAL_X_CHANNEL] *= -1.0
    return out


def hflip_sample(sample: dict) -> dict:
    """Flips every array in a sample. Keys containing 'normal' get the sign rule."""
    out = {}
    for k, v in sample.items():
        if not isinstance(v, np.ndarray) or v.ndim < 2:
            out[k] = v
        elif "normal" in k and v.ndim == 3 and v.shape[0] == 3:
            out[k] = hflip_normal(v)
        else:
            out[k] = v[..., ::-1].copy()
    return out


# ---------------------------------------------------------------- splits

def make_splits(n_train_total=795, n_test=654, val_fraction=0.1, seed=0, path=SPLITS_FILE):
    """Random but fixed train/val split of the official train set; saved to data/splits.json."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_train_total)
    n_val = int(round(val_fraction * n_train_total))
    splits = {"seed": seed, "val_fraction": val_fraction,
              "train": sorted(perm[n_val:].tolist()), "val": sorted(perm[:n_val].tolist()),
              "test": list(range(n_test))}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits))
    return splits


def load_splits(path=SPLITS_FILE):
    path = Path(path)
    if not path.exists():
        return make_splits(path=path)
    return json.loads(path.read_text())


# ---------------------------------------------------------------- conversion

RAW_DIR = ROOT / "data" / "raw"


def load_raw_split(hf_split):
    """The Hugging Face split ('train' or 'val') as numpy. Uses the parquet files in
    data/raw/ (from scripts/prepare_data.py) if they are there, else the Hub."""
    from datasets import load_dataset

    files = sorted(RAW_DIR.glob(f"{hf_split}-*.parquet"))
    if files:
        ds = load_dataset("parquet", data_files={hf_split: [str(f) for f in files]}, split=hf_split,
                          cache_dir=str(ROOT / "cache" / "hf" / "datasets"))
    else:
        ds = load_dataset("tanganke/nyuv2", split=hf_split)
    return ds.with_format("numpy")


def convert_from_hf(out_dir=DATA_DIR, hf_splits=("train", "val")):
    """Reads tanganke/nyuv2 and writes cleaned compact arrays:
    {source}_image.npy uint8 (N,3,H,W), {source}_seg.npy uint8 (255 = ignore),
    {source}_depth.npy float32 (N,1,H,W), {source}_normal.npy float16 (N,3,H,W),
    for source in ('train', 'test'). Invalid depth/normal pixels are stored as 0."""
    from tqdm import tqdm

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for hf_split in hf_splits:
        name = "train" if hf_split == "train" else "test"
        ds = load_raw_split(hf_split)
        n = len(ds)
        h, w = np.asarray(ds[0]["segmentation"]).shape
        arrs = {
            "image": np.lib.format.open_memmap(out_dir / f"{name}_image.npy", "w+", np.uint8, (n, 3, h, w)),
            "seg": np.lib.format.open_memmap(out_dir / f"{name}_seg.npy", "w+", np.uint8, (n, h, w)),
            "depth": np.lib.format.open_memmap(out_dir / f"{name}_depth.npy", "w+", np.float32, (n, 1, h, w)),
            "normal": np.lib.format.open_memmap(out_dir / f"{name}_normal.npy", "w+", np.float16, (n, 3, h, w)),
        }
        for i in tqdm(range(n), desc=f"convert {hf_split}"):
            s = ds[i]
            arrs["image"][i] = np.round(clean_image(s["image"]) * 255).astype(np.uint8)
            seg, seg_valid = clean_seg(s["segmentation"])
            arrs["seg"][i] = np.where(seg_valid, seg, STORED_SEG_IGNORE).astype(np.uint8)
            arrs["depth"][i] = clean_depth(s["depth"])[0]
            arrs["normal"][i] = clean_normal(s["normal"])[0].astype(np.float16)
        for a in arrs.values():
            a.flush()


# ---------------------------------------------------------------- dataset

class NYUv2(Dataset):
    """Returns cleaned, aligned tensors for one split ('train', 'val' or 'test').

    Item keys: image (3,H,W) float normalised; seg (H,W) long; depth (1,H,W) metres;
    normal (3,H,W) unit; seg_valid / depth_valid / normal_valid (H,W) bool; index int.

    tasks: which label sets to return. Phase 7 uses this to make sure a cross-task
    student never receives the labels of the other task.
    extra: {name: array or .npy path, shape (N, C, H, W)} indexed like the source split,
    e.g. cached teacher outputs; they are flipped together with the image.

    Files are opened lazily (memory-mapped) inside each DataLoader worker. Passing open
    memmaps to workers would copy the whole arrays on Windows, where workers are spawned.
    """

    def __init__(self, split, augment=False, tasks=TASKS, data_dir=DATA_DIR, splits=None,
                 extra=None, color_jitter=0.0, arrays=None):
        assert split in ("train", "val", "test")
        self.split, self.augment, self.tasks = split, augment, tuple(tasks)
        self.color_jitter = color_jitter
        source = "test" if split == "test" else "train"
        splits = splits or load_splits()
        self.indices = np.asarray(splits[split])
        self.sources = arrays or {k: Path(data_dir) / f"{source}_{k}.npy" for k in ("image", "seg", "depth", "normal")}
        self.sources.update(extra or {})
        self.extra_names = list(extra or {})
        for k, v in self.sources.items():
            assert not isinstance(v, Path) or v.exists(), f"missing {v}; run python scripts/prepare_data.py"
        self._open = None

    @property
    def arrays(self):
        if self._open is None:
            self._open = {k: (np.load(v, mmap_mode="r") if isinstance(v, (str, Path)) else v)
                          for k, v in self.sources.items()}
        return self._open

    def __getstate__(self):  # do not ship open memmaps to worker processes
        state = self.__dict__.copy()
        state["_open"] = None
        return state

    def __len__(self):
        return len(self.indices)

    def load_raw(self, i):
        """numpy sample in [0,1] image space, before flip and normalisation."""
        j = int(self.indices[i])
        s = {"image": self.arrays["image"][j].astype(np.float32) / 255.0}
        if "seg" in self.tasks:
            seg = self.arrays["seg"][j].astype(np.int64)
            s["seg_valid"] = seg != STORED_SEG_IGNORE
            s["seg"] = np.where(s["seg_valid"], seg, 0)
        if "depth" in self.tasks:
            s["depth"] = self.arrays["depth"][j].astype(np.float32)
            s["depth_valid"] = s["depth"][0] > 0
        if "normal" in self.tasks:
            s["normal"] = self.arrays["normal"][j].astype(np.float32)
            s["normal_valid"] = np.abs(s["normal"]).sum(0) > 0
        for name in self.extra_names:
            s[name] = np.asarray(self.arrays[name][j]).astype(np.float32)
        return s

    def __getitem__(self, i):
        s = self.load_raw(i)
        flipped = False
        if self.augment and torch.rand(()) < 0.5:  # torch RNG: seeded per worker by the DataLoader
            s, flipped = hflip_sample(s), True
        if self.augment and self.color_jitter > 0:
            s["image"] = jitter(s["image"], self.color_jitter)
        s["image"] = (s["image"] - IMAGENET_MEAN) / IMAGENET_STD
        out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in s.items()}
        out["index"] = int(self.indices[i])
        out["flipped"] = flipped
        return out


def jitter(img, strength):
    """Mild brightness/contrast change on a [0,1] image (3, H, W)."""
    b, c = (1.0 + (torch.rand(2) * 2 - 1) * strength).tolist()
    mean = img.mean()
    return np.clip((img - mean) * c + mean * b, 0.0, 1.0)


def make_synthetic_arrays(n=8, h=32, w=48, seed=0):
    """Fake arrays in the stored format, for tests that should not need the real data."""
    rng = np.random.default_rng(seed)
    seg = rng.integers(0, NUM_CLASSES, (n, h, w)).astype(np.uint8)
    seg[:, :2] = STORED_SEG_IGNORE
    depth = rng.uniform(0.5, 10, (n, 1, h, w)).astype(np.float32)
    depth[:, :, :, :3] = 0.0
    normal = rng.normal(size=(n, 3, h, w)).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    normal[:, :, -2:] = 0.0
    return {"image": rng.integers(0, 256, (n, 3, h, w)).astype(np.uint8), "seg": seg,
            "depth": depth, "normal": normal.astype(np.float16)}


# ---------------------------------------------------------------- visualisation

_PALETTE = np.array([
    [0, 0, 0], [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153],
    [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152],
    [70, 130, 180], [220, 20, 60], [255, 0, 0]], dtype=np.uint8)  # index 0 = ignore (black)


def seg_colormap(seg):
    """(H, W) labels (ignore = any value outside 0..12) -> (H, W, 3) uint8 colours."""
    seg = np.asarray(seg).astype(np.int64)
    idx = np.where((seg >= 0) & (seg < NUM_CLASSES), seg + 1, 0)
    return _PALETTE[idx]
