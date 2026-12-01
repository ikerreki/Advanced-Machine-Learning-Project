"""NYUv2 loading for multi-task learning (segmentation, depth, surface normals).

Source: Hugging Face `tanganke/nyuv2` (795 train, 654 val, each 288x384).
Per the dataset card: image (3,288,384) float32, segmentation (288,384) int64,
depth (1,288,384) float32, normal (3,288,384) float32.

ASSUMPTIONS to check with notebooks/01_explore_nyuv2.ipynb (the card does not say):
  * segmentation uses 13 classes (0..12) and -1 for unlabelled pixels
  * depth is in metres and 0 marks invalid pixels
  * normals are unit vectors and (0,0,0) marks invalid pixels
  * images are either in [0,1] or [0,255]
If a number differs, change the constants below, nothing else depends on them.
"""
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

NUM_CLASSES = 13
IGNORE_INDEX = -1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TASKS = ("seg", "depth", "normal")


def load_hf_split(split: str):
    """Returns the Hugging Face split with torch tensors. split: 'train' or 'val'."""
    from datasets import load_dataset

    ds = load_dataset("tanganke/nyuv2", split=split)
    return ds.with_format("torch")


class NYUv2(Dataset):
    """Wraps a Hugging Face split (or any list of sample dicts) for training.

    Returns a dict with: image (3,H,W) normalised with ImageNet stats,
    seg (H,W) long, depth (1,H,W), normal (3,H,W).
    """

    def __init__(self, data, img_size=None, limit=None):
        self.data = data
        self.img_size = tuple(img_size) if img_size else None
        self.n = len(data) if limit is None else min(limit, len(data))
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        self.register = (mean, std)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        s = self.data[i]
        image = s["image"].float()
        if image.max() > 1.5:  # values in [0,255]
            image = image / 255.0
        seg = s["segmentation"].long()
        depth = s["depth"].float()
        normal = s["normal"].float()

        if self.img_size is not None and tuple(image.shape[-2:]) != self.img_size:
            size = self.img_size
            image = F.interpolate(image[None], size=size, mode="bilinear", align_corners=False)[0]
            seg = F.interpolate(seg[None, None].float(), size=size, mode="nearest")[0, 0].long()
            depth = F.interpolate(depth[None], size=size, mode="nearest")[0]
            normal = F.interpolate(normal[None], size=size, mode="nearest")[0]

        mean, std = self.register
        image = (image - mean) / std
        return {"image": image, "seg": seg, "depth": depth, "normal": normal}


def make_synthetic(n=16, h=64, w=64, seed=0):
    """Random samples with the same format as the real dataset. For tests and smoke runs."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        seg = torch.randint(-1, NUM_CLASSES, (h, w), generator=g)
        depth = torch.rand(1, h, w, generator=g) * 9 + 0.5
        depth[:, : h // 8] = 0.0  # some invalid pixels
        normal = F.normalize(torch.randn(3, h, w, generator=g), dim=0)
        normal[:, : h // 8] = 0.0
        out.append(
            {
                "image": torch.rand(3, h, w, generator=g),
                "segmentation": seg,
                "depth": depth,
                "normal": normal,
            }
        )
    return out


def describe_sample(s):
    """Prints the real value ranges of one sample. Use it in the first notebook."""
    seg = s["segmentation"]
    print("image  :", tuple(s["image"].shape), "min/max", float(s["image"].min()), float(s["image"].max()))
    print("seg    :", tuple(seg.shape), "unique", torch.unique(seg).tolist())
    d = s["depth"]
    print("depth  :", tuple(d.shape), "min/max", float(d.min()), float(d.max()), "zeros:", float((d == 0).float().mean()))
    n = s["normal"]
    norms = n.norm(dim=0)
    print("normal :", tuple(n.shape), "min/max", float(n.min()), float(n.max()), "norm min/max", float(norms.min()), float(norms.max()))
