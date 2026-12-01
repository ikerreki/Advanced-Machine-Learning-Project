"""One command to get the data ready: download NYUv2, clean and convert it, check it.

  python scripts/prepare_data.py

1. Downloads the 14 parquet files of tanganke/nyuv2 (about 3 GB) into data/raw/ and checks
   each one against its SHA-256. Failed downloads are retried; complete files are skipped.
2. Converts them to cleaned compact arrays in data/nyuv2/ (about 2.4 GB), see src/data.py.
3. Uses the committed data/splits.json (train/val split), creating it only if missing.
4. Checks shapes, value ranges and invalid-pixel fractions against the numbers recorded
   in docs/phase1_data.md, so a broken download cannot go unnoticed.
Safe to re-run; it only redoes what is missing.
"""
import hashlib
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # plain HTTP downloads resume better on flaky networks
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data import DATA_DIR, RAW_DIR, SPLITS_FILE, convert_from_hf, load_splits  # noqa: E402

# name: (size in bytes, sha256) as listed by the Hugging Face API on 2026-12-01
FILES = {
    "train-00000-of-00008": (208564689, "2c340d96fa2d9d225e39721805fa302f93cf62d4506bc60d438f3aa766d30bd7"),
    "train-00001-of-00008": (197838108, "54fa7307fb4d3d10ce112c4a7a96572bc8173dd8bfe961483d1c6238ce524c4b"),
    "train-00002-of-00008": (206928318, "09e088a5a574b99e6f348326357f2c6281d0bfd2bacc98d263bc61b251d15fe5"),
    "train-00003-of-00008": (206443822, "718420c553120fa1cfe6fcccf3bbcd6e3d84b5a03beae17b8fcbb8f7a8de0317"),
    "train-00004-of-00008": (192254360, "559673d421f9db447fe0583b6d64419ec1b2e03973e643f7ad86f5d5e798dda8"),
    "train-00005-of-00008": (204439451, "7939c3b2cc87d4aef56d4c0016fd2de6613235b177bdf917f07e8699d9c09c0f"),
    "train-00006-of-00008": (205651217, "384076b252133bd12ae49d63bb6661a542cf6adf394ce21eb12debeec6fdf28d"),
    "train-00007-of-00008": (193728521, "aacccb01642c1cdf79222be716d29938b75f247f5a693a3a5d8393b6e11debea"),
    "val-00000-of-00006": (224448496, "74366586abc14e81dc1bdd759dd655be0af9c123d8fa3112181cb6f03bd0db14"),
    "val-00001-of-00006": (228002795, "9ceba06d6407e33213b3f486840b438315b67a2877feb1c54381f46bd67b6951"),
    "val-00002-of-00006": (225162181, "20874ed7a5e49c673f5af77b32e96d157d7e58bf89767659b0eff942253278bd"),
    "val-00003-of-00006": (223426698, "54e1a42177daf2efcee75f2b0838b1ab3de182c68108e0323e364aff618cc93b"),
    "val-00004-of-00006": (232700730, "e9e13121b42e755b53683c970337dbbad673ff9b7ec7f5bde5479e56dabbe940"),
    "val-00005-of-00006": (221660739, "3574bd70e27109ebce938061cf424226d12b706cfd2005970bdd89ac36d07142"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def is_complete(path, size, digest, verified):
    """Right size and right hash. Hashes are checked once per file and remembered."""
    if not path.exists() or path.stat().st_size != size:
        return False
    if path.name in verified:
        return True
    if sha256(path) == digest:
        verified.add(path.name)
        return True
    print(f"  {path.name}: hash mismatch, deleting it")
    path.unlink()
    return False


def download():
    from huggingface_hub import hf_hub_download

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    verified = set()
    for name, (size, digest) in FILES.items():
        path = RAW_DIR / f"{name}.parquet"
        for attempt in range(1, 31):
            if is_complete(path, size, digest, verified):
                break
            try:
                hf_hub_download("tanganke/nyuv2", f"data/{name}.parquet", repo_type="dataset",
                                local_dir=ROOT / "cache" / "dl")
                (ROOT / "cache" / "dl" / "data" / f"{name}.parquet").replace(path)
            except Exception as e:  # network hiccup: wait and resume
                print(f"  {name}: attempt {attempt} failed ({type(e).__name__}), retrying")
                time.sleep(min(5 * attempt, 60))
        ok = is_complete(path, size, digest, verified)
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        if not ok:
            sys.exit(f"could not download {name}; re-run the script")


def check():
    """Fails loudly if the converted arrays do not look like the verified data."""
    expect = {"train": 795, "test": 654}
    for source, n in expect.items():
        a = {k: np.load(DATA_DIR / f"{source}_{k}.npy", mmap_mode="r") for k in ("image", "seg", "depth", "normal")}
        assert a["image"].shape == (n, 3, 288, 384) and a["image"].dtype == np.uint8
        assert a["seg"].shape == (n, 288, 384) and a["depth"].shape == (n, 1, 288, 384)
        assert a["normal"].shape == (n, 3, 288, 384)
        seg = np.asarray(a["seg"][::10])
        assert set(np.unique(seg)) <= set(range(13)) | {255}, "unexpected segmentation labels"
        d = np.asarray(a["depth"][::10])
        zero = float((d == 0).mean())
        assert 0.05 < zero < 0.25 and d.max() < 11, f"depth looks wrong (zero fraction {zero:.3f})"
        nrm = np.asarray(a["normal"][::10]).astype(np.float32)
        norms = np.linalg.norm(nrm, axis=1)
        assert np.allclose(norms[norms > 0], 1, atol=1e-2), "normals are not unit length"
        print(f"check {source}: {n} images, invalid depth {100 * zero:.1f}%, ok")
    s = load_splits()
    assert len(s["train"]) == 715 and len(s["val"]) == 80 and not set(s["train"]) & set(s["val"])
    print("check splits: 715 train / 80 val / 654 test, ok")


def main():
    need = [s for s, name in (("train", "train"), ("val", "test")) if not (DATA_DIR / f"{name}_normal.npy").exists()]
    if need:
        download()
        convert_from_hf(hf_splits=tuple(need))
    if not SPLITS_FILE.exists():
        print("data/splits.json missing, creating it (seed 0)")
    check()
    print("data ready in", DATA_DIR)


if __name__ == "__main__":
    main()
