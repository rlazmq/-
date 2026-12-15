"""MNIST download, deterministic 50k/10k/10k split and leakage checks.

The official MNIST test split (10,000 images) is never used for training,
early stopping, threshold tuning or difficulty selection.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config, cfg_to_plain, ensure_dir, project_path
from .rng import derive_seed

MNIST_BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


@dataclass
class Split:
    name: str
    x_uint8: np.ndarray  # (N, 784) uint8
    y: np.ndarray  # (N,) int64
    indices: np.ndarray  # source-dataset indices

    def x(self, dtype: np.dtype | type = np.float64) -> np.ndarray:
        """Pixel values scaled to [0, 1] (voltage-like network input)."""

        return self.x_uint8.astype(dtype) / 255.0

    def __len__(self) -> int:
        return int(self.y.shape[0])


@dataclass
class Splits:
    train: Split
    validation: Split
    test: Split
    manifest: dict[str, Any]


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _download(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as fh:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(destination)


def _read_idx_images_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        data = fh.read()
    magic, count, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 2051:
        raise ValueError(f"Unexpected image IDX magic {magic} in {path}")
    arr = np.frombuffer(data, dtype=np.uint8, offset=16)
    return arr.reshape(count, rows, cols).copy()


def _read_idx_labels_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        data = fh.read()
    magic, count = struct.unpack(">II", data[:8])
    if magic != 2049:
        raise ValueError(f"Unexpected label IDX magic {magic} in {path}")
    return np.frombuffer(data, dtype=np.uint8, offset=8).astype(np.int64).copy()


def load_mnist_raw(cfg: Config, download: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return raw MNIST train/test images (N,28,28 uint8) and labels."""

    raw_dir = ensure_dir(project_path(cfg, "data_dir") / "raw")
    paths: dict[str, Path] = {}
    for key, filename in MNIST_FILES.items():
        path = raw_dir / filename
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing MNIST file: {path}. Run with download enabled.")
            _download(f"{MNIST_BASE_URL}/{filename}", path)
        paths[key] = path
    x_train = _read_idx_images_gz(paths["train_images"])
    y_train = _read_idx_labels_gz(paths["train_labels"])
    x_test = _read_idx_images_gz(paths["test_images"])
    y_test = _read_idx_labels_gz(paths["test_labels"])
    return x_train, y_train, x_test, y_test


def split_indices(n_total: int, n_train: int, n_validation: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic disjoint split of source indices. Validation indices are sorted."""

    if n_train + n_validation > n_total:
        raise ValueError("Requested split sizes exceed available rows")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    train_idx = perm[:n_train].astype(np.int64)
    val_idx = np.sort(perm[n_train : n_train + n_validation]).astype(np.int64)
    return train_idx, val_idx


def assert_no_leakage(splits: Splits) -> None:
    """Raise if train/validation overlap, shapes are wrong, or test rows are mixed."""

    tr, va, te = splits.train, splits.validation, splits.test
    if len(tr) != 50000 or len(va) != 10000 or len(te) != 10000:
        raise AssertionError(f"Unexpected split sizes: {len(tr)}/{len(va)}/{len(te)}")
    if len(set(tr.indices.tolist()) & set(va.indices.tolist())) != 0:
        raise AssertionError("Train and validation indices overlap")
    if len(np.unique(tr.indices)) != len(tr) or len(np.unique(va.indices)) != len(va):
        raise AssertionError("Duplicate indices inside train or validation")
    if tr.x_uint8.shape[1:] != (784,) or va.x_uint8.shape[1:] != (784,) or te.x_uint8.shape[1:] != (784,):
        raise AssertionError("Unexpected flattened image shape")
    if int(tr.indices.max()) >= 60000 or int(va.indices.max()) >= 60000 or int(tr.indices.min()) < 0:
        raise AssertionError("Source train indices outside 0..59999")
    # Official test indices use a separate domain. The manifest records array hashes
    # so a regenerated split can be checked against the exact arrays used in results.
    manifest = splits.manifest
    if manifest.get("hashes", {}).get("train_x") != _sha256_array(tr.x_uint8):
        raise AssertionError("Train array hash does not match manifest")
    if manifest.get("hashes", {}).get("validation_x") != _sha256_array(va.x_uint8):
        raise AssertionError("Validation array hash does not match manifest")
    if manifest.get("hashes", {}).get("test_x") != _sha256_array(te.x_uint8):
        raise AssertionError("Test array hash does not match manifest")


def prepare_splits(cfg: Config, force: bool = False, download: bool = True, save_manifest: bool = True) -> Splits:
    """Download MNIST once and build the configured disjoint splits."""

    processed_dir = ensure_dir(project_path(cfg, "processed_dir"))
    npz_path = processed_dir / "mnist_splits.npz"
    meta_path = processed_dir / "mnist_split_meta.json"
    expected = (
        int(cfg.data.train_size),
        int(cfg.data.validation_size),
        int(cfg.data.test_size),
    )
    if npz_path.exists() and meta_path.exists() and not force:
        with meta_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        stored = tuple(meta.get("sizes", []))
        if stored == expected and meta.get("split_seed") == int(cfg.data.split_seed):
            return load_splits(cfg)

    x_train_all, y_train_all, x_test, y_test = load_mnist_raw(cfg, download=download)
    if x_train_all.shape[0] != 60000 or x_test.shape[0] != 10000:
        raise ValueError("Unexpected MNIST source sizes")
    train_idx, val_idx = split_indices(
        x_train_all.shape[0], int(cfg.data.train_size), int(cfg.data.validation_size), int(cfg.data.split_seed)
    )
    x_train = x_train_all[train_idx].reshape(len(train_idx), 784)
    y_train = y_train_all[train_idx]
    x_val = x_train_all[val_idx].reshape(len(val_idx), 784)
    y_val = y_train_all[val_idx]
    x_test_flat = x_test.reshape(len(x_test), 784)
    y_test_flat = y_test

    np.savez_compressed(
        npz_path,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test_flat,
        y_test=y_test_flat,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=np.arange(len(y_test), dtype=np.int64),
    )

    manifest: dict[str, Any] = {
        "dataset": "MNIST",
        "source_url": MNIST_BASE_URL,
        "policy": cfg.data.test_policy,
        "split_seed": int(cfg.data.split_seed),
        "sizes": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
        "label_counts": {
            "train": np.bincount(y_train, minlength=10).tolist(),
            "validation": np.bincount(y_val, minlength=10).tolist(),
            "test": np.bincount(y_test, minlength=10).tolist(),
        },
        "index_domains": {
            "train_and_validation": "source MNIST train 0..59999",
            "test": "official MNIST test 0..9999",
        },
        "train_validation_index_overlap": len(set(train_idx.tolist()) & set(val_idx.tolist())),
        "validation_index_sum_sha256": hashlib.sha256(",".join(map(str, val_idx.tolist())).encode()).hexdigest(),
        "train_index_sum_sha256": hashlib.sha256(",".join(map(str, sorted(train_idx.tolist()))).encode()).hexdigest(),
        "hashes": {
            "train_x": _sha256_array(x_train),
            "train_y": _sha256_array(y_train),
            "validation_x": _sha256_array(x_val),
            "validation_y": _sha256_array(y_val),
            "test_x": _sha256_array(x_test_flat),
            "test_y": _sha256_array(y_test_flat),
        },
        "intended_use": {
            "train": "model fitting only",
            "validation": "early stopping, threshold tuning, difficulty selection, health-check study images",
            "test": "final evaluation only",
        },
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    if save_manifest:
        results_dir = ensure_dir(project_path(cfg, "results_dir"))
        with (results_dir / "data_manifest.json").open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
    return load_splits(cfg)


def load_splits(cfg: Config) -> Splits:
    processed_dir = project_path(cfg, "processed_dir")
    npz_path = processed_dir / "mnist_splits.npz"
    meta_path = processed_dir / "mnist_split_meta.json"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError("MNIST splits are not prepared. Run `python -m memristor_ai.cli prepare-data` first.")
    with np.load(npz_path) as data:
        with meta_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        train = Split("train", data["x_train"], data["y_train"].astype(np.int64), data["train_indices"].astype(np.int64))
        validation = Split(
            "validation", data["x_val"], data["y_val"].astype(np.int64), data["val_indices"].astype(np.int64)
        )
        test = Split("test", data["x_test"], data["y_test"].astype(np.int64), data["test_indices"].astype(np.int64))
    return Splits(train=train, validation=validation, test=test, manifest=manifest)


def get_split(cfg: Config, name: str) -> Split:
    splits = load_splits(cfg)
    if name == "train":
        return splits.train
    if name in ("validation", "val"):
        return splits.validation
    if name == "test":
        return splits.test
    raise ValueError(f"Unknown split: {name}")


def validation_subset_indices(cfg: Config, limit: int) -> np.ndarray:
    """Deterministic random subset of validation rows for threshold tuning."""

    validation = get_split(cfg, "validation")
    if limit >= len(validation):
        return np.arange(len(validation), dtype=np.int64)
    rng = np.random.default_rng(derive_seed(int(cfg.seed), "validation_subset", limit))
    return np.sort(rng.choice(len(validation), size=limit, replace=False)).astype(np.int64)


def split_config_snapshot(cfg: Config) -> dict[str, Any]:
    return cfg_to_plain(cfg)["data"]
