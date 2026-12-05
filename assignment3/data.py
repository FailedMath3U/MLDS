"""Read the Canvas arrays and split independently within each writer."""
import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

CLASSES = 62
DATA_DIR = Path(os.environ.get("A3_DATA", "~/Downloads/Assignment3-data")).expanduser()


@dataclass
class Shard:
    writer: int
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    noisy_x: Optional[np.ndarray] = None

    @property
    def fit_x(self):
        return self.train_x if self.noisy_x is None else self.noisy_x


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def rng(seed, stream, *keys):
    return np.random.default_rng(np.random.SeedSequence([seed, stream, *keys]))


def arrays(entry):
    images = np.asarray(entry["images"], dtype=np.float32)
    labels = np.asarray(entry["labels"])
    if (labels.ndim != 1 or images.shape != (len(labels), 28, 28)
            or not np.issubdtype(labels.dtype, np.integer)
            or not np.isfinite(images).all() or np.any((images < 0) | (images > 1))
            or np.any((labels < 0) | (labels >= CLASSES))):
        raise ValueError("Invalid Canvas image or label array")
    return images, labels.astype(np.int64)


def split_indices(writer, count):
    if count < 2:
        raise ValueError(f"Writer {writer} needs at least two examples")
    indices = rng(1668, 0, writer).permutation(count)
    boundary = 4 * count // 5
    return indices[:boundary], indices[boundary:]


def development(directory):
    path = Path(directory) / "train_data.npy"
    entries = np.load(path, allow_pickle=True)
    if entries.shape != (100,):
        raise ValueError("Expected 100 Canvas writers")
    shards, partitions, counts = {}, [], []
    for writer, entry in enumerate(entries):
        x, y = arrays(entry)
        train, val = split_indices(writer, len(y))
        shards[writer] = Shard(writer, x[train], y[train], x[val], y[val])
        partitions.append({"writer": writer, "train": train.tolist(), "validation": val.tolist()})
        counts.append(np.bincount(y, minlength=CLASSES).tolist())
    manifest = {
        "train_file_sha256": sha256(path), "partitions": partitions, "counts": counts,
        "train": sum(len(s.train_y) for s in shards.values()),
        "validation": sum(len(s.val_y) for s in shards.values()),
    }
    manifest["split_sha256"] = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    return shards, manifest


def add_laplace(images, scale, seed, writer):
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("Noise scale must be finite and nonnegative")
    if scale == 0:
        return images
    lo, hi = np.asarray([scale], dtype="<f8").view("<u4").tolist()
    generator = rng(seed, 3, writer, lo, hi)
    return (images + generator.laplace(0, scale, images.shape)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    _, manifest = development(args.data_dir)
    save_json(args.results / "split.json", manifest)
    print(f"Prepared {manifest['train']:,} train and {manifest['validation']:,} validation examples")


if __name__ == "__main__":
    main()
