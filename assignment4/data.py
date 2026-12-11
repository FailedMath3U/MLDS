"""Load the Federated EMNIST digits subset and build a stratified 80/20 split."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = 10
DEFAULT_DATA_DIR = Path(os.environ.get("A4_DATA", "~/Downloads/Assignment3-data")).expanduser()


@dataclass
class SplitData:
    """Development arrays partitioned into stratified train and validation splits."""

    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    full_x: np.ndarray
    full_y: np.ndarray
    manifest: dict


def sha256(path: Path) -> str:
    """Compute hex SHA-256 of a file in fixed-size chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value: object) -> None:
    """Atomically write JSON without NaN/Inf values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def validate_arrays(images: np.ndarray, labels: np.ndarray, name: str = "dataset") -> tuple[np.ndarray, np.ndarray]:
    """Validate image tensor shape/range and integer digit labels 0..9."""
    x = np.asarray(images, dtype=np.float32)
    y = np.asarray(labels)
    if x.ndim == 2 and x.shape[1] == 784:
        x = x.reshape(-1, 28, 28)
    if y.ndim != 1 or len(x) == 0 or len(x) != len(y):
        raise ValueError(f"Invalid {name} shapes: x={x.shape}, y={y.shape}")
    if x.shape[1:] != (28, 28):
        raise ValueError(f"Expected 28x28 images in {name}, got {x.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"Expected integer labels in {name}, got {y.dtype}")
    if not np.isfinite(x).all() or np.any((x < 0.0) | (x > 1.0)):
        raise ValueError(f"Images in {name} must be finite and scaled in [0, 1]")
    if np.any((y < 0) | (y >= CLASSES)):
        raise ValueError(f"Labels in {name} must lie in [0, {CLASSES - 1}]")
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y, dtype=np.int64)


def _extract_digits_from_entries(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract digit samples (labels < 10) from LEAF-style pickled NumPy entry arrays."""
    entries = np.load(path, allow_pickle=True)
    xs = [np.asarray(entry["images"], dtype=np.float32) for entry in entries]
    ys = [np.asarray(entry["labels"], dtype=np.int64) for entry in entries]
    x_all = np.concatenate(xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    mask = (y_all >= 0) & (y_all < CLASSES)
    return validate_arrays(x_all[mask], y_all[mask], name=path.name)


def load_development_arrays(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load training digits from train_X.npy/train_y.npy or Assignment 3 train_data.npy."""
    data_dir = Path(data_dir).expanduser()
    tx_path, ty_path = data_dir / "train_X.npy", data_dir / "train_y.npy"
    raw_path = data_dir / "train_data.npy"
    if tx_path.exists() and ty_path.exists():
        x, y = validate_arrays(np.load(tx_path), np.load(ty_path), name="train_X/train_y")
        sources = {"format": "split_npy", "train_X_sha256": sha256(tx_path), "train_y_sha256": sha256(ty_path)}
    elif raw_path.exists():
        x, y = _extract_digits_from_entries(raw_path)
        sources = {"format": "leaf_entries", "train_data_sha256": sha256(raw_path)}
    else:
        raise FileNotFoundError(f"No train_X.npy/train_y.npy or train_data.npy found in {data_dir}")
    return x, y, sources


def load_test_arrays(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load held-out test digits ONLY during final frozen evaluation or explicit export."""
    data_dir = Path(data_dir).expanduser()
    ex_path, ey_path = data_dir / "test_X.npy", data_dir / "test_y.npy"
    raw_path = data_dir / "test_data.npy"
    if ex_path.exists() and ey_path.exists():
        x, y = validate_arrays(np.load(ex_path), np.load(ey_path), name="test_X/test_y")
        sources = {"format": "split_npy", "test_X_sha256": sha256(ex_path), "test_y_sha256": sha256(ey_path)}
    elif raw_path.exists():
        x, y = _extract_digits_from_entries(raw_path)
        sources = {"format": "leaf_entries", "test_data_sha256": sha256(raw_path)}
    else:
        raise FileNotFoundError(f"No test_X.npy/test_y.npy or test_data.npy found in {data_dir}")
    return x, y, sources


def stratified_split_indices(labels: np.ndarray, val_fraction: float = 0.2, seed: int = 1668) -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic per-class stratified train/validation indices."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must lie in (0, 1), got {val_fraction}")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    train_parts, val_parts = [], []
    for cls in range(CLASSES):
        cls_idx = np.flatnonzero(labels == cls)
        if len(cls_idx) < 2:
            raise ValueError(f"Class {cls} has {len(cls_idx)} samples; need >= 2 for stratified split")
        perm = cls_idx[rng.permutation(len(cls_idx))]
        n_val = max(1, min(len(perm) - 1, int(round(len(perm) * val_fraction))))
        val_parts.append(perm[:n_val])
        train_parts.append(perm[n_val:])
    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    train_idx = train_idx[rng.permutation(len(train_idx))]
    val_idx = val_idx[rng.permutation(len(val_idx))]
    return train_idx, val_idx


def development(data_dir: Path = DEFAULT_DATA_DIR, seed: int = 1668, val_fraction: float = 0.2) -> SplitData:
    """Load development data and create the deterministic 80/20 split without touching test data."""
    x, y, sources = load_development_arrays(data_dir)
    train_idx, val_idx = stratified_split_indices(y, val_fraction=val_fraction, seed=seed)
    train_y, val_y = y[train_idx], y[val_idx]
    manifest = {
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "classes": CLASSES,
        "sources": sources,
        "total_dev": int(len(y)),
        "train_count": int(len(train_idx)),
        "val_count": int(len(val_idx)),
        "dev_class_counts": np.bincount(y, minlength=CLASSES).tolist(),
        "train_class_counts": np.bincount(train_y, minlength=CLASSES).tolist(),
        "val_class_counts": np.bincount(val_y, minlength=CLASSES).tolist(),
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
    }
    digest_payload = json.dumps(manifest, sort_keys=True).encode()
    manifest["split_sha256"] = hashlib.sha256(digest_payload).hexdigest()
    return SplitData(
        train_x=x[train_idx],
        train_y=train_y,
        val_x=x[val_idx],
        val_y=val_y,
        full_x=x,
        full_y=y,
        manifest=manifest,
    )


def export_digits_npy(source_dir: Path, out_dir: Path) -> None:
    """Explicitly extract train_X/train_y/test_X/test_y from LEAF train_data/test_data arrays."""
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    tx, ty, _ = load_development_arrays(source_dir)
    ex, ey, _ = load_test_arrays(source_dir)
    np.save(out_dir / "train_X.npy", tx)
    np.save(out_dir / "train_y.npy", ty)
    np.save(out_dir / "test_X.npy", ex)
    np.save(out_dir / "test_y.npy", ey)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "export-npy"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=1668)
    args = parser.parse_args()

    if args.command == "export-npy":
        target = args.out_dir or args.data_dir
        export_digits_npy(args.data_dir, target)
        print(f"Exported digits arrays to {target}", flush=True)
        return

    split = development(args.data_dir, seed=args.seed)
    save_json(args.results / "split.json", split.manifest)
    print(
        f"Prepared {split.manifest['train_count']:,} train and "
        f"{split.manifest['val_count']:,} validation examples (split {split.manifest['split_sha256'][:12]})",
        flush=True,
    )


if __name__ == "__main__":
    main()
