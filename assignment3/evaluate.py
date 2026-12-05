"""Score frozen checkpoints on the clean Canvas test set."""
import argparse
from pathlib import Path

import numpy as np

from data import CLASSES, DATA_DIR, arrays, save_json, sha256
from fedavg import cpu_setup, model_for
from metrics import accuracy, score
from run import checkpoint, csv_file, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/frozen.json"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    root = args.manifest.parent
    manifest = read_json(args.manifest)
    models = {}
    for target in manifest["targets"]:
        path = root / target["file"]
        if sha256(path) != target["sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {path}")
        if path not in models:
            saved = checkpoint(path)
            if saved["spec"] != target["spec"] or saved["records"][-1]["round"] != manifest["rounds"]:
                raise ValueError(f"Frozen checkpoint metadata mismatch: {path}")
            models[path] = saved["state"]
    if not models:
        raise ValueError("A frozen manifest must contain checkpoints")
    cpu_setup()
    test = args.data_dir / "test_data.npy"
    entries = np.load(test, allow_pickle=True)
    if entries.shape != (1,):
        raise ValueError("Expected one pooled test entry")
    x, y = arrays(entries[0])
    metrics = {path: score(model_for(state).eval(), x, y)[0] for path, state in models.items()}
    rows = []
    for target in manifest["targets"]:
        metric = metrics[root / target["file"]]
        rows.append({"role": target["role"], **target["spec"]["config"], "checkpoint": target["file"],
                     **metric, "accuracy": accuracy(metric)})
    csv_file(root / "test.csv", rows)
    save_json(root / "test_counts.json", {"sha256": sha256(test), "classes": np.bincount(y, minlength=CLASSES).tolist()})
    for row in rows:
        print(f"{row['role']} s={row['seed']} b={row['scale']}: {row['correct']}/{row['examples']} ({row['accuracy']:.2%})")


if __name__ == "__main__":
    main()
