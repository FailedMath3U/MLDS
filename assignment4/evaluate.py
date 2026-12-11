"""Evaluate frozen GA and Bayesian Optimization checkpoints once on the held-out test set."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import CLASSES, DEFAULT_DATA_DIR, load_test_arrays, save_json, sha256
from metrics import classification_summary
from model import build_model, configure_device
from trainer import DeviceDataset, evaluate_tensors


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results_cnn/frozen.json"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    root = args.manifest.parent
    manifest = read_json(args.manifest)
    if not manifest.get("targets"):
        raise ValueError("Frozen manifest contains no checkpoints")

    device = configure_device(args.device)
    test_x, test_y, test_sources = load_test_arrays(args.data_dir)

    results = []
    csv_rows = []
    for target in manifest["targets"]:
        ckpt_path = root / target["checkpoint"]
        if sha256(ckpt_path) != target["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint modified after freezing: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if payload["split_sha256"] != manifest["split_sha256"]:
            raise ValueError(f"Split hash mismatch in {ckpt_path}")

        cfg = payload["train_config"]
        metrics = payload.get("metrics", {})
        normalize = bool(cfg.get("normalize", False))
        norm_mean = float(metrics.get("norm_mean", target.get("norm_mean", 0.0)))
        norm_std = float(metrics.get("norm_std", target.get("norm_std", 1.0)))

        test_bundle = DeviceDataset(
            test_x,
            test_y,
            device=device,
            normalize=normalize,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )

        sel = payload["selected"]
        model = build_model(
            activation=sel["activation"],
            arch=cfg["arch"],
            seed=cfg["seed"],
            num_classes=CLASSES,
            dropout=float(cfg.get("dropout", 0.2)),
            device=device,
        )
        model.load_state_dict({k: v.to(device) for k, v in payload["state"].items()})
        f1_tensor, mean_loss, preds = evaluate_tensors(
            model, test_bundle.train_x, test_bundle.train_y, num_classes=CLASSES
        )
        summary = classification_summary(
            test_y, preds, num_classes=CLASSES, loss_sum=mean_loss * len(test_y)
        )
        assert abs(summary["macro_f1"] - f1_tensor) < 1e-12
        results.append(
            {
                "method": target["method"],
                "selected": sel,
                "final_train_f1": target["final_train_f1"],
                "epochs_run": target["epochs_run"],
                "norm_mean": norm_mean,
                "norm_std": norm_std,
                "test": summary,
            }
        )
        csv_rows.append(
            {
                "method": target["method"],
                "batch_size": sel["batch_size"],
                "activation": sel["activation"],
                "val_f1": f"{sel['val_f1']:.6f}",
                "train_f1": f"{target['final_train_f1']:.6f}",
                "test_macro_f1": f"{summary['macro_f1']:.6f}",
                "test_accuracy": f"{summary['accuracy']:.6f}",
                "test_examples": summary["examples"],
                "test_correct": summary["correct"],
            }
        )
        print(
            f"[TEST {target['method'].upper()}] B={sel['batch_size']} act={sel['activation']} "
            f"macro_f1={summary['macro_f1']:.4f} acc={summary['accuracy']:.2%} "
            f"({summary['correct']}/{summary['examples']})",
            flush=True,
        )

    save_json(
        root / "test_summary.json",
        {
            "split_sha256": manifest["split_sha256"],
            "test_sources": test_sources,
            "test_class_counts": np.bincount(test_y, minlength=CLASSES).tolist(),
            "models": results,
        },
    )
    with (root / "test.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)


if __name__ == "__main__":
    main()
