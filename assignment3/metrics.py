"""Evaluate the same global model for each writer and pool sufficient statistics."""
import numpy as np
import torch
from torch.nn import functional as F

from data import CLASSES
from fedavg import model_for


@torch.inference_mode()
def score(model, x, y):
    targets = torch.from_numpy(y)
    logits = model(torch.from_numpy(x))
    correct = logits.argmax(1).eq(targets).numpy()
    return {"examples": len(y), "correct": int(correct.sum()),
            "loss_sum": float(F.cross_entropy(logits, targets, reduction="sum"))}, correct


def pool(records):
    records = list(records)
    return {k: sum(record[k] for record in records) for k in ("examples", "correct", "loss_sum")}


def accuracy(metric):
    return metric["correct"] / metric["examples"] if metric["examples"] else None


def evaluate_client(model, shard, split):
    if split == "train":
        return score(model, shard.fit_x, shard.train_y)[0]
    metric, correct = score(model, shard.val_x, shard.val_y)
    seen = np.isin(shard.val_y, shard.train_y)
    metric.update(
        writer=shard.writer, seen=[int(correct[seen].sum()), int(seen.sum())],
        unseen=[int(correct[~seen].sum()), int((~seen).sum())],
        class_total=np.bincount(shard.val_y, minlength=CLASSES).tolist(),
        class_correct=np.bincount(shard.val_y[correct], minlength=CLASSES).tolist(),
    )
    return metric


def evaluate(state, shards):
    model = model_for(state).eval()
    train = [evaluate_client(model, s, "train") for s in shards.values()]
    val = [evaluate_client(model, s, "validation") for s in shards.values()]
    return {
        "train": pool(train), "validation": pool(val),
        "seen": np.sum([v["seen"] for v in val], axis=0).tolist(),
        "unseen": np.sum([v["unseen"] for v in val], axis=0).tolist(),
        "class_total": np.sum([v["class_total"] for v in val], axis=0).tolist(),
        "class_correct": np.sum([v["class_correct"] for v in val], axis=0).tolist(),
        "writers": {v["writer"]: [v["correct"], v["examples"]] for v in val},
    }
