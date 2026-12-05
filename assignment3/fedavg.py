"""Model, local optimizer, sampling and the sample-weighted server update."""
from dataclasses import dataclass
from time import monotonic

import numpy as np
import torch
from torch import nn

from data import CLASSES, rng


@dataclass(frozen=True)
class Config:
    seed: int = 1668
    clients: int = 10
    epochs: int = 1
    batch: int = 32
    lr: float = 0.05
    scale: float = 0.0
    backend: str = "serial"


def cpu_setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def model_for(state=None):
    with torch.random.fork_rng(devices=[]):
        model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, CLASSES))
    if state is not None:
        model.load_state_dict(state)
    return model


def initial(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return model_for().state_dict()


def selected(shards, config, round_id):
    if not 1 <= config.clients <= len(shards):
        raise ValueError("Client count exceeds writer population or is zero")
    return rng(config.seed, 1, round_id).permutation(sorted(shards))[:config.clients].tolist()


def train_client(state, shard, round_id, config):
    started = monotonic()
    model = model_for(state)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr)
    x, y = torch.tensor(shard.fit_x), torch.tensor(shard.train_y)
    steps = 0
    for epoch in range(config.epochs):
        order = rng(config.seed, 2, shard.writer, round_id, epoch).permutation(len(y))
        for start in range(0, len(y), config.batch):
            ids = order[start:start + config.batch]
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(x[ids]), y[ids]).backward()
            optimizer.step()
            steps += 1
    return {
        "writer": shard.writer, "count": len(y), "steps": steps,
        "visits": config.epochs * len(y), "state": model.state_dict(),
        "fit_start": started, "fit_end": monotonic(),
    }


def serial_updates(state, shards, ids, round_id, config):
    updates = []
    for writer in ids:
        dispatch = monotonic()
        result = train_client(state, shards[writer], round_id, config)
        result.update(dispatch=dispatch, collect=monotonic())
        updates.append(result)
    return updates


def aggregate(updates, expected):
    if not expected or {u["writer"]: u["count"] for u in updates} != expected or len(updates) != len(expected):
        raise ValueError("Round returned missing, repeated or unexpected client updates")
    ordered = sorted(updates, key=lambda u: u["writer"])
    total = sum(expected.values())
    if min(expected.values()) <= 0:
        raise ValueError("Every selected writer must contribute training examples")
    result = {}
    for key, first in ordered[0]["state"].items():
        accumulator = torch.zeros_like(first, dtype=torch.float64)
        for update in ordered:
            accumulator.add_(update["state"][key], alpha=update["count"])
        result[key] = (accumulator / total).to(dtype=first.dtype)
    return result


def state_gap(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def state_distance(a, b):
    return sum(float((a[k] - b[k]).double().square().sum()) for k in a) ** 0.5
