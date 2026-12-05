"""Run falsifiable checks and save their measured evidence."""
import argparse
import hashlib
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from data import DATA_DIR, Shard, add_laplace, development, rng, save_json, split_indices
from fedavg import Config, aggregate, cpu_setup, initial, model_for, selected, serial_updates, state_gap, train_client
from metrics import accuracy, evaluate, evaluate_client, pool
from run import checkpoint, clean_choices, fit, read_json, run_dir


class Evidence:
    def __init__(self):
        self.rows = []

    def record(self, name, expected, observed, passed, tolerance=None):
        row = {"check": name, "expected": expected, "observed": observed,
               "tolerance": tolerance, "passed": bool(passed)}
        self.rows.append(row)
        print(f"{'PASS' if passed else 'FAIL'} {name}: {observed}", flush=True)

    def equal(self, name, expected, observed):
        self.record(name, expected, observed, observed == expected)

    def close(self, name, expected, observed, tolerance):
        self.record(name, expected, observed, abs(observed - expected) <= tolerance, tolerance)


def synthetic(writer, n, positive, random_labels=False):
    r = rng(11, 5, writer)
    train_labels = np.array([0] * (n - positive) + [1] * positive, dtype=np.int64)
    val_labels = np.repeat([0, 1], 500)
    images = []
    for labels in (train_labels, val_labels):
        x = r.uniform(0, 0.05, size=(len(labels), 28, 28)).astype(np.float32)
        x[labels == 0, :14, :] += 0.95
        x[labels == 1, 14:, :] += 0.95
        images.append(x)
    if random_labels:
        train_labels = r.permutation(np.resize([0, 1], n))
        val_labels = r.permutation(val_labels)
    return Shard(writer, images[0], train_labels, images[1], val_labels)


def run_fedavg(e):
    state = initial(1668)
    config = Config(clients=2, batch=32)
    a, b = synthetic(0, 2, 0), synthetic(1, 6, 6)
    pair = {0: a, 1: b}
    updates = serial_updates(state, pair, [0, 1], 1, config)
    weighted = aggregate(updates, {0: 2, 1: 6})
    reference = model_for(state)
    optimizer = torch.optim.SGD(reference.parameters(), lr=config.lr)
    loss = F.cross_entropy(reference(torch.tensor(np.concatenate([a.train_x, b.train_x]))),
                           torch.tensor(np.concatenate([a.train_y, b.train_y])))
    loss.backward()
    optimizer.step()
    e.close("One full-batch step versus pooled reference", 0, state_gap(weighted, reference.state_dict()), 1e-6)
    unweighted = aggregate([dict(update, count=1) for update in updates], {0: 1, 1: 1})
    gap = state_gap(unweighted, reference.state_dict())
    e.record("Equal client weighting breaks reference on unequal shards", "> 1e-4", gap, gap > 1e-4)
    scalars = [{"writer": i, "count": n, "state": {"w": torch.tensor([w])}}
               for i, (n, w) in enumerate([(1, 2.0), (3, 6.0)])]
    e.equal("Scalar example weighting", 5.0, aggregate(scalars, {0: 1, 1: 3})["w"].item())
    e.equal("Single participant returns its endpoint", 0.0,
            state_gap(aggregate([updates[0]], {0: 2}), updates[0]["state"]))
    e.equal("Reduction ignores completion order", 0.0,
            state_gap(aggregate(updates[::-1], {0: 2, 1: 6}), weighted))
    model = model_for(state).eval()
    e.equal("Output classes and zero support", [62, [0, 0]],
            [model(torch.zeros(1, 28, 28)).shape[-1],
             evaluate_client(model, replace(a, val_x=a.val_x[:5], val_y=a.val_y[:5]), "validation")["unseen"]])
    try:
        split_indices(0, 1)
    except ValueError:
        small_split_rejected = True
    else:
        small_split_rejected = False
    e.equal("Reject a writer too small to split", True, small_split_rejected)
    partial = train_client(state, synthetic(2, 33, 15), 1, replace(config, epochs=5))
    e.equal("Partial batches, repeated visits and sample weight", [10, 165, 33],
            [partial[k] for k in ("steps", "visits", "count")])
    fixture = [{"correct": 1, "examples": 1, "loss_sum": 1.0},
               {"correct": 0, "examples": 9, "loss_sum": 9.0}]
    e.equal("Example versus writer weighting", [0.1, 0.5],
            [accuracy(pool(fixture)), sum(map(accuracy, fixture)) / 2])

    for random_labels in (False, True):
        toy = {0: synthetic(0, 96, 24, random_labels), 1: synthetic(1, 96, 72, random_labels)}
        toy_config = Config(clients=2, epochs=2, lr=0.1)
        learned = state
        for round_id in range(1, 21):
            learned = aggregate(serial_updates(learned, toy, [0, 1], round_id, toy_config),
                                {0: 96, 1: 96})
        metric = evaluate(learned, toy)["validation"]
        value = accuracy(metric)
        if random_labels:
            e.record("Labels independent of inputs", "0.46–0.54", value, 0.46 <= value <= 0.54)
        else:
            e.record("Learn synthetic signal on fresh examples", "≥ 0.95", value, value >= 0.95)

    with TemporaryDirectory() as directory:
        root = Path(directory)
        manifest = {"split_sha256": "synthetic-check"}
        fit(pair, manifest, replace(config, lr=0), 10, root / "zero")
        zero = checkpoint(root / "zero/last.pt")
        e.equal("Zero learning rate holds weights and metrics for ten rounds", [0.0, True],
                [state_gap(zero["state"], state), all(
                    r["validation"] == zero["records"][0]["validation"] and
                    r["train"] == zero["records"][0]["train"] for r in zero["records"]
                )])
        fit(pair, manifest, config, 4, root / "resume", stop_after=2)
        fit(pair, manifest, config, 4, root / "resume")
        fit(pair, manifest, config, 4, root / "direct")
        resumed, direct = (checkpoint(root / p / "last.pt") for p in ("resume", "direct"))
        e.equal("Resume preserves final parameters and metric trajectory", [0.0, True],
                [state_gap(resumed["state"], direct["state"]),
                 [r["validation"] for r in resumed["records"]] ==
                 [r["validation"] for r in direct["records"]]])


def run_ray(e, shards):
    from ray_backend import RayBackend

    config = Config(clients=4)
    state_serial = state_ray = initial(config.seed)
    worst_local, worst_global, worst_loss, correct_equal = 0, 0, 0, True
    with RayBackend(2) as backend:
        overlap = backend.check_overlap([shards[0], shards[25]])
        e.record("Two warmed actors overlap on a diagnostic workload", "> 0 seconds",
                 overlap, overlap > 0)
        for round_id in range(1, 11):
            ids = selected(shards, config, round_id)
            sizes = {i: len(shards[i].train_y) for i in ids}
            serial = serial_updates(state_serial, shards, ids, round_id, config)
            parallel = backend(state_ray, shards, ids, round_id, config,
                               fail_writer=ids[0] if round_id == 2 else None,
                               delays={ids[0]: 0.2} if round_id == 1 else None)
            if round_id == 2:
                e.equal("One actor failure retried once before commit", [1, 4],
                        [sum(u["retries"] for u in parallel), len({u["writer"] for u in parallel})])
            by_id = {u["writer"]: u for u in parallel}
            for update in serial:
                actual = by_id[update["writer"]]
                gap = state_gap(update["state"], actual["state"])
                if gap > 1e-6:
                    print(f"Mismatch at round {round_id}, writer {update['writer']}: {gap}")
                worst_local = max(worst_local, gap)
            state_serial, state_ray = aggregate(serial, sizes), aggregate(parallel, sizes)
            worst_global = max(worst_global, state_gap(state_serial, state_ray))
            a, b = evaluate(state_serial, shards), evaluate(state_ray, shards)
            for part in ("train", "validation"):
                correct_equal &= a[part]["correct"] == b[part]["correct"]
                worst_loss = max(worst_loss, abs(a[part]["loss_sum"] - b[part]["loss_sum"]))
            print(f"Ray parity round {round_id}/10", flush=True)
    e.close("Ray local endpoint parity", 0, worst_local, 1e-6)
    e.close("Ray global endpoint parity", 0, worst_global, 1e-6)
    e.close("Ray summed loss parity", 0, worst_loss, 1e-5)
    e.equal("Ray correct counts equal in every round", True, correct_equal)


def run_laplace(e, shards):
    x = np.tile(np.resize([0.0, 1.0], 784).astype(np.float32), (300, 1)).reshape(-1, 28, 28)
    fingerprint = lambda a: hashlib.sha256(a.tobytes()).hexdigest()
    before = fingerprint(x)
    e.equal("Zero noise preserves input checksum", before, fingerprint(add_laplace(x, 0, 1668, 0)))
    rejected = 0
    for invalid in (-0.05, np.inf, np.nan):
        try:
            add_laplace(x, invalid, 1668, 0)
        except ValueError:
            rejected += 1
    e.equal("Reject negative and non-finite noise scales", 3, rejected)
    for b in (0.05, 0.15, 0.30, 0.60):
        noisy = add_laplace(x, b, 1668, 0)
        residual = (noisy.astype(np.float64) - x).ravel()
        prefix = f"b={b:g}"
        e.close(f"{prefix} residual mean", 0, float(residual.mean()), 5 * b * np.sqrt(2 / residual.size))
        e.close(f"{prefix} mean absolute residual", b, float(np.abs(residual).mean()), 0.03 * b)
        e.close(f"{prefix} residual variance", 2 * b * b, float(residual.var()), 0.12 * b * b)
        e.close(f"{prefix} tail fraction", float(np.exp(-2)), float(np.mean(abs(residual) > 2 * b)), 0.01)
        e.close(f"{prefix} neighboring pixel correlation", 0,
                float(np.corrcoef(residual[::2], residual[1::2])[0, 1]), 0.03)
        rows = residual.reshape(300, 784)
        e.close(f"{prefix} across-image correlation", 0,
                float(np.corrcoef(rows[::2].ravel(), rows[1::2].ravel())[0, 1]), 0.03)
        outside = float(np.mean((noisy < 0) | (noisy > 1)))
        # Noise can leave through the starting boundary or cross the full unit interval.
        expected_outside = 0.5 * (1 + np.exp(-1 / b))
        e.close(f"{prefix} out-of-range fraction on boundary pixels", expected_outside, outside, 0.015)
        e.equal(f"{prefix} reproducible after regeneration", fingerprint(noisy),
                fingerprint(add_laplace(x, b, 1668, 0)))
        e.equal(f"{prefix} independent seed and distinct examples", [False, False],
                [np.array_equal(noisy, add_laplace(x, b, 1669, 0)), np.array_equal(noisy[0], noisy[1])])
    e.equal("Clean array preserved after positive-noise runs", before, fingerprint(x))
    base = noise = initial(1668)
    config = Config(clients=10)
    zero = {i: replace(s, noisy_x=add_laplace(s.train_x, 0, config.seed, i)) for i, s in shards.items()}
    maximum, matching = 0.0, True
    for round_id in range(1, 11):
        ids = selected(shards, config, round_id)
        counts = {i: len(shards[i].train_y) for i in ids}
        base = aggregate(serial_updates(base, shards, ids, round_id, config), counts)
        noise = aggregate(serial_updates(noise, zero, ids, round_id, config), counts)
        maximum = max(maximum, state_gap(base, noise))
        matching &= evaluate(base, shards) == evaluate(noise, zero)
    e.equal("Ten-round zero-noise parameters and full metrics", [0.0, True], [maximum, matching])


def writer_transfer(shards, root, seeds, rounds):
    (clients, epochs), _ = clean_choices(root, seeds, rounds)
    evidence = []
    for seed in seeds:
        config = Config(seed, clients, epochs)
        start = initial(seed)
        local = {i: start for i in shards}
        directory = run_dir(root, config)
        global_run = read_json(directory / "history.json")["records"]
        for record in global_run[1:]:
            for i in record["selected"]:
                local[i] = train_client(local[i], shards[i], record["round"], config)["state"]
        by_writer = [evaluate_client(model_for(local[i]).eval(), shard, "validation")
                     for i, shard in shards.items()]
        evidence.append({
            "seed": seed, "run": directory.name,
            "local": {k: np.sum([r[k] for r in by_writer], axis=0).tolist() for k in ("seen", "unseen")},
            "federated": {k: global_run[-1][k] for k in ("seen", "unseen")},
            "writers": {row["writer"]: [row["correct"], row["examples"]] for row in by_writer},
        })
    save_json(root / "writer_transfer.json", evidence)


def real_split_check(e, shards, manifest):
    train_count = sum(np.bincount(s.train_y, minlength=62) for s in shards.values())
    mode = int(train_count.argmax())
    majority = sum(int((s.val_y == mode).sum()) for s in shards.values())
    unseen = sum(int((~np.isin(s.val_y, s.train_y)).sum()) for s in shards.values())
    e.equal("Canvas majority class and correct predictions", [24, 390], [mode, majority])
    e.equal("Canvas train, validation and locally unseen counts", [25418, 6407, 435],
            [manifest["train"], manifest["validation"], unseen])
    e.equal("Each original example appears in exactly one writer-local partition", True, all(
        sorted(p["train"] + p["validation"]) == list(range(len(p["train"]) + len(p["validation"])))
        for p in manifest["partitions"]
    ))


def no_test_check(e, shards, manifest, data_dir):
    config = Config(clients=4)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "train_data.npy").symlink_to((data_dir / "train_data.npy").resolve())
        isolated, isolated_manifest = development(root)
        fit(isolated, isolated_manifest, config, 1, root / "isolated")
        fit(shards, manifest, config, 1, root / "ordinary")
        a, b = (checkpoint(root / name / "last.pt") for name in ("isolated", "ordinary"))
        e.equal("Development-only file layout gives the same update and scores", [False, 0.0, True],
                [(root / "test_data.npy").exists(), state_gap(a["state"], b["state"]),
                 a["records"][-1]["validation"] == b["records"][-1]["validation"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=["fedavg", "ray", "laplace", "writer-transfer"])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args()
    cpu_setup()
    shards, manifest = development(args.data_dir)
    if args.suite == "writer-transfer":
        writer_transfer(shards, args.results, args.seed or [1668], args.rounds)
        return
    evidence = Evidence()
    if args.suite == "fedavg":
        run_fedavg(evidence)
        real_split_check(evidence, shards, manifest)
        no_test_check(evidence, shards, manifest, args.data_dir)
    elif args.suite == "ray":
        run_ray(evidence, shards)
    else:
        run_laplace(evidence, shards)
    save_json(args.results / "checks" / f"{args.suite}.json", evidence.rows)
    if not all(row["passed"] for row in evidence.rows):
        raise SystemExit("At least one validation check failed")


if __name__ == "__main__":
    main()
