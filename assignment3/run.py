"""Train and select Assignment 3 models using development data only."""
import argparse
import csv
import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import torch

from data import DATA_DIR, add_laplace, development, save_json, sha256
from fedavg import Config, aggregate, cpu_setup, initial, selected, serial_updates, state_distance
from metrics import accuracy, evaluate

SCALES = (0.0, 0.05, 0.15, 0.30, 0.60)
GRID = [(clients, epochs) for clients in (4, 10) for epochs in (1, 5)]


def run_dir(root, config):
    return root / f"s{config.seed}_{config.backend}_m{config.clients}_e{config.epochs}_b{config.scale:g}"


def read_json(path):
    return json.loads(path.read_text())


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def configuration(config, rounds, split):
    return {"config": asdict(config), "rounds": rounds, "split_sha256": split["split_sha256"]}


def execute_round(state, shards, config, round_id, dispatch, previous):
    ids = selected(shards, config, round_id)
    expected = {i: len(shards[i].train_y) for i in ids}
    started = monotonic()
    updates = dispatch(state, shards, ids, round_id, config)
    next_state = aggregate(updates, expected)
    round_end = monotonic()
    metrics = evaluate(next_state, shards)
    metrics.update(
        round=round_id, selected=ids, update_seconds=round_end - started,
        eval_seconds=monotonic() - round_end, steps=sum(u["steps"] for u in updates),
        visits=sum(u["visits"] for u in updates),
    )
    if round_id <= 10:
        digest = hashlib.sha256()
        for tensor in state.values():
            digest.update(tensor.contiguous().numpy().tobytes())
        metrics["trace"] = {
            "starting_weights_sha256": digest.hexdigest(),
            "validation_before": previous["validation"],
            "validation_after": metrics["validation"],
            "global_update_norm": state_distance(state, next_state),
            "clients": [
                {**{k: u[k] for k in ("writer", "count", "steps", "visits")},
                 "weight": u["count"] / sum(expected.values()),
                 "delta_norm": state_distance(state, u["state"]),
                 **{k: u[k] - started for k in ("dispatch", "fit_start", "fit_end", "collect")}}
                for u in updates
            ],
        }
    return next_state, metrics


def fit(shards, split, config, rounds, output, stop_after=None, slots=4):
    if (config.backend not in {"serial", "ray"} or rounds < 1 or config.epochs < 1 or config.batch < 1
            or not 0 <= config.lr < float("inf") or config.seed < 0):
        raise ValueError("Invalid training configuration")
    if config.backend == "ray" and config.clients != 4:
        raise ValueError("The Ray experiment requires four sampled writers")
    if config.clients > 10:
        raise ValueError("The assignment limits participation to 10% of writers")
    for shard in shards.values():
        shard.noisy_x = add_laplace(shard.train_x, config.scale, config.seed, shard.writer)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "last.pt"
    spec = configuration(config, rounds, split)
    stop = rounds if stop_after is None else min(rounds, stop_after)
    if path.exists():
        saved = checkpoint(path)
        if saved["spec"] != spec:
            raise ValueError(f"Config or split differs from existing checkpoint in {output}")
        state, records = saved["state"], saved["records"]
        environment = saved["environment"]
    else:
        state = initial(config.seed)
        records = [dict(evaluate(state, shards), round=0)]
        environment = {"host": platform.node(), "platform": platform.platform(),
                       "python": platform.python_version(), "numpy": np.__version__,
                       "torch": str(torch.__version__)}
    if len(records) <= stop:
        backend = nullcontext(serial_updates)
        if config.backend == "ray":
            from ray_backend import RayBackend, ray
            environment.update(ray=ray.__version__, ray_slots=slots)
            backend = RayBackend(slots)
        with backend as dispatch:
            for round_id in range(len(records), stop + 1):
                state, metrics = execute_round(state, shards, config, round_id, dispatch, records[-1])
                records.append(metrics)
                save_checkpoint(path, {"spec": spec, "state": state, "records": records,
                                       "environment": environment})
                if round_id == 1 or round_id % 10 == 0 or round_id == stop:
                    print(f"{output.name} round {round_id}: val {accuracy(metrics['validation']):.2%}",
                          flush=True)
    save_json(output / "history.json", {"spec": spec, "records": records, "environment": environment})
    csv_file(output / "rounds.csv", [
        {"seed": config.seed, "run": output.name, "round": row["round"], "split": part, **row[part]}
        for row in records for part in ("train", "validation")
    ])
    return records


def clean_choices(root, seeds, rounds):
    scores = {}
    for clients, epochs in GRID:
        endpoints = [
            get_endpoint(root, Config(seed=seed, clients=clients, epochs=epochs), rounds)
            for seed in seeds
        ]
        scores[clients, epochs] = sum(accuracy(r["validation"]) for r in endpoints) / len(seeds)
    rank = lambda pair: (-scores[pair], pair[1], pair[0])
    return min(scores, key=rank), {n: min((p for p in scores if p[0] == n), key=rank)[1] for n in (4, 10)}


def get_endpoint(root, config, rounds):
    history = read_json(run_dir(root, config) / "history.json")
    if history["records"][-1]["round"] != rounds:
        raise ValueError(f"Incomplete run for {config}")
    return history["records"][-1]


def freeze(root, seeds, rounds, expected_split):
    winner, epochs = clean_choices(root, seeds, rounds)
    targets, validation_by_scale = [], {}
    for seed in seeds:
        for role, config in [
            ("clean", Config(seed, *winner)), ("ray", Config(seed, 4, epochs[4], backend="ray")),
            *(("noise", Config(seed, 10, epochs[10], scale=b)) for b in SCALES),
        ]:
            directory = run_dir(root, config)
            file = directory / "last.pt"
            saved = checkpoint(file)
            expected = configuration(config, rounds, expected_split)
            if saved["spec"] != expected or saved["records"][-1]["round"] != rounds:
                raise ValueError(f"Checkpoint does not match frozen configuration: {file}")
            validation_accuracy = accuracy(saved["records"][-1]["validation"])
            targets.append({"role": role, "spec": expected, "file": str(file.relative_to(root)),
                            "sha256": sha256(file), "validation_accuracy": validation_accuracy})
            if role == "noise":
                validation_by_scale.setdefault(config.scale, []).append(validation_accuracy)
    means = {b: sum(scores) / len(scores) for b, scores in validation_by_scale.items()}
    qualified = [b for b in means if b > 0 and means[b] >= means[0] - 0.02]
    save_json(root / "frozen.json", {
        "seeds": seeds, "rounds": rounds, "targets": targets, "clean_winner": list(winner),
        "selected_epochs": epochs, "validation_by_scale": means, "utility_tolerance": 0.02,
        "recommended_scale": max(qualified, default=None),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["clean-grid", "ray-four", "noise-grid", "single"], default="single")
    parser.add_argument("--freeze-selection", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--scale", type=float, default=0.0)
    parser.add_argument("--backend", choices=["serial", "ray"], default="serial")
    args = parser.parse_args()
    seeds = args.seed or [1668]
    if len(set(seeds)) != len(seeds):
        parser.error("Repeat --seed only for distinct seeds")
    if args.study != "single" and (args.lr != 0.05 or args.batch != 32 or args.out):
        parser.error("The study matrix uses fixed defaults. Use --study single for overrides.")
    if args.out and len(seeds) != 1:
        parser.error("--out accepts one seed")
    cpu_setup()
    shards, manifest = development(args.data_dir)
    save_json(args.results / "split.json", manifest)
    if args.freeze_selection:
        freeze(args.results, seeds, args.rounds, manifest)
        return
    if args.study == "clean-grid":
        configs = [Config(seed, m, e) for seed in seeds for m, e in GRID]
    elif args.study in {"ray-four", "noise-grid"}:
        _, epochs = clean_choices(args.results, seeds, args.rounds)
        if args.study == "ray-four":
            configs = [Config(seed, 4, epochs[4], backend="ray") for seed in seeds]
        else:
            configs = [Config(seed, 10, epochs[10], scale=b) for seed in seeds for b in SCALES[1:]]
    else:
        configs = [Config(seed, args.clients, args.epochs, args.batch, args.lr, args.scale, args.backend)
                   for seed in seeds]
    for config in configs:
        fit(shards, manifest, config, args.rounds, args.out or run_dir(args.results, config),
            stop_after=args.stop_after, slots=args.slots)


if __name__ == "__main__":
    main()
