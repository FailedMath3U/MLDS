"""Build assignment figures locally from the numeric Deepdish outputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = ("#1b6e8a", "#ad5927", "#74569b", "#34794e", "#a73856")
WRITERS = (0, 25, 49, 67, 99)


def read(path):
    return json.loads(path.read_text())


def ratio(pair):
    return 100 * pair[0] / pair[1] if pair[1] else np.nan


def test_rows(root):
    with (root / "test.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def histories(root, seeds, clients, epochs, scale=0, backend="serial"):
    return [
        read(root / f"s{seed}_{backend}_m{clients}_e{epochs}_b{scale:g}" / "history.json")["records"]
        for seed in seeds
    ]


def trajectory(runs, measure):
    return np.mean([[measure(row) for row in run] for run in runs], axis=0)


def line(ax, runs, measure, label, color, style="-"):
    values = trajectory(runs, measure)
    ax.plot(range(len(values)), values, style, color=color, label=label, lw=1.55)
    ax.set_xlabel("Communication round")
    ax.grid(alpha=0.2)
    ax.set_xlim(0, len(values) - 1)


def metric_curve(part, which):
    def measure(record):
        row = record[part]
        factor, num = (100, "correct") if which == "accuracy" else (1, "loss_sum")
        return row[num] * factor / row["examples"]
    return measure


def distributions(root):
    split = read(root / "split.json")
    counts = np.asarray(split["counts"])
    full_counts = counts.sum(axis=0) + read(root / "test_counts.json")["classes"]
    ids = np.arange(62)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), layout="constrained",
                             height_ratios=[1.3, 1], sharex=True)
    axes[0].bar(ids, full_counts, label="All inputs, including held-out test", color="#c8dbe3")
    axes[0].bar(ids, counts.sum(axis=0), label="Development pool before split", color=PALETTE[0])
    axes[0].set_ylabel("Images")
    axes[0].legend(frameon=False)
    samples = counts[list(WRITERS)].sum(axis=1)
    heat = axes[1].imshow(100 * counts[list(WRITERS)] / samples[:, None], aspect="auto", cmap="Blues",
                          extent=(-0.5, 61.5, len(WRITERS) - 0.5, -0.5), vmin=0)
    axes[1].set_yticks(range(len(WRITERS)), [f"Writer {i} (n={n})" for i, n in zip(WRITERS, samples)])
    axes[1].set_xticks([*range(0, 61, 5), 61])
    axes[1].set_xlabel("Class ID")
    fig.colorbar(heat, ax=axes, location="right", shrink=0.68, label="% of writer images")
    return fig


def train_panels(series):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.9), layout="constrained")
    for row, part in enumerate(("train", "validation")):
        for col, which in enumerate(("accuracy", "loss")):
            ax = axes[row, col]
            for j, (label, runs) in enumerate(series):
                line(ax, runs, metric_curve(part, which), label, PALETTE[j])
            ax.set_ylabel("Accuracy (%)" if which == "accuracy" else "Mean cross-entropy")
            ax.set_title("Training" if part == "train" else "Validation")
    axes[0, 0].legend(frameon=False, fontsize=8)
    return fig


def transfer(root, winner):
    local = read(root / "writer_transfer.json")
    fig, ax = plt.subplots(figsize=(9.6, 4.2), layout="constrained")
    for j, group in enumerate(("seen", "unseen")):
        n = winner[0][0][group][1]
        line(ax, winner, lambda r: ratio(r[group]), f"Locally {group} label (n={n:,})", PALETTE[j])
        percentage = np.mean([ratio(row["local"][group]) for row in local])
        ax.scatter(len(winner[0]) - 1, percentage, marker="D", color=PALETTE[j], zorder=3)
    ax.scatter([], [], marker="D", color="#444444", label="Matched isolated models at final round")
    ax.set_ylabel("Clean validation accuracy (%)")
    ax.legend(frameon=False, loc="best")
    return fig


def peak_overlap(clients):
    return max(sum(q["fit_start"] <= p["fit_start"] < q["fit_end"] for q in clients) for p in clients)


def timeline(serial, parallel):
    rounds = (1, min(len(serial) - 1, 10))
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.5), layout="constrained")
    for row, round_id in enumerate(rounds):
        order = serial[round_id]["selected"]
        for ax, records, backend in zip(axes[row], (serial, parallel), ("Serial", "Ray")):
            clients = records[round_id]["trace"]["clients"]
            for client in clients:
                lane = order.index(client["writer"])
                a, b, c, d = (client[k] for k in ("dispatch", "fit_start", "fit_end", "collect"))
                ax.hlines(lane, a, d, color="#b6bbc1", linewidth=2)
                ax.hlines(lane, b, c, color=PALETTE[lane], linewidth=6)
            ax.set_yticks(range(4), [f"Writer {i}" for i in order])
            ax.invert_yaxis()
            ax.set_title(f"{backend} · round {round_id} · peak fits {peak_overlap(clients)}")
            ax.set_xlabel("Seconds since dispatch started (independent panel scales)")
            ax.grid(axis="x", alpha=0.2)
    return fig


def noise_figures(noise, tests, train_counts):
    scales = list(noise)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for j, b in enumerate(scales):
        for ax, part in zip(axes, ("train", "validation")):
            line(ax, noise[b], metric_curve(part, "accuracy"), f"b = {b:g}", PALETTE[j])
    axes[0].set_title("Training inputs at each scale", loc="left")
    axes[1].set_title("Clean validation inputs", loc="left")
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].legend(frameon=False, fontsize=8)

    endpoints, ax = plt.subplots(figsize=(9.6, 4.1), layout="constrained")
    train = [np.mean([metric_curve("train", "accuracy")(run[-1]) for run in noise[b]]) for b in scales]
    clean_test = [np.mean([100 * float(r["accuracy"]) for r in tests
                           if r["role"] == "noise" and float(r["scale"]) == b]) for b in scales]
    ax.plot(scales, train, "o-", label="Training at each scale", color=PALETTE[0])
    ax.plot(scales, clean_test, "s-", label="Clean held-out test", color=PALETTE[1])
    ax.set(xlabel="Laplace scale b (normalized pixel units)", ylabel="Final accuracy (%)", xticks=scales)
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)

    by_rank, ax = plt.subplots(figsize=(9.6, 4.1), layout="constrained")
    groups = np.array_split(np.argsort(train_counts, kind="stable"), 4)
    support = np.asarray(noise[0][0][-1]["class_total"])
    offset = 0
    for j, ids in enumerate(groups):
        present = ids[support[ids] > 0]
        def recall(runs):
            return 100 * np.mean([np.mean(np.asarray(run[-1]["class_correct"])[present] / support[present])
                                  for run in runs])
        baseline = recall(noise[0])
        ax.plot(scales, [recall(noise[b]) - baseline for b in scales], "o-", color=PALETTE[j],
                label=f"Rank {offset + 1}–{offset + ids.size} (n={support[ids].sum():,})")
        offset += ids.size
    ax.axhline(0, color="gray", lw=1)
    ax.set(xlabel="Laplace scale b (normalized pixel units)",
           ylabel="Macro recall change (percentage points)", xticks=scales)
    ax.legend(title="Classes ranked by training frequency (low to high)", frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    return fig, endpoints, by_rank


def figures(root):
    frozen = read(root / "frozen.json")
    seeds = frozen["seeds"]
    grid = {(m, e): histories(root, seeds, m, e) for m in (4, 10) for e in (1, 5)}
    ray_epochs = frozen["selected_epochs"]["4"]
    ray = histories(root, seeds, 4, ray_epochs, backend="ray")
    matched = grid[4, ray_epochs]
    noise = {float(b): histories(root, seeds, 10, frozen["selected_epochs"]["10"], float(b))
             for b in sorted(frozen["validation_by_scale"], key=float)}
    by_writer = np.asarray(read(root / "split.json")["counts"])
    train_counts = by_writer.sum(axis=0) - np.asarray(noise[0][0][-1]["class_total"])
    yield "distribution", distributions(root)
    yield "clean_curves", train_panels([(f"C={m}%, E={e}", runs) for (m, e), runs in grid.items()])
    yield "writer_transfer", transfer(root, grid[tuple(frozen["clean_winner"])])
    yield "ray_curves", train_panels([("Ray", ray), ("Serial, matched", matched)])
    yield "ray_timeline", timeline(matched[0], ray[0])
    yield from zip(("noise_curves", "noise_endpoints", "noise_class_rank"),
                   noise_figures(noise, test_rows(root), train_counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures(args.results):
        fig.savefig(args.out / f"{name}.pdf")
        fig.savefig(args.out / f"{name}.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
