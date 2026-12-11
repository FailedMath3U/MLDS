"""Generate publication-quality report figures from numeric MLP or CNN AutoML results."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ACT_COLORS = {"RELU": "#1b6e8a", "tanh": "#2d7d46", "sigmoid": "#b85a27"}
ACT_MARKERS = {"RELU": "o", "tanh": "s", "sigmoid": "^"}


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def plot_data_overview(results_dir: Path) -> plt.Figure:
    split = read_json(results_dir / "split.json")
    test_sum = read_json(results_dir / "test_summary.json")
    digits = np.arange(10)
    tr_c = np.array(split["train_class_counts"])
    va_c = np.array(split["val_class_counts"])
    te_c = np.array(test_sum["test_class_counts"])

    fig, ax = plt.subplots(figsize=(8.6, 3.8), layout="constrained")
    w = 0.26
    ax.bar(digits - w, tr_c, width=w, color="#1b6e8a", label=f"Train 80% (n={tr_c.sum():,})")
    ax.bar(digits, va_c, width=w, color="#5ca4bd", label=f"Validation 20% (n={va_c.sum():,})")
    ax.bar(digits + w, te_c, width=w, color="#b85a27", label=f"Held-out Test (n={te_c.sum():,})")
    ax.set_xticks(digits, [str(d) for d in digits])
    ax.set_ylim(0, max(tr_c) * 1.18)
    ax.set_xlabel("Digit Class (0–9)")
    ax.set_ylabel("Number of 28×28 Images")
    ax.set_title("Federated EMNIST Digits Class Distribution Across Stratified Splits and Test Set")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    return fig


def plot_ga_fitness(results_dir: Path) -> plt.Figure:
    ga = read_json(results_dir / "ga_history.json")
    hist = ga["history"]
    gens = [h["generation"] for h in hist]
    means = [h["mean_fitness"] for h in hist]
    maxs = [h["max_fitness"] for h in hist]
    mins = [h["min_fitness"] for h in hist]
    sel = ga["selected"]

    fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
    ax.fill_between(gens, mins, maxs, color="#d7e8ef", alpha=0.65, label="Population min–max range")
    ax.plot(gens, means, "o--", color="#4e79a7", lw=1.8, ms=4.5, label="Population average fitness")
    ax.plot(gens, maxs, "s-", color="#1b6e8a", lw=2.2, ms=5.5, label="Population highest fitness")

    if (results_dir / "multiseed.json").exists():
        ms = read_json(results_dir / "multiseed.json")
        curves = [r["ga"]["gen_max_trajectory"] for r in ms["runs"] if len(r["ga"]["gen_max_trajectory"]) == len(gens)]
        if len(curves) > 1:
            ax.plot(gens, np.mean(curves, axis=0), ":", color="#2d7d46", lw=1.7, label=f"Multi-seed mean max (n={len(curves)})")

    y_min = min(mins)
    y_max = max(maxs)
    span = max(0.01, y_max - y_min)
    ax.set_ylim(max(0.0, y_min - 0.12 * span), min(1.005, y_max + 0.08 * span))

    note = f"Final best (gen {gens[-1]}): B={sel['batch_size']}, {sel['activation']}\nval F1 = {sel['val_f1']:.4f}"
    if ga.get("final_gen_regressed") and ga.get("global_best"):
        gb = ga["global_best"]
        note += f"\n(Peak gen {gb['born_gen']}: B={gb['batch_size']}, {gb['activation']} = {gb['val_f1']:.4f})"
    ax.annotate(
        note,
        xy=(gens[-1], maxs[-1]),
        xytext=(max(gens[0], gens[-1] - 5.2), y_min + 0.30 * span),
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.1},
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#ffffff", "ec": "#999999", "alpha": 0.95},
    )
    ax.set_xticks(gens)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Validation Macro-Averaged F1")
    ax.set_title("Genetic Algorithm Fitness Progression Across Generations")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower left", fontsize=8.3)
    return fig


def plot_retrain_curve(results_dir: Path, method: str) -> plt.Figure:
    retrain = read_json(results_dir / f"{method}_retrain.json")
    test_sum = read_json(results_dir / "test_summary.json")
    test_row = next(m for m in test_sum["models"] if m["method"] == method)

    f1s = retrain["train_f1_history"]
    losses = retrain["train_loss_history"]
    epochs = list(range(1, len(f1s) + 1))
    sel = retrain["selected"]

    fig, ax1 = plt.subplots(figsize=(8.4, 3.7), layout="constrained")
    color_f1 = "#1b6e8a" if method == "ga" else "#2d7d46"
    ms = 3.0 if len(epochs) > 40 else 3.8
    ax1.plot(epochs, f1s, "o-", color=color_f1, lw=1.9, ms=ms, label="Full-dev Training Macro-F1")
    ax1.axhline(
        test_row["test"]["macro_f1"],
        color="#b85a27",
        ls="--",
        lw=1.7,
        label=f"Held-out Test Macro-F1 = {test_row['test']['macro_f1']:.4f}",
    )
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Macro-Averaged F1 Score", color=color_f1)
    ax1.tick_params(axis="y", labelcolor=color_f1)
    ax1.set_xlim(1, len(epochs))
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(epochs, losses, ":", color="#666666", lw=1.6, label="Training Cross-Entropy Loss")
    ax2.set_ylabel("Mean Cross-Entropy Loss", color="#555555")
    ax2.tick_params(axis="y", labelcolor="#555555")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="center right")
    title_prefix = "Genetic Algorithm" if method == "ga" else "Bayesian Optimization"
    ax1.set_title(
        f"{title_prefix} Selected Model Retraining (B={sel['batch_size']}, {sel['activation']}, {len(epochs)} epochs)"
    )
    return fig


def plot_bo_convergence(results_dir: Path) -> plt.Figure:
    bo = read_json(results_dir / "bo_history.json")
    iters = bo["iterations"]
    xs = [r["iter"] for r in iters]
    ys = [r["target"] for r in iters]
    bests = [r["best_so_far"] for r in iters]
    init_n = bo["config"]["init_points"]
    sel = bo["selected"]

    fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
    ax.axvline(init_n + 0.5, color="#888888", ls="--", lw=1.2, label="Init -> GP-UCB boundary")
    ax.step(xs, bests, where="post", color="#222222", lw=2.0, label="Best-so-far validation F1")
    for act in ("RELU", "tanh", "sigmoid"):
        sub = [r for r in iters if r["activation"] == act]
        if sub:
            ax.scatter(
                [r["iter"] for r in sub],
                [r["target"] for r in sub],
                color=ACT_COLORS[act],
                marker=ACT_MARKERS[act],
                s=46,
                zorder=4,
                label=f"{act} trials (n={len(sub)})",
            )
    y_min, y_max = min(ys), max(ys)
    span = max(0.01, y_max - y_min)
    ax.set_ylim(max(0.0, y_min - 0.34 * span), min(1.005, y_max + 0.10 * span))
    ax.annotate(
        f"Best iter {sel['best_iter']}: B={sel['batch_size']}, {sel['activation']}\nval F1 = {sel['val_f1']:.4f}",
        xy=(sel["best_iter"], sel["val_f1"]),
        xytext=(min(len(xs) - 9, max(12, sel["best_iter"] - 2)), y_min + 0.25 * span),
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.1},
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#ffffff", "ec": "#999999", "alpha": 0.95},
    )
    ax.set_xlabel("Bayesian Optimization Evaluation Index")
    ax.set_ylabel("Validation Macro-Averaged F1")
    ax.set_title("Bayesian Optimization Search Progress Across Activations and Iterations")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=8.1)
    return fig


def plot_nonstandard_ga_lineage(results_dir: Path) -> plt.Figure:
    """Non-standard plot 1: GA Population Genealogy, Age-Turnover & Genotype Matrix."""
    ga = read_json(results_dir / "ga_history.json")
    hist = ga["history"]
    gens = len(hist)
    pop_n = len(hist[0]["population"])

    coords: dict[tuple[int, int], tuple[int, int]] = {}
    fig, ax = plt.subplots(figsize=(9.2, max(4.3, 0.32 * pop_n + 0.9)), layout="constrained")

    for g, snap in enumerate(hist):
        ordered = sorted(snap["population"], key=lambda ind: (-ind["fitness"], ind["age"], ind["uid"]))
        for slot, ind in enumerate(ordered):
            coords[(g, ind["uid"])] = (g, slot)
            color = ACT_COLORS[ind["activation"]]
            alpha = 0.92 if ind["age"] == 0 else 0.48
            edge = "#111111" if ind["age"] == 0 else "#555555"
            lw = 1.4 if ind["age"] == 0 else 0.8
            rect = plt.Rectangle((g - 0.42, slot - 0.40), 0.84, 0.80, fc=color, alpha=alpha, ec=edge, lw=lw)
            ax.add_patch(rect)
            tag = f"{ind['batch_size']}\na{ind['age']}{'*' if ind.get('repaired_act') else ''}"
            ax.text(
                g,
                slot,
                tag,
                ha="center",
                va="center",
                fontsize=6.5,
                color="#ffffff" if alpha > 0.7 else "#111111",
                fontweight="bold" if slot == 0 else "normal",
            )

    for g in range(1, gens):
        snap = hist[g]
        best_uid = snap["best"]["uid"]
        best_ind = next(ind for ind in snap["population"] if ind["uid"] == best_uid)
        if best_ind["parents"] is not None and (g, best_uid) in coords:
            gx, gy = coords[(g, best_uid)]
            for p_uid in best_ind["parents"]:
                if (g - 1, p_uid) in coords:
                    px, py = coords[(g - 1, p_uid)]
                    ax.plot([px + 0.42, gx - 0.42], [py, gy], color="#111111", lw=1.0, alpha=0.65, zorder=5)

    ax.set_xlim(-0.6, gens - 0.4)
    ax.set_ylim(pop_n - 0.45, -0.55)
    ax.set_xticks(range(gens), [str(g) for g in range(gens)])
    ax.set_yticks(range(pop_n), [f"Rank {r + 1}" for r in range(pop_n)])
    ax.set_xlabel("Generation (cell shows Batch Size B and Age; * = repaired 2-bit '11')")
    ax.set_ylabel("Population Slot Sorted by Fitness")
    ax.set_title("Non-Standard Plot: GA Age-Turnover Genealogy, Genotype Shifts, and Winning Lineage")

    legend_handles = [
        Patch(facecolor=ACT_COLORS["RELU"], edgecolor="#111", label="RELU (bold = age 0)"),
        Patch(facecolor=ACT_COLORS["tanh"], edgecolor="#111", label="tanh (bold = age 0)"),
        Patch(facecolor=ACT_COLORS["sigmoid"], edgecolor="#111", label="sigmoid (bold = age 0)"),
        Patch(facecolor="#888888", alpha=0.48, edgecolor="#555", label="Faded = age >= 1 survivor (oldest evicted)"),
    ]
    ax.legend(handles=legend_handles, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.3)
    return fig


def _matern52_slice(x_obs: np.ndarray, y_obs: np.ndarray, x_grid: np.ndarray, length_scale: float = 1.0, alpha: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form normalized Matérn-5/2 GP posterior on a 1D slice (zero external deps)."""
    y_mean = float(np.mean(y_obs))
    y_std = max(float(np.std(y_obs)), 1e-4)
    y_norm = (y_obs - y_mean) / y_std

    def matern52(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        r = np.abs(a[:, None] - b[None, :]) * np.sqrt(5.0) / float(length_scale)
        return (1.0 + r + (r ** 2) / 3.0) * np.exp(-r)

    k_xx = matern52(x_obs, x_obs) + float(alpha) * np.eye(len(x_obs))
    l_chol = np.linalg.cholesky(k_xx)
    alpha_vec = np.linalg.solve(l_chol.T, np.linalg.solve(l_chol, y_norm))
    k_gx = matern52(x_grid, x_obs)
    v = np.linalg.solve(l_chol, k_gx.T)
    mu = y_mean + y_std * (k_gx @ alpha_vec)
    var = np.maximum(0.0, 1.0 - np.sum(v ** 2, axis=0))
    return mu, y_std * np.sqrt(var)


def _place_nonoverlapping_labels(
    ax: plt.Axes,
    pts: list[dict],
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
) -> None:
    """Place scatter iteration labels using normalized-coordinate collision avoidance."""
    if not pts:
        return
    ordered = sorted(pts, key=lambda r: (np.log2(max(float(r["batch_size"]), 1.0)), float(r["target"]), int(r["iter"])))
    x_span = max(x_hi - x_lo, 1e-6)
    y_span = max(y_hi - y_lo, 1e-6)

    def to_uv(b_val: float, y_val: float) -> tuple[float, float]:
        return (np.log2(b_val) - x_lo) / x_span, (y_val - y_lo) / y_span

    dot_uv = [to_uv(float(r["batch_size"]), float(r["target"])) for r in ordered]
    placed_uv: list[tuple[float, float]] = []
    # (dx_pt, dy_pt) offset candidates ordered from tightest to farthest stagger.
    candidates = [
        (0, 8), (0, -11), (10, 8), (-12, 8), (10, -11), (-12, -11),
        (0, 16), (0, -19), (14, 15), (-16, 15), (14, -18), (-16, -18),
        (0, 24), (19, 23), (-21, 23), (0, -26), (19, -25), (-21, -25),
    ]
    # Approximate normalized size per point in a ~2.8 x 2.6 in subplot.
    pt_to_u, pt_to_v = 1.0 / 200.0, 1.0 / 185.0

    for r in ordered:
        b_val = float(r["batch_size"])
        y_val = float(r["target"])
        u0, v0 = to_uv(b_val, y_val)

        best_cand = candidates[0]
        best_score = float("inf")
        for dx, dy in candidates:
            u = u0 + dx * pt_to_u
            v = v0 + dy * pt_to_v
            penalty = 0.002 * (dx * dx + dy * dy) ** 0.5
            # Boundary keep-out
            if u < 0.04 or u > 0.96:
                penalty += 120.0
            if v < 0.04 or v > 0.96:
                penalty += 120.0
            # Avoid overlapping already-placed labels
            for pu, pv in placed_uv:
                du = abs(u - pu) / 0.115
                dv = abs(v - pv) / 0.075
                dist = max(du, dv)
                if dist < 1.0:
                    penalty += 80.0 * (1.0 - dist) ** 2 + 12.0
            # Avoid overlapping other dots
            for xu, yv in dot_uv:
                du = abs(u - xu) / 0.065
                dv = abs(v - yv) / 0.050
                if max(du, dv) < 1.0:
                    penalty += 25.0
            if penalty < best_score:
                best_score = penalty
                best_cand = (dx, dy)

        dx, dy = best_cand
        placed_uv.append((u0 + dx * pt_to_u, v0 + dy * pt_to_v))
        arrow = {"arrowstyle": "-", "color": "#777777", "lw": 0.65, "shrinkA": 0, "shrinkB": 2.5} if (dx * dx + dy * dy) > 144 else None
        ax.annotate(
            str(r["iter"]),
            (b_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=6.8,
            arrowprops=arrow,
            zorder=6,
        )


def plot_nonstandard_bo_gp_slices(results_dir: Path) -> plt.Figure:
    """Non-standard plot 2: Per-activation 1D Matérn-5/2 GP slices (+/- 2*std) vs 4D collapsed GP."""
    bo = read_json(results_dir / "bo_history.json")
    slices = bo["gp_slices"]
    iters = bo["iterations"]
    enc = bo["config"].get("encoding", "per_act_1d")
    batch_key = "log2_batch" if bo["config"].get("scale", "log2") == "log2" else "batch_size"

    onehot_path = results_dir / "bo_onehot_4d" / "bo_history.json"
    bo_4d = read_json(onehot_path) if onehot_path.exists() else None

    all_y = [float(r["target"]) for r in iters]
    y_min = min(all_y)
    y_max = max(all_y)
    span = max(0.02, y_max - y_min)
    y_lo = max(0.0, y_min - 0.14 * span)
    y_hi = min(1.06, y_max + 0.18 * span)

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.85), sharey=True, layout="constrained")
    for ax, act in zip(axes, ("RELU", "tanh", "sigmoid")):
        sl = slices[act]
        bs = np.array(sl["batch_values"])
        mu_raw = np.array(sl["mean"])
        sd_raw = np.array(sl["std"])
        c = ACT_COLORS[act]
        pts = [r for r in iters if r["activation"] == act]

        if enc == "onehot" and len(pts) >= 2 and np.std(mu_raw) < 1e-4:
            x_grid = np.log2(bs)
            x_obs = np.array([float(r.get(batch_key, np.log2(r["batch_size"]))) for r in pts])
            y_obs = np.array([float(r["target"]) for r in pts])
            mu, sd = _matern52_slice(x_obs, y_obs, x_grid, length_scale=1.0, alpha=0.02)
            ax.plot(bs, mu_raw, "--", color="#555555", lw=1.2, alpha=0.8, label="4D 1-Hot GP ($\\ell=10^{-5}$ collapse)")
        else:
            mu, sd = mu_raw, sd_raw
            if bo_4d is not None and act in bo_4d.get("gp_slices", {}):
                s4 = bo_4d["gp_slices"][act]
                ls4 = bo_4d.get("gp_length_scale")
                if isinstance(ls4, (int, float)):
                    ls_tag = f"$\\ell={ls4:.2f}$" if ls4 >= 0.01 else f"$\\ell={ls4:.1e}$"
                else:
                    ls_tag = "collapsed"
                ax.plot(
                    np.array(s4["batch_values"]),
                    np.array(s4["mean"]),
                    "--",
                    color="#555555",
                    lw=1.2,
                    alpha=0.82,
                    label=f"4D 1-Hot GP baseline ({ls_tag})",
                )

        ax.fill_between(bs, np.clip(mu - 2 * sd, -0.05, 1.04), np.clip(mu + 2 * sd, -0.05, 1.04), color=c, alpha=0.18, label="1D Matérn-5/2 $\\mu \\pm 2\\sigma$")
        ax.plot(bs, mu, color=c, lw=2.0, label="1D GP posterior mean")

        if pts:
            ax.scatter([r["batch_size"] for r in pts], [r["target"] for r in pts], color="#111111", s=26, zorder=5)
            _place_nonoverlapping_labels(ax, pts, 4.0, 10.0, y_lo, y_hi)

        ls_1d = sl.get("length_scale")
        ls_title = f", $\\ell$={ls_1d:.2f}" if isinstance(ls_1d, (int, float)) else ""
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 64, 256, 1024], ["16", "64", "256", "1024"])
        ax.set_xlabel("Mini-batch size $B$ (log2 scale)")
        ax.set_title(f"{act} (n={len(pts)}{ls_title})")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Validation Macro-F1")
    axes[0].set_ylim(y_lo, y_hi)
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.4)
    fig.suptitle("Non-Standard Plot: 3x1D Per-Activation Matérn-5/2 Slices vs. 4D 1-Hot GP Baseline")
    return fig


def plot_validation_diagnostics(results_dir: Path) -> plt.Figure:
    """Multi-panel plot summarizing planted-optimum recovery, budget shift, and multi-seed comparison."""
    val = read_json(results_dir / "validation_summary.json")
    details = val["details"]
    bo_rec = details["bo"]
    ml = details["ml"]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), layout="constrained")

    ax = axes[0]
    labels = ["Landscape A\n(tanh)", "Landscape B\n(sigmoid)"]
    targets = [bo_rec["Landscape_A"]["target"]["B"], bo_rec["Landscape_B_flipped"]["target"]["B"]]
    ga_b = [bo_rec["Landscape_A"]["ga"]["batch_size"], bo_rec["Landscape_B_flipped"]["ga"]["batch_size"]]
    bo_b = [bo_rec["Landscape_A"]["bo"]["batch_size"], bo_rec["Landscape_B_flipped"]["bo"]["batch_size"]]
    x = np.arange(len(labels))
    w = 0.24
    ax.bar(x - w, targets, width=w, color="#444444", label="Planted True $B^*$")
    ax.bar(x, ga_b, width=w, color="#1b6e8a", label="GA Recovered")
    ax.bar(x + w, bo_b, width=w, color="#2d7d46", label="BO Recovered")
    ax.set_yscale("log", base=2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Batch Size $B$ (log2)")
    ax.set_title("Planted-Optimum Recovery")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5)

    ax = axes[1]
    bs = sorted(int(k) for k in ml["short_budget_curve"].keys())
    short_vals = [ml["short_budget_curve"][str(b)] for b in bs]
    long_vals = [ml["long_budget_curve"][str(b)] for b in bs]
    ax.plot(bs, short_vals, "o--", color="#b85a27", lw=1.8, label="Short budget (3 epochs)")
    ax.plot(bs, long_vals, "s-", color="#1b6e8a", lw=2.0, label="Converged budget")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs, [str(b) for b in bs])
    ax.set_xlabel("Mini-batch size $B$")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Epoch-Budget Shift Check")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5)

    ax = axes[2]
    if (results_dir / "multiseed.json").exists():
        ms = read_json(results_dir / "multiseed.json")
        names = ["GA Last", "GA Peak", "BO (3x1D)", "Random"]
        colors = ["#4e79a7", "#1b6e8a", "#2d7d46", "#888888"]
        series = [
            [r["ga"]["selected"]["val_f1"] for r in ms["runs"]],
            [r["ga"]["global_best"]["val_f1"] for r in ms["runs"]],
            [r["bo"]["selected"]["val_f1"] for r in ms["runs"]],
            [r["random"]["selected"].get("val_f1", r["random"]["selected"].get("target")) for r in ms["runs"]],
        ]
        means = [float(np.mean(vals)) for vals in series]
        ddof = 1 if len(ms["runs"]) > 1 else 0
        stds = [float(np.std(vals, ddof=ddof)) for vals in series]
        lo = min(m - s for m, s in zip(means, stds))
        hi = max(m + s for m, s in zip(means, stds))
        pad = max(0.002, 0.35 * (hi - lo))
        ax.bar(names, means, yerr=stds, capsize=4, color=colors, width=0.58)
        ax.set_ylim(max(0.0, lo - pad), min(1.001, hi + 0.45 * pad))
        ax.tick_params(axis="x", labelsize=8.2)
        ax.set_ylabel("Validation Macro-F1")
        ax.set_title(f"Multi-Seed (n={len(ms['runs'])}, $\\pm s_{{n-1}}$)")
        ax.grid(axis="y", alpha=0.25)
    else:
        acts = list(ml["epoch1_grad_norms"].keys())
        norms = [ml["epoch1_grad_norms"][a] for a in acts]
        ax.bar(acts, norms, color=[ACT_COLORS[a] for a in acts], width=0.55)
        ax.set_ylabel("Layer-1 Grad Norm")
        ax.set_title("Epoch-1 Gradient Flow")
        ax.grid(axis="y", alpha=0.25)

    return fig


def plot_test_and_scale_comparison(results_dir: Path) -> plt.Figure:
    """Compare per-class test F1 (GA vs BO) and BO surrogate/domain ablations."""
    test_sum = read_json(results_dir / "test_summary.json")
    ga_m = next(m for m in test_sum["models"] if m["method"] == "ga")
    bo_m = next(m for m in test_sum["models"] if m["method"] == "bo")
    digits = np.arange(10)

    has_4d = (results_dir / "bo_onehot_4d" / "bo_history.json").exists()
    has_linear = (results_dir / "bo_linear" / "bo_history.json").exists()
    has_scalar = (results_dir / "bo_scalar2d" / "bo_history.json").exists()
    has_ablation = has_4d or has_linear or has_scalar

    fig, axes = plt.subplots(1, 2 if has_ablation else 1, figsize=(9.4 if has_ablation else 6.8, 3.6), layout="constrained")
    ax0 = axes[0] if has_ablation else axes
    w = 0.36
    ga_scores = ga_m["test"]["per_class_f1"]
    bo_scores = bo_m["test"]["per_class_f1"]
    ax0.bar(digits - w / 2, ga_scores, width=w, color="#1b6e8a", label=f"GA (B={ga_m['selected']['batch_size']}, {ga_m['selected']['activation']}, F1={ga_m['test']['macro_f1']:.4f})")
    ax0.bar(digits + w / 2, bo_scores, width=w, color="#2d7d46", label=f"BO (B={bo_m['selected']['batch_size']}, {bo_m['selected']['activation']}, F1={bo_m['test']['macro_f1']:.4f})")
    ax0.set_xticks(digits, [str(d) for d in digits])
    min_bar = min(min(ga_scores), min(bo_scores))
    ax0.set_ylim(max(0.0, min_bar - 0.025), 1.002)
    ax0.set_xlabel("Digit Class (0–9)")
    ax0.set_ylabel("Held-Out Test F1 Score")
    ax0.set_title("Per-Class Test F1: GA vs. Bayesian Optimization")
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(frameon=True, facecolor="#ffffff", framealpha=0.92, edgecolor="#cccccc", fontsize=7.6, loc="lower right")

    if has_ablation:
        ax1 = axes[1]
        bo_log = read_json(results_dir / "bo_history.json")["iterations"]
        curves = [([r["best_so_far"] for r in bo_log], [r["iter"] for r in bo_log], "#2d7d46", "-", "3x1D GPs (log2 B)")]
        if has_4d:
            bo_4d = read_json(results_dir / "bo_onehot_4d" / "bo_history.json")["iterations"]
            curves.append(([r["best_so_far"] for r in bo_4d], [r["iter"] for r in bo_4d], "#9b4dca", ":", "4D 1-Hot GP (log2 B)"))
        if has_scalar:
            bo_sc = read_json(results_dir / "bo_scalar2d" / "bo_history.json")["iterations"]
            curves.append(([r["best_so_far"] for r in bo_sc], [r["iter"] for r in bo_sc], "#4e79a7", "-.", "Scalar 2D (log2 B)"))
        if has_linear:
            bo_lin = read_json(results_dir / "bo_linear" / "bo_history.json")["iterations"]
            curves.append(([r["best_so_far"] for r in bo_lin], [r["iter"] for r in bo_lin], "#b85a27", "--", "Linear B (3x1D)"))
        all_bests = []
        for ys, xs, col, ls, lbl in curves:
            ax1.step(xs, ys, where="post", color=col, ls=ls, lw=1.9, label=lbl)
            all_bests.extend(ys)
        b_lo, b_hi = min(all_bests), max(all_bests)
        if b_lo > 0.990:
            ax1.set_ylim(max(0.988, b_lo - 0.0018), min(1.0002, b_hi + 0.0012))
            ax1.set_title("BO Ablations (Zoom >= 0.991)")
        elif b_hi > 0.97:
            ax1.set_ylim(0.975, min(1.0005, b_hi + 0.0025))
            ax1.set_title("BO Ablations (Zoom >= 0.975)")
        else:
            b_span = max(0.01, b_hi - b_lo)
            ax1.set_ylim(max(0.0, b_lo - 0.12 * b_span), min(1.002, b_hi + 0.08 * b_span))
            ax1.set_title("BO Surrogate & Scale Ablations")
        ax1.set_xlabel("BO Evaluation Index")
        ax1.set_ylabel("Best-So-Far Validation Macro-F1")
        ax1.grid(alpha=0.25)
        ax1.legend(frameon=False, fontsize=7.6, loc="lower right")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results_cnn"))
    parser.add_argument("--out", type=Path, default=Path("figures_cnn"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    builders = {
        "data_overview": lambda: plot_data_overview(args.results),
        "ga_fitness": lambda: plot_ga_fitness(args.results),
        "ga_retrain_f1": lambda: plot_retrain_curve(args.results, "ga"),
        "bo_convergence": lambda: plot_bo_convergence(args.results),
        "bo_retrain_f1": lambda: plot_retrain_curve(args.results, "bo"),
        "nonstandard_ga_lineage": lambda: plot_nonstandard_ga_lineage(args.results),
        "nonstandard_bo_gp_slices": lambda: plot_nonstandard_bo_gp_slices(args.results),
        "validation_diagnostics": lambda: plot_validation_diagnostics(args.results),
        "test_and_scale_comparison": lambda: plot_test_and_scale_comparison(args.results),
    }

    for name, fn in builders.items():
        fig = fn()
        fig.savefig(args.out / f"{name}.pdf")
        fig.savefig(args.out / f"{name}.png", dpi=180)
        plt.close(fig)
        print(f"Saved {args.out / name}.pdf and .png", flush=True)


if __name__ == "__main__":
    main()
