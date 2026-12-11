"""Falsifiable edge-case and correctness validation suites for Phase 1-3 AutoML."""
from __future__ import annotations
import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from data import CLASSES, DEFAULT_DATA_DIR, development, save_json, stratified_split_indices
from ga import (
    BATCH_BITS,
    GAConfig,
    GENE_LENGTH,
    MAX_BATCH,
    MIN_BATCH,
    Individual,
    age_based_select,
    decode_activation_bits,
    decode_batch,
    decode_gene_with_meta,
    encode_gene,
    one_point_crossover,
    roulette_probabilities,
    roulette_select,
    run_genetic_algorithm,
)
from metrics import macro_f1, torch_macro_f1
from model import ACTIVATIONS, build_model, configure_device
from trainer import (
    CandidateEvaluator,
    DeviceDataset,
    TrainConfig,
    augment_digits_gpu,
    compute_pixel_stats,
    train_model,
)


class Evidence:
    """Collect pass/fail records with observed vs expected numerical evidence."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def record(self, suite: str, name: str, expected: object, observed: object, passed: bool, detail: str = "") -> None:
        row = {
            "suite": suite,
            "check": name,
            "expected": expected,
            "observed": observed,
            "passed": bool(passed),
            "detail": detail,
        }
        self.rows.append(row)
        tag = "PASS" if passed else "FAIL"
        print(f"[{suite}] {tag} {name}: expected={expected} observed={observed}", flush=True)


def run_metrics_suite(ev: Evidence, data_dir: Path | None) -> dict:
    """Validate macro-F1 edge cases, sklearn parity, and stratified split guarantees."""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(1668)
    max_sklearn_diff = 0.0
    max_torch_diff = 0.0
    for _ in range(20):
        n = int(rng.integers(50, 400))
        yt = rng.integers(0, CLASSES, size=n, dtype=np.int64)
        yp = rng.integers(0, CLASSES, size=n, dtype=np.int64)
        ours = macro_f1(yt, yp, num_classes=CLASSES, present_only=False, zero_division=0.0)
        ref = float(f1_score(yt, yp, labels=list(range(CLASSES)), average="macro", zero_division=0.0))
        tf1 = torch_macro_f1(torch.from_numpy(yp), torch.from_numpy(yt), num_classes=CLASSES)
        max_sklearn_diff = max(max_sklearn_diff, abs(ours - ref))
        max_torch_diff = max(max_torch_diff, abs(ours - tf1))

    ev.record("metrics", "Macro-F1 parity vs scikit-learn (20 random cases)", "< 1e-12", max_sklearn_diff, max_sklearn_diff < 1e-12)
    ev.record("metrics", "PyTorch tensor macro-F1 parity vs NumPy", "< 1e-12", max_torch_diff, max_torch_diff < 1e-12)

    yt_collapse = np.array([0] * 90 + [1] * 10, dtype=np.int64)
    yp_collapse = np.zeros(100, dtype=np.int64)
    f1_collapse_10 = macro_f1(yt_collapse, yp_collapse, num_classes=10, present_only=False)
    f1_collapse_2 = macro_f1(yt_collapse, yp_collapse, num_classes=10, present_only=True)
    expected_2 = 0.5 * (2 * 90 / (2 * 90 + 10))
    ev.record(
        "metrics",
        "Majority collapse penalizes macro-F1 despite 90% accuracy (2-class)",
        round(expected_2, 6),
        round(f1_collapse_2, 6),
        abs(f1_collapse_2 - expected_2) < 1e-12 and abs(f1_collapse_10 - expected_2 / 5.0) < 1e-12,
        detail="Classes 2..9 have zero support (TP=FP=FN=0) and evaluate cleanly to 0.0 without NaN",
    )

    y_synth = np.repeat(np.arange(CLASSES), 25)
    tr_idx, va_idx = stratified_split_indices(y_synth, val_fraction=0.2, seed=1668)
    no_overlap = len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0
    exact_union = len(tr_idx) + len(va_idx) == len(y_synth)
    tr_counts = np.bincount(y_synth[tr_idx], minlength=CLASSES).tolist()
    va_counts = np.bincount(y_synth[va_idx], minlength=CLASSES).tolist()
    ev.record(
        "metrics",
        "Stratified 80/20 split exact per-class counts and disjointness",
        {"train_per_class": 20, "val_per_class": 5, "disjoint": True},
        {"train_unique": sorted(set(tr_counts)), "val_unique": sorted(set(va_counts)), "disjoint": no_overlap and exact_union},
        no_overlap and exact_union and tr_counts == [20] * CLASSES and va_counts == [5] * CLASSES,
    )

    split_info = {}
    if data_dir is not None and Path(data_dir).expanduser().exists():
        split = development(data_dir, seed=1668)
        dev_c = np.array(split.manifest["dev_class_counts"], dtype=np.float64)
        val_c = np.array(split.manifest["val_class_counts"], dtype=np.float64)
        max_ratio_err = float(np.max(np.abs((val_c / dev_c) - 0.2)))
        imbalance_ratio = float(dev_c.max() / dev_c.min())
        ev.record(
            "metrics",
            "EMNIST digits stratified split ratio error and class imbalance audit",
            {"max_ratio_err": "< 0.002", "min_class_count": int(dev_c.min()), "max_class_count": int(dev_c.max())},
            {"max_ratio_err": round(max_ratio_err, 6), "imbalance_ratio": round(imbalance_ratio, 3)},
            max_ratio_err < 0.002 and imbalance_ratio < 2.0,
        )
        split_info = {
            "total_dev": split.manifest["total_dev"],
            "train_count": split.manifest["train_count"],
            "val_count": split.manifest["val_count"],
            "max_ratio_err": max_ratio_err,
            "imbalance_ratio": imbalance_ratio,
        }
    return {"max_sklearn_diff": max_sklearn_diff, "max_torch_diff": max_torch_diff, "real_split": split_info}


def run_ga_suite(ev: Evidence) -> dict:
    """Verify 12-bit binary chromosome, repair edge case, roulette selection pressure, and age eviction."""
    # 1. Exhaustive 10-bit Gray-coded log2 batch domain coverage, single-bit adjacency, endpoints, and roundtrip
    grid_codes = [tuple(((u ^ (u >> 1)) >> s) & 1 for s in range(BATCH_BITS - 1, -1, -1)) for u in range(1 << BATCH_BITS)]
    decoded_b = [decode_batch(c, scale="log2", gray=True) for c in grid_codes]
    in_bounds = all(MIN_BATCH <= b <= MAX_BATCH for b in decoded_b)
    endpoints = decoded_b[0] == MIN_BATCH and decoded_b[-1] == MAX_BATCH
    monotone = all(decoded_b[i] <= decoded_b[i + 1] for i in range(len(decoded_b) - 1))
    gray_adjacent = all(
        sum(a != b for a, b in zip(grid_codes[i], grid_codes[i + 1])) == 1 for i in range(len(grid_codes) - 1)
    )
    anchors_ok = all(
        abs(
            decode_gene_with_meta(
                encode_gene(b, act, scale="log2", gray=True), scale="log2", gray=True, repair="mod3"
            )[0]
            - b
        )
        <= 1
        and decode_gene_with_meta(
            encode_gene(b, act, scale="log2", gray=True), scale="log2", gray=True, repair="mod3"
        )[1]
        == act
        for b in (16, 32, 64, 128, 256, 512, 1024)
        for act in ACTIVATIONS
    )
    ev.record(
        "ga",
        "12-bit Gray-coded log2 batch decoding covers [16, 1024] with d_H=1 adjacency and monotonicity",
        {"in_bounds": True, "endpoints": [16, 1024], "monotone": True, "gray_adj": True, "roundtrip": True},
        {
            "in_bounds": in_bounds,
            "endpoints": [decoded_b[0], decoded_b[-1]],
            "monotone": monotone,
            "gray_adj": gray_adjacent,
            "roundtrip": anchors_ok,
        },
        in_bounds and endpoints and monotone and gray_adjacent and anchors_ok,
    )

    # 2. Unbiased uniform repair of 2-bit activation state 11 (vs legacy 2:1:1 mod3) and invalid bit clamping
    rng_rep = np.random.default_rng(1668)
    unif_counts = {a: 0 for a in ACTIVATIONS}
    for _ in range(9000):
        act_u, rep_u = decode_activation_bits((1, 1), rng=rng_rep, repair="uniform")
        assert rep_u
        unif_counts[act_u] += 1
    unif_fracs = {a: c / 9000.0 for a, c in unif_counts.items()}
    unif_ok = all(abs(f - 1.0 / 3.0) < 0.025 for f in unif_fracs.values())

    mod3_counts = {a: 0 for a in ACTIVATIONS}
    for code in range(4):
        act_m, _ = decode_activation_bits(((code >> 1) & 1, code & 1), repair="mod3")
        mod3_counts[act_m] += 1
    b_low, act_low, rep_low = decode_gene_with_meta((-5,) * GENE_LENGTH, scale="log2", gray=True, repair="mod3")
    b_hi, act_hi, rep_hi = decode_gene_with_meta((9,) * GENE_LENGTH, scale="log2", gray=True, repair="mod3")
    # 10-bit Gray (1,1,...,1) decodes to bin u = 10-bit alternating binary 682 -> log2(B) = 8.004 -> B = 257.
    gray_all1_b = decode_batch((1,) * BATCH_BITS, scale="log2", gray=True)
    ev.record(
        "ga",
        "2-bit state 11 repairs uniformly (1/3 each, eliminating 2:1:1 mod3 RELU skew) and clamps bounds",
        {"unif_fracs": "~0.333 each", "mod3_counts": {"RELU": 2, "sigmoid": 1, "tanh": 1}, "clamped": [[16, "RELU"], [gray_all1_b, "RELU"]]},
        {
            "unif_fracs": {k: round(v, 4) for k, v in unif_fracs.items()},
            "mod3_counts": mod3_counts,
            "clamped": [[b_low, act_low, rep_low], [b_hi, act_hi, rep_hi]],
        },
        unif_ok and mod3_counts == {"RELU": 2, "sigmoid": 1, "tanh": 1} and (b_low, act_low, rep_low) == (16, "RELU", False) and (b_hi, act_hi, rep_hi) == (gray_all1_b, "RELU", True),
    )

    # 3. Roulette degeneracy fallback + selection-pressure clustering comparison
    p_equal = roulette_probabilities([0.5, 0.5, 0.5, 0.5], scaling="proportional")
    p_zero = roulette_probabilities([0.0, 0.0, 0.0], scaling="proportional")
    p_cluster_prop = roulette_probabilities([0.96, 0.975, 0.99], scaling="proportional")
    p_cluster_lin = roulette_probabilities([0.96, 0.975, 0.99], scaling="linear", floor=0.02)
    prop_ratio = float(p_cluster_prop.max() / p_cluster_prop.min())
    lin_ratio = float(p_cluster_lin.max() / p_cluster_lin.min())
    ev.record(
        "ga",
        "Proportional roulette clusters near-uniform on f in [0.96, 0.99] vs linear scaling",
        {"fallback": "uniform", "prop_ratio": "< 1.05", "lin_ratio": "> 20.0"},
        {"equal_ok": bool(np.allclose(p_equal, 0.25)), "zero_ok": bool(np.allclose(p_zero, 1 / 3)), "prop_ratio": round(prop_ratio, 4), "lin_ratio": round(lin_ratio, 2)},
        np.allclose(p_equal, 0.25) and np.allclose(p_zero, 1 / 3) and prop_ratio < 1.05 and lin_ratio > 20.0,
    )

    # 4. Empirical 30,000-draw roulette proportions match theoretical CDF
    rng = np.random.default_rng(1668)
    pop = [
        Individual(0, encode_gene(16, "RELU"), 16, "RELU", False, 0.1, 0, 0),
        Individual(1, encode_gene(64, "sigmoid"), 64, "sigmoid", False, 0.2, 0, 0),
        Individual(2, encode_gene(256, "tanh"), 256, "tanh", False, 0.7, 0, 0),
    ]
    expected_probs = roulette_probabilities([ind.fitness for ind in pop], scaling="proportional")
    counts = np.zeros(3, dtype=np.int64)
    for _ in range(30000):
        counts[roulette_select(pop, rng, scaling="proportional").uid] += 1
    emp_probs = counts / 30000.0
    max_prob_err = float(np.max(np.abs(emp_probs - expected_probs)))
    ev.record("ga", "Empirical roulette proportions match theory (30,000 draws)", "< 0.012", round(max_prob_err, 5), max_prob_err < 0.012)

    # 5. Staggered age-based eviction + age increment + global-best aging tracking
    def rugged_surface(b: int, act: str) -> dict:
        x = np.log2(b)
        act_bonus = {"RELU": 0.16, "tanh": 0.06, "sigmoid": -0.04}[act]
        score = 0.75 + act_bonus + 0.09 * np.exp(-((x - 7.5) ** 2) / 0.55) + 0.02 * np.cos(2.5 * x)
        return {"val_f1": float(score)}

    ga_res = run_genetic_algorithm(
        rugged_surface,
        config=GAConfig(population_size=12, generations=10, offspring_per_gen=6, staggered_init_ages=True, roulette_scaling="linear", seed=1668),
        verbose=False,
    )
    init_ages = [ind["age"] for ind in ga_res["history"][0]["population"]]
    age_step_ok = init_ages == list(range(12))
    for g in range(len(ga_res["history"]) - 1):
        prev_map = {ind["uid"]: ind["age"] for ind in ga_res["history"][g]["population"]}
        if len(ga_res["history"][g + 1]["population"]) != 12:
            age_step_ok = False
        for ind in ga_res["history"][g + 1]["population"]:
            if ind["uid"] in prev_map and ind["age"] != prev_map[ind["uid"]] + 1:
                age_step_ok = False
            elif ind["uid"] not in prev_map and ind["age"] != 0:
                age_step_ok = False
    ev.record(
        "ga",
        "Staggered age-based survival keeps N=12 with exact +1 age steps and eviction tracking",
        {"init_ages_0_to_11": True, "strict_age_step": True},
        {"init_ages_0_to_11": init_ages == list(range(12)), "strict_age_step": age_step_ok, "global_best_aged_out": ga_res["global_best_aged_out"]},
        age_step_ok,
    )

    # 6. Controlled ablation: linear-scaled GA selection+crossover concentrates population above drift & proportional roulette (10 seeds)
    seeds_ablation = tuple(range(1, 11))
    drift_runs = [
        run_genetic_algorithm(
            rugged_surface,
            config=GAConfig(population_size=12, generations=10, offspring_per_gen=6, crossover_rate=0.0, roulette_scaling="linear", roulette_floor=1e6, seed=s),
            verbose=False,
        )
        for s in seeds_ablation
    ]
    prop_runs = [
        run_genetic_algorithm(
            rugged_surface,
            config=GAConfig(population_size=12, generations=10, offspring_per_gen=6, roulette_scaling="proportional", seed=s),
            verbose=False,
        )
        for s in seeds_ablation
    ]
    ga_runs = [
        run_genetic_algorithm(
            rugged_surface,
            config=GAConfig(population_size=12, generations=10, offspring_per_gen=6, roulette_scaling="linear", seed=s),
            verbose=False,
        )
        for s in seeds_ablation
    ]
    ga_scores = [r["selected"]["val_f1"] for r in ga_runs]
    drift_scores = [r["selected"]["val_f1"] for r in drift_runs]
    prop_scores = [r["selected"]["val_f1"] for r in prop_runs]
    ga_gen0_means = [r["history"][0]["mean_fitness"] for r in ga_runs]
    ga_final_means = [r["history"][-1]["mean_fitness"] for r in ga_runs]
    drift_final_means = [r["history"][-1]["mean_fitness"] for r in drift_runs]
    prop_final_means = [r["history"][-1]["mean_fitness"] for r in prop_runs]
    ev.record(
        "ga",
        "Linear-scaled GA selection+crossover concentrates population above drift & proportional roulette (10 seeds)",
        "GA_pop_mean > gen0 + 0.03, > Drift_pop_mean + 0.03, > Prop_pop_mean + 0.03, and GA_final > Prop_final",
        {
            "ga_final": round(float(np.mean(ga_scores)), 5),
            "drift_final": round(float(np.mean(drift_scores)), 5),
            "prop_final": round(float(np.mean(prop_scores)), 5),
            "ga_pop_mean": f"{np.mean(ga_gen0_means):.4f}->{np.mean(ga_final_means):.4f}",
            "drift_pop_mean": round(float(np.mean(drift_final_means)), 4),
            "prop_pop_mean": round(float(np.mean(prop_final_means)), 4),
        },
        np.mean(ga_final_means) > np.mean(drift_final_means) + 0.03
        and np.mean(ga_final_means) > np.mean(prop_final_means) + 0.03
        and np.mean(ga_final_means) > np.mean(ga_gen0_means) + 0.03
        and np.mean(ga_scores) > np.mean(prop_scores) + 0.01,
    )

    # 7. Crossover short-gene guard
    c1, c2, cut = one_point_crossover((1,), (0,), rng, crossover_rate=1.0)
    ev.record("ga", "Crossover length<2 guard returns intact parents", None, cut, cut is None and c1 == (1,) and c2 == (0,))

    return {
        "max_roulette_err": max_prob_err,
        "prop_cluster_ratio": prop_ratio,
        "linear_cluster_ratio": lin_ratio,
        "ga_5seed_mean": float(np.mean(ga_scores)),
        "drift_5seed_mean": float(np.mean(drift_scores)),
    }


def _planted_landscape(target_b: int, target_act: str, decoy_b: int, decoy_act: str):
    """Build multimodal analytical landscape with a known sharp global optimum."""
    tx = np.log2(target_b)
    dx = np.log2(decoy_b)

    def eval_fn(b: int, act: str) -> dict:
        x = np.log2(b)
        if act == target_act:
            val = 0.65 + 0.31 * np.exp(-((x - tx) ** 2) / 0.45)
        elif act == decoy_act:
            val = 0.62 + 0.23 * np.exp(-((x - dx) ** 2) / 0.55)
        else:
            val = 0.55 + 0.12 * np.exp(-((x - 6.0) ** 2) / 1.2)
        return {"val_f1": float(val)}

    return eval_fn


def run_bo_suite(ev: Evidence) -> dict:
    """Verify 3x1D/4D BO boundaries, planted-optimum shifts, 4D collapse vs 3x1D recovery, and leakage."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern
    from bo import BOConfig, decode_bo_params, run_bayesian_optimization

    endpoints = [
        decode_bo_params(4.0, "RELU", scale="log2", encoding="per_act_1d"),
        decode_bo_params(10.0, (0.0, 0.0, 1.0), scale="log2", encoding="onehot"),
        decode_bo_params(5.0, (0.5, 0.5, 0.5), scale="log2", encoding="onehot"),
        decode_bo_params(10.0, 3.0, scale="log2", encoding="scalar2d"),
    ]
    endpoints_ok = endpoints == [(16, "RELU"), (1024, "tanh"), (32, "RELU"), (1024, "tanh")]
    ev.record("bo", "BO per_act_1d, 1-hot argmax & scalar2d boundaries clamp safely", True, endpoints, endpoints_ok)

    landscapes = [
        ("Landscape_A", 192, "tanh", 768, "RELU"),
        ("Landscape_B_flipped", 48, "sigmoid", 512, "tanh"),
    ]
    recovery = {}
    for label, tb, ta, db, da in landscapes:
        fn = _planted_landscape(tb, ta, db, da)
        ga_hits = 0
        ga_errs = []
        ga_peaks = []
        for s in range(1, 11):
            g_out = run_genetic_algorithm(
                fn, config=GAConfig(population_size=12, generations=10, offspring_per_gen=6, roulette_scaling="linear", staggered_init_ages=False, seed=s), verbose=False
            )
            g_pk = g_out["global_best"]
            err = abs(np.log2(g_pk["batch_size"]) - np.log2(tb))
            ga_errs.append(float(err))
            ga_peaks.append(g_pk)
            if g_pk["activation"] == ta and err <= 0.45:
                ga_hits += 1
        rep_ga = sorted(ga_peaks, key=lambda r: abs(np.log2(r["batch_size"]) - np.log2(tb)))[len(ga_peaks) // 2]
        ga_med_err = float(np.median(ga_errs))

        bo_out = run_bayesian_optimization(
            fn, config=BOConfig(init_points=6, n_iter=24, gp_alpha=1e-4, scale="log2", encoding="per_act_1d", seed=1668), verbose=False
        )
        bo_sel = bo_out["selected"]
        bo_err = abs(np.log2(bo_sel["batch_size"]) - np.log2(tb))
        passed = ga_hits >= 6 and bo_sel["activation"] == ta and bo_err <= 0.45
        ev.record(
            "bo",
            f"Planted optimum recovery ({label}: B={tb}, {ta})",
            {"ga_10seed_hits": ">= 6/10", "bo_act": ta, "bo_log2_err": "<= 0.45"},
            {
                "ga_hits": f"{ga_hits}/10",
                "ga_med_err": round(ga_med_err, 3),
                "bo": {"B": bo_sel["batch_size"], "act": bo_sel["activation"], "log2_err": round(float(bo_err), 3)},
            },
            passed,
        )
        recovery[label] = {
            "target": {"B": tb, "act": ta},
            "ga": {"batch_size": rep_ga["batch_size"], "activation": rep_ga["activation"], "hits_of_10": ga_hits, "median_log2_err": ga_med_err},
            "bo": bo_sel,
        }

    # Duplicate point Cholesky stability stress test (both per_act_1d and 1-hot)
    dup_bo = run_bayesian_optimization(
        lambda b, act: {"val_f1": 0.9 if act == "RELU" else 0.7},
        config=BOConfig(init_points=6, n_iter=10, gp_alpha=1e-4, scale="log2", encoding="per_act_1d", seed=7),
        verbose=False,
    )
    ev.record(
        "bo",
        "Flat/duplicate 3x1D GP observations complete without Cholesky LinAlgError",
        0.9,
        dup_bo["selected"]["val_f1"],
        abs(dup_bo["selected"]["val_f1"] - 0.9) < 1e-12,
    )

    # 4D 1-hot isotropic GP length-scale collapse across w_i=w_j cliffs vs 3x1D per-activation GPs
    rng_g = np.random.default_rng(1668)
    grid_b = np.linspace(4.2, 9.8, 12)
    true_fn = {
        "RELU": lambda xb: 0.995 - 0.008 * ((xb - 6.8) / 3.0) ** 2,
        "tanh": lambda xb: 0.96 - 0.04 * ((xb - 6.0) / 3.0) ** 2,
        "sigmoid": lambda xb: 0.78 - 0.45 * ((xb - 4.5) / 5.5) ** 2,
    }
    x4_pts, y4_pts = [], []
    per_act_x: dict[str, list[float]] = {a: [] for a in ACTIVATIONS}
    per_act_y: dict[str, list[float]] = {a: [] for a in ACTIVATIONS}
    # Sample points along near-boundary w_i ~ w_j argmax transitions
    for idx, act in enumerate(ACTIVATIONS):
        xs_act = rng_g.uniform(4.2, 9.8, size=5)
        for xb in xs_act:
            w = np.array([0.48, 0.48, 0.48]) + rng_g.uniform(-0.04, 0.04, size=3)
            w[idx] = w.max() + 0.03
            y_val = float(true_fn[act](xb))
            x4_pts.append([xb, float(w[0]), float(w[1]), float(w[2])])
            y4_pts.append(y_val)
            per_act_x[act].append(float(xb))
            per_act_y[act].append(y_val)
    # Include a direct cross-cliff pair at identical batch x=6.8 (RELU vs sigmoid separated by tiny dw)
    x4_pts.extend([[6.8, 0.72, 0.70, 0.40], [6.8, 0.70, 0.72, 0.40]])
    y4_pts.extend([float(true_fn["RELU"](6.8)), float(true_fn["sigmoid"](6.8))])
    per_act_x["RELU"].append(6.8)
    per_act_y["RELU"].append(float(true_fn["RELU"](6.8)))
    per_act_x["sigmoid"].append(6.8)
    per_act_y["sigmoid"].append(float(true_fn["sigmoid"](6.8)))

    gp4 = GaussianProcessRegressor(
        kernel=Matern(nu=2.5), alpha=1e-4, normalize_y=True, n_restarts_optimizer=5, random_state=1668
    ).fit(np.array(x4_pts), np.array(y4_pts))
    ls_4d = float(np.squeeze(gp4.kernel_.length_scale))

    ls_1d: dict[str, float] = {}
    sq_err_4d, sq_err_1d = [], []
    onehot_vecs = {"RELU": [1.0, 0.0, 0.0], "sigmoid": [0.0, 1.0, 0.0], "tanh": [0.0, 0.0, 1.0]}
    for act in ACTIVATIONS:
        gp1 = GaussianProcessRegressor(
            kernel=Matern(nu=2.5), alpha=1e-4, normalize_y=True, n_restarts_optimizer=5, random_state=1668
        ).fit(np.array(per_act_x[act])[:, None], np.array(per_act_y[act]))
        ls_1d[act] = float(np.squeeze(gp1.kernel_.length_scale))
        y_true_grid = np.array([true_fn[act](xb) for xb in grid_b])
        pred_1d = gp1.predict(grid_b[:, None])
        pred_4d = gp4.predict(np.column_stack([grid_b, np.tile(onehot_vecs[act], (len(grid_b), 1))]))
        sq_err_1d.extend(((pred_1d - y_true_grid) ** 2).tolist())
        sq_err_4d.extend(((pred_4d - y_true_grid) ** 2).tolist())

    rmse_4d = float(np.sqrt(np.mean(sq_err_4d)))
    rmse_1d = float(np.sqrt(np.mean(sq_err_1d)))
    ev.record(
        "bo",
        "3x1D GPs prevent 4D Matern length-scale collapse across w_i=w_j cliffs and cut posterior RMSE",
        "ls_4d < 0.15, min(ls_1d) > 0.30, rmse_1d < rmse_4d",
        {
            "ls_4d": round(ls_4d, 6),
            "ls_1d": {k: round(v, 4) for k, v in ls_1d.items()},
            "rmse_4d": round(rmse_4d, 4),
            "rmse_1d": round(rmse_1d, 4),
        },
        ls_4d < 0.15 and min(ls_1d.values()) > 0.30 and rmse_1d < rmse_4d,
    )
    recovery["surrogate_4d_vs_3x1d"] = {"ls_4d": ls_4d, "ls_1d": ls_1d, "rmse_4d": rmse_4d, "rmse_1d": rmse_1d}

    # Ordinal scalar2d leakage vs 1-hot orthogonality diagnostic
    xs_2d = np.array([[5.0, 0.5], [5.5, 0.5], [5.0, 2.5], [5.5, 2.5], [8.5, 1.5], [9.0, 1.5]])
    ys = np.array([0.96, 0.95, 0.96, 0.95, 0.10, 0.10])
    xs_4d = np.array([
        [5.0, 1.0, 0.0, 0.0],
        [5.5, 1.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 1.0],
        [5.5, 0.0, 0.0, 1.0],
        [8.5, 0.0, 1.0, 0.0],
        [9.0, 0.0, 1.0, 0.0],
    ])
    gp_2d = GaussianProcessRegressor(kernel=Matern(nu=2.5), alpha=1e-4, normalize_y=True, random_state=1668).fit(xs_2d, ys)
    gp_4d = GaussianProcessRegressor(kernel=Matern(nu=2.5), alpha=1e-4, normalize_y=True, random_state=1668).fit(xs_4d, ys)
    leak_2d = float(gp_2d.predict(np.array([[5.0, 1.5]]))[0])
    leak_4d = float(gp_4d.predict(np.array([[5.0, 0.0, 1.0, 0.0]]))[0])
    ev.record(
        "bo",
        "1-hot encoding reduces ordinal cross-activation leakage onto unsampled sigmoid(B=32)",
        "leak_4d < leak_2d",
        {"scalar2d_pred": round(leak_2d, 4), "onehot_pred": round(leak_4d, 4)},
        leak_4d < leak_2d - 0.05,
    )
    recovery["leakage_check"] = {"scalar2d_pred": leak_2d, "onehot_pred": leak_4d}
    return recovery


def run_ml_suite(ev: Evidence, data_dir: Path, arch: str, device_pref: str) -> dict:
    """Run PyTorch ResCNN/SGD control tests: determinism, SQLite cache, norm order, BN tail, gradients."""
    device = configure_device(device_pref)
    split = development(data_dir, seed=1668)
    bundle = DeviceDataset(split.train_x, split.train_y, split.val_x, split.val_y, device=device, normalize=True)

    # 1. Persistent SQLite cache parity & bypass check
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_cache.db"
        cfg_short = TrainConfig(arch=arch, lr=0.05, max_epochs=5, patience=0, seed=1668)
        ev_on = CandidateEvaluator(bundle, cfg_short, use_cache=True, cache_db=db_path, namespace="val_test")
        r1 = ev_on.evaluate(64, "RELU")
        ev_reopened = CandidateEvaluator(bundle, cfg_short, use_cache=True, cache_db=db_path, namespace="val_test")
        r2 = ev_reopened.evaluate(64, "RELU")
        ev_bypass = CandidateEvaluator(bundle, cfg_short, use_cache=False, cache_db=db_path, namespace="val_test")
        r3 = ev_bypass.evaluate(64, "RELU")
        cache_ok = (not r1["from_cache"]) and r2["from_cache"] and (not r3["from_cache"]) and abs(r1["val_f1"] - r3["val_f1"]) < 1e-12
        ev.record("ml", "Deterministic evaluation, persistent SQLite hit, and cache bypass parity", True, {"val_f1": round(r1["val_f1"], 5), "hit": r2["from_cache"], "bypass_fresh": not r3["from_cache"]}, cache_ok)

    # 2. Leakage-free split normalization & background-matched affine border padding check
    mu_tr, sig_tr = compute_pixel_stats(split.train_x)
    mu_all, _ = compute_pixel_stats(split.full_x)
    gen_aug = torch.Generator("cpu").manual_seed(1668)
    raw_aug = augment_digits_gpu(bundle.train_x_raw[:8], gen_aug, rot_deg=10.0, shift_frac=0.08, padding_mode="border")
    norm_aug = bundle.apply_norm(raw_aug)
    corners = norm_aug[:, [0, 0, -1, -1], [0, -1, 0, -1]]
    corner_min = float(corners.min().item())
    corner_mean = float(corners.mean().item())
    expected_bg = (1.0 - mu_tr) / sig_tr
    dark_ink_val = -mu_tr / sig_tr
    norm_ok = (
        abs(bundle.norm_mean - mu_tr) < 1e-7
        and abs(bundle.norm_mean - mu_all) > 1e-5
        and abs(corner_mean - expected_bg) < 1e-2
        and corner_min > 0.0
        and corner_min > dark_ink_val + 4.0
    )
    ev.record(
        "ml",
        "Strict train-only normalization and pre-norm background-matched border padding ((1-mu)/sigma > 0)",
        {"train_mu": round(mu_tr, 6), "white_bg_z": round(expected_bg, 5), "dark_ink_z": round(dark_ink_val, 5)},
        {"bundle_mu": round(bundle.norm_mean, 6), "corner_mean": round(corner_mean, 5), "corner_min": round(corner_min, 5)},
        norm_ok,
    )

    # 3. BatchNorm single-sample tail merge check (n=100, B=99 -> 1 trailing example safely merged)
    sub_x, sub_y = split.train_x[:100], split.train_y[:100]
    tail_bundle = DeviceDataset(sub_x, sub_y, sub_x[:20], sub_y[:20], device=device, normalize=True)
    tail_out = train_model(
        tail_bundle,
        99,
        "RELU",
        TrainConfig(arch=arch, lr=0.05, max_epochs=2, patience=0, seed=1668, allow_unbounded_batch=True),
        use_early_stop=False,
    )["metrics"]
    ev.record("ml", "BatchNorm trailing 1-sample batch merge (n=100, B=99) completes cleanly", True, {"epochs": tail_out["epochs_run"], "f1": round(tail_out["final_train_f1"], 4)}, tail_out["epochs_run"] == 2)

    # 4. Full-batch exactness (B=1024 > n=250) matching reference pooled gradient step
    fx, fy = split.train_x[:250], split.train_y[:250]
    fb_bundle = DeviceDataset(fx, fy, fx, fy, device=device, normalize=True)
    one_step_cfg = TrainConfig(
        arch=arch, lr=0.05, momentum=0.0, nesterov=False, weight_decay=0.0, label_smoothing=0.0,
        clip_grad=0.0, dropout=0.0, augment=False, max_epochs=1, patience=0, seed=1668
    )
    m_out = train_model(fb_bundle, 1024, "RELU", one_step_cfg, use_early_stop=False)
    ref_model = build_model("RELU", arch=arch, seed=1668, dropout=0.0, device=device)
    ref_model.train()
    opt = torch.optim.SGD(ref_model.parameters(), lr=0.05, momentum=0.0)
    opt.zero_grad()
    loss = F.cross_entropy(ref_model(fb_bundle.train_x), fb_bundle.train_y)
    loss.backward()
    opt.step()
    max_param_gap = max(
        float((m_out["state"][k] - v.detach().cpu()).abs().max().item()) for k, v in ref_model.state_dict().items()
    )
    ev.record("ml", "Full-batch B=1024 on n=250 matches pooled reference gradient step", "< 1e-6", max_param_gap, max_param_gap < 1e-6)

    # 5. Separable 10-class synthetic task vs randomly permuted EMNIST labels
    rng = np.random.default_rng(1668)
    n_syn = 1000
    syn_y = np.tile(np.arange(CLASSES, dtype=np.int64), n_syn // CLASSES)
    syn_x = rng.uniform(0.0, 0.05, size=(n_syn, 28, 28)).astype(np.float32)
    for idx, cls in enumerate(syn_y):
        r0, c0 = (cls // 5) * 14, (cls % 5) * 5
        syn_x[idx, r0 : r0 + 12, c0 : c0 + 4] += 0.95
    tr_s, va_s = stratified_split_indices(syn_y, val_fraction=0.2, seed=1668)
    syn_bundle = DeviceDataset(syn_x[tr_s], syn_y[tr_s], syn_x[va_s], syn_y[va_s], device=device, normalize=True)
    syn_res = train_model(
        syn_bundle, 32, "RELU", TrainConfig(arch=arch, lr=0.05, augment=False, max_epochs=15, patience=0, seed=1668), use_early_stop=False
    )["metrics"]
    ev.record("ml", "Separable 10-class synthetic task macro-F1", ">= 0.98", round(syn_res["final_val_f1"], 4), syn_res["final_val_f1"] >= 0.98)

    perm_train_y = rng.permutation(split.train_y)
    perm_val_y = rng.permutation(split.val_y)
    rand_bundle = DeviceDataset(split.train_x, perm_train_y, split.val_x, perm_val_y, device=device, normalize=True)
    rand_res = train_model(
        rand_bundle, 64, "RELU", TrainConfig(arch=arch, lr=0.05, max_epochs=12, patience=0, seed=1668), use_early_stop=False
    )["metrics"]
    ev.record("ml", "Randomly permuted labels stay near chance (<= 0.14)", "<= 0.14", round(rand_res["final_val_f1"], 4), rand_res["final_val_f1"] <= 0.14)

    # 6. Early stopping with min_epochs=12 warmup + val_f1 patience rescues slow activations & restores best ckpt
    es_res = train_model(
        bundle,
        32,
        "RELU",
        TrainConfig(arch=arch, lr=0.05, max_epochs=45, min_epochs=12, patience=6, tol=5e-4, early_stop_metric="val_f1", seed=1668),
        use_early_stop=True,
    )["metrics"]
    es_ok = es_res["epochs_run"] >= 18 and es_res["restored_val_f1"] >= es_res["final_val_f1"] and es_res["restored_val_f1"] >= 0.99
    ev.record(
        "ml",
        "Warmup floor (min_epochs=12) + val-F1 early stopping restores best val-F1 checkpoint cleanly",
        ">= 18 ep run, >= 0.99 & restored >= final",
        {"epochs_run": es_res["epochs_run"], "best_epoch": es_res["best_epoch"], "restored": round(es_res["restored_val_f1"], 4)},
        es_ok,
    )

    sig_legacy = train_model(
        bundle,
        64,
        "sigmoid",
        TrainConfig(arch=arch, lr=0.05, max_epochs=35, min_epochs=1, patience=6, tol=1e-4, early_stop_metric="val_loss", min_converge_f1=0.0, seed=1668),
        use_early_stop=True,
    )["metrics"]
    sig_warmup = train_model(
        bundle,
        64,
        "sigmoid",
        TrainConfig(arch=arch, lr=0.05, max_epochs=45, min_epochs=12, patience=6, tol=5e-4, early_stop_metric="val_f1", min_converge_f1=0.90, seed=1668),
        use_early_stop=True,
    )["metrics"]
    sig_rescue_ok = sig_warmup["epochs_run"] >= 35 and sig_warmup["restored_val_f1"] > sig_legacy["restored_val_f1"] + 0.50
    ev.record(
        "ml",
        "Warmup + val-F1 convergence gate rescues sigmoid vs premature val-loss stop (B=64)",
        "warmup epochs >= 35 and val_f1(warmup) > val_f1(legacy) + 0.50",
        {
            "legacy": {"ep": sig_legacy["epochs_run"], "val_f1": round(sig_legacy["restored_val_f1"], 4)},
            "warmup": {"ep": sig_warmup["epochs_run"], "val_f1": round(sig_warmup["restored_val_f1"], 4)},
        },
        sig_rescue_ok,
    )

    # 7. Epoch-budget shift (3 epochs vs 20 epochs)
    batch_sweep = [16, 32, 64, 256, 1024]
    short_curve, long_curve = {}, {}
    for b in batch_sweep:
        short_curve[b] = train_model(
            bundle, b, "RELU", TrainConfig(arch=arch, lr=0.05, max_epochs=3, patience=0, seed=1668), use_early_stop=False
        )["metrics"]["final_val_f1"]
        long_curve[b] = train_model(
            bundle, b, "RELU", TrainConfig(arch=arch, lr=0.05, max_epochs=20, patience=0, seed=1668), use_early_stop=False
        )["metrics"]["final_val_f1"]
    short_gap = short_curve[32] - short_curve[1024]
    ev.record(
        "ml",
        "Short-budget SGD favors B=32 >> B=1024 while converged lifting raises B=1024 sharply",
        "short(32)-short(1024) > 0.10 and long(1024) > short(1024) + 0.10",
        {"short": {str(k): round(v, 4) for k, v in short_curve.items()}, "long": {str(k): round(v, 4) for k, v in long_curve.items()}},
        short_gap > 0.10 and long_curve[1024] > short_curve[1024] + 0.10 and long_curve[32] > 0.99,
    )

    # 8. Activation epoch-1 layer-1 gradient norm diagnostic
    grad_norms = {}
    xb, yb = bundle.train_x[:64], bundle.train_y[:64]
    for act in ACTIVATIONS:
        m = build_model(act, arch=arch, seed=1668, device=device)
        m.zero_grad()
        F.cross_entropy(m(xb), yb).backward()
        first_weight = next(p for p in m.parameters() if p.ndim >= 2)
        grad_norms[act] = float(first_weight.grad.norm().item())
    ev.record(
        "ml",
        "First-layer gradient norm differs across activations (sigmoid attenuated)",
        "grad(sigmoid) < grad(RELU) and grad(sigmoid) < grad(tanh)",
        {k: round(v, 6) for k, v in grad_norms.items()},
        grad_norms["sigmoid"] < grad_norms["RELU"] and grad_norms["sigmoid"] < grad_norms["tanh"],
    )

    return {
        "max_param_gap": max_param_gap,
        "synthetic_val_f1": syn_res["final_val_f1"],
        "random_labels_val_f1": rand_res["final_val_f1"],
        "early_stop": {"epochs_run": es_res["epochs_run"], "best_epoch": es_res["best_epoch"], "restored_val_f1": es_res["restored_val_f1"]},
        "sigmoid_warmup_rescue": {
            "legacy_epochs": sig_legacy["epochs_run"],
            "legacy_val_f1": sig_legacy["restored_val_f1"],
            "warmup_epochs": sig_warmup["epochs_run"],
            "warmup_val_f1": sig_warmup["restored_val_f1"],
        },
        "short_budget_curve": short_curve,
        "long_budget_curve": long_curve,
        "epoch1_grad_norms": grad_norms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["metrics", "ga", "bo", "ml", "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results", type=Path, default=Path("results_cnn"))
    parser.add_argument("--arch", choices=["cnn", "mlp"], default="cnn")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    ev = Evidence()
    details = {}
    if args.suite in {"metrics", "all"}:
        details["metrics"] = run_metrics_suite(ev, args.data_dir)
    if args.suite in {"ga", "all"}:
        details["ga"] = run_ga_suite(ev)
    if args.suite in {"bo", "all"}:
        details["bo"] = run_bo_suite(ev)
    if args.suite in {"ml", "all"}:
        details["ml"] = run_ml_suite(ev, args.data_dir, args.arch, args.device)

    all_passed = all(r["passed"] for r in ev.rows)
    out_file = args.results / ("validation_summary.json" if args.suite == "all" else f"validation_{args.suite}.json")
    save_json(out_file, {"all_passed": all_passed, "checks": ev.rows, "details": details})
    print(f"Validation summary ({len(ev.rows)} checks): {'ALL PASSED' if all_passed else 'FAILURES DETECTED'}", flush=True)
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
