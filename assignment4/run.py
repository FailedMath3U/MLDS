"""Run Phase 1-3 CNN GA, Bayesian Optimization, multi-seed comparison, and checkpoint freezing."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform

import numpy as np
import torch

from bo import BOConfig, run_bayesian_optimization
from data import DEFAULT_DATA_DIR, development, save_json, sha256
from ga import GAConfig, GENE_LENGTH, run_genetic_algorithm
from model import ACTIVATIONS, configure_device
from trainer import CandidateEvaluator, DeviceDataset, TrainConfig, train_full_development


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def env_metadata(device: torch.device) -> dict:
    meta = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "device": str(device),
    }
    if device.type == "cuda":
        idx = 0 if device.index is None else device.index
        meta["gpu_name"] = torch.cuda.get_device_name(idx)
        meta["gpu_capability"] = list(torch.cuda.get_device_capability(idx))
    return meta


def save_checkpoint(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _unique_compute_seconds(records: list[dict]) -> float:
    seen: set[tuple[int, str]] = set()
    total = 0.0
    for r in records:
        key = (int(r["batch_size"]), str(r["activation"]))
        if key not in seen:
            seen.add(key)
            total += float(r.get("elapsed_seconds", 0.0))
    return float(total)


def anytime_metrics(
    records: list[dict],
    budget: int = 30,
    thresholds: tuple[float, ...] = (0.990, 0.995, 0.996),
) -> dict:
    """Compute equal-budget anytime convergence metrics (AUBC, threshold evaluations, unique reach)."""
    seq = records[:budget]
    if not seq:
        return {}
    targets = [float(r["target"]) for r in seq]
    best_curve = np.maximum.accumulate(targets).tolist()

    unique_seen: set[tuple[int, str]] = set()
    out: dict[str, object] = {
        "budget": len(seq),
        "aubc": float(np.mean(best_curve)),
        "aubc_post_init": float(np.mean(best_curve[6:])) if len(best_curve) > 6 else None,
        "best_at_15": float(best_curve[14]) if len(best_curve) >= 15 else None,
        "best_at_budget": float(best_curve[-1]),
    }
    for thr in thresholds:
        tag = f"{thr:.3f}".replace(".", "_")
        first_q = None
        first_uniq = None
        cum_sec = 0.0
        sec_to_thr = None
        seen_for_thr: set[tuple[int, str]] = set()
        for idx, r in enumerate(seq, start=1):
            key = (int(r["batch_size"]), str(r["activation"]))
            if key not in seen_for_thr:
                seen_for_thr.add(key)
                cum_sec += float(r.get("elapsed_seconds", 0.0))
            if float(r["target"]) >= thr:
                first_q = idx
                first_uniq = len(seen_for_thr)
                sec_to_thr = float(cum_sec)
                break
        out[f"evals_to_{tag}"] = first_q
        out[f"unique_to_{tag}"] = first_uniq
        out[f"sec_to_{tag}"] = sec_to_thr

    for r in seq:
        unique_seen.add((int(r["batch_size"]), str(r["activation"])))
    out["unique_in_budget"] = len(unique_seen)
    return out


def run_random_baseline(evaluator: CandidateEvaluator, budget: int, seed: int) -> dict:
    """Run matched-budget uniform random search over (log2(B), activation)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 99]))
    records = []
    best_so_far = -float("inf")
    for step in range(1, budget + 1):
        b = int(max(16, min(1024, round(2.0 ** float(rng.uniform(4.0, 10.0))))))
        act = ACTIVATIONS[int(rng.integers(0, len(ACTIVATIONS)))]
        meta = evaluator.evaluate(b, act)
        best_so_far = max(best_so_far, meta["val_f1"])
        records.append(
            {
                "iter": step,
                "batch_size": b,
                "activation": act,
                "target": meta["val_f1"],
                "val_f1": meta["val_f1"],
                "best_so_far": best_so_far,
                "elapsed_seconds": meta.get("elapsed_seconds", 0.0),
                "from_cache": meta.get("from_cache", False),
            }
        )
    best_row = max(records, key=lambda r: (r["target"], -r["iter"]))
    return {"iterations": records, "selected": best_row, "evaluator": evaluator.stats()}


def run_single(
    method: str,
    data_dir: Path,
    results_dir: Path,
    train_cfg: TrainConfig,
    ga_cfg: GAConfig,
    bo_cfg: BOConfig,
    final_epochs: int = 60,
    use_cache: bool = True,
    device_pref: str = "auto",
) -> dict:
    """Execute GA, BO, or both on development split, then retrain winners on full dev set."""
    device = configure_device(device_pref)
    split = development(data_dir, seed=train_cfg.seed)
    save_json(results_dir / "split.json", split.manifest)
    bundle = DeviceDataset(
        split.train_x,
        split.train_y,
        split.val_x,
        split.val_y,
        device=device,
        normalize=train_cfg.normalize,
    )
    cache_db = (results_dir / "eval_cache.db") if use_cache else None

    outputs = {
        "environment": env_metadata(device),
        "split_sha256": split.manifest["split_sha256"],
        "search_norm_stats": {"mean": bundle.norm_mean, "std": bundle.norm_std},
    }

    if method in {"ga", "all"}:
        print("=== Running Genetic Algorithm ===", flush=True)
        ga_eval = CandidateEvaluator(
            bundle,
            train_cfg,
            use_cache=use_cache,
            cache_db=cache_db,
            namespace=f"ga_{ga_cfg.batch_scale}_gray{int(ga_cfg.gray_code)}_{ga_cfg.act_repair}_{train_cfg.arch}_s{train_cfg.seed}",
        )
        ga_res = run_genetic_algorithm(ga_eval.evaluate, config=ga_cfg, verbose=True)
        ga_res["evaluator"] = ga_eval.stats()
        ga_res["anytime_at_30"] = anytime_metrics(ga_res["eval_trajectory"], budget=30)
        ga_res["anytime_full"] = anytime_metrics(ga_res["eval_trajectory"], budget=len(ga_res["eval_trajectory"]))
        ga_res["unique_compute_seconds"] = _unique_compute_seconds(ga_res["eval_trajectory"])
        ga_res["environment"] = outputs["environment"]
        ga_res["split_sha256"] = outputs["split_sha256"]
        ga_res["search_norm_stats"] = outputs["search_norm_stats"]
        save_json(results_dir / "ga_history.json", ga_res)

        sel = ga_res["selected"]
        retrain_cfg = replace(train_cfg, max_epochs=final_epochs, patience=0)
        retrain = train_full_development(
            split.full_x,
            split.full_y,
            sel["batch_size"],
            sel["activation"],
            retrain_cfg,
            device=device,
        )
        ckpt_path = results_dir / "ga_final.pt"
        save_checkpoint(
            ckpt_path,
            {
                "method": "ga",
                "selected": sel,
                "train_config": asdict(retrain_cfg),
                "split_sha256": split.manifest["split_sha256"],
                "metrics": retrain["metrics"],
                "state": retrain["state"],
            },
        )
        save_json(
            results_dir / "ga_retrain.json",
            {**retrain["metrics"], "selected": sel, "checkpoint_sha256": sha256(ckpt_path)},
        )
        outputs["ga"] = ga_res

    if method in {"bo", "all"}:
        print("=== Running Bayesian Optimization ===", flush=True)
        bo_eval = CandidateEvaluator(
            bundle,
            train_cfg,
            use_cache=use_cache,
            cache_db=cache_db,
            namespace=f"bo_{bo_cfg.encoding}_{bo_cfg.scale}_{train_cfg.arch}_s{train_cfg.seed}",
        )
        bo_res = run_bayesian_optimization(bo_eval.evaluate, config=bo_cfg, verbose=True)
        bo_res["evaluator"] = bo_eval.stats()
        bo_res["anytime_at_30"] = anytime_metrics(bo_res["iterations"], budget=len(bo_res["iterations"]))
        bo_res["unique_compute_seconds"] = _unique_compute_seconds(bo_res["iterations"])
        bo_res["environment"] = outputs["environment"]
        bo_res["split_sha256"] = outputs["split_sha256"]
        bo_res["search_norm_stats"] = outputs["search_norm_stats"]
        save_json(results_dir / "bo_history.json", bo_res)

        sel = bo_res["selected"]
        retrain_cfg = replace(train_cfg, max_epochs=final_epochs, patience=0)
        retrain = train_full_development(
            split.full_x,
            split.full_y,
            sel["batch_size"],
            sel["activation"],
            retrain_cfg,
            device=device,
        )
        ckpt_path = results_dir / "bo_final.pt"
        save_checkpoint(
            ckpt_path,
            {
                "method": "bo",
                "selected": sel,
                "train_config": asdict(retrain_cfg),
                "split_sha256": split.manifest["split_sha256"],
                "metrics": retrain["metrics"],
                "state": retrain["state"],
            },
        )
        save_json(
            results_dir / "bo_retrain.json",
            {**retrain["metrics"], "selected": sel, "checkpoint_sha256": sha256(ckpt_path)},
        )
        outputs["bo"] = bo_res

    return outputs


def run_multiseed_comparison(
    seeds: list[int],
    data_dir: Path,
    results_dir: Path,
    train_cfg: TrainConfig,
    ga_cfg: GAConfig,
    bo_cfg: BOConfig,
    use_cache: bool = True,
    device_pref: str = "auto",
) -> dict:
    """Compare GA, BO (log2 1-hot), and matched-budget Random Search across multiple seeds."""
    device = configure_device(device_pref)
    split = development(data_dir, seed=train_cfg.seed)
    bundle = DeviceDataset(
        split.train_x,
        split.train_y,
        split.val_x,
        split.val_y,
        device=device,
        normalize=train_cfg.normalize,
    )
    cache_db = (results_dir / "eval_cache.db") if use_cache else None

    budget = bo_cfg.init_points + bo_cfg.n_iter
    rows = []
    for seed in seeds:
        print(f"=== Multi-seed stability check: seed={seed} ===", flush=True)
        t_cfg = replace(train_cfg, seed=seed)
        g_ev = CandidateEvaluator(
            bundle,
            t_cfg,
            use_cache=use_cache,
            cache_db=cache_db,
            namespace=f"ga_{ga_cfg.batch_scale}_gray{int(ga_cfg.gray_code)}_{ga_cfg.act_repair}_{train_cfg.arch}_s{seed}",
        )
        g_res = run_genetic_algorithm(g_ev.evaluate, config=replace(ga_cfg, seed=seed), verbose=False)

        b_ev = CandidateEvaluator(
            bundle,
            t_cfg,
            use_cache=use_cache,
            cache_db=cache_db,
            namespace=f"bo_{bo_cfg.encoding}_{bo_cfg.scale}_{train_cfg.arch}_s{seed}",
        )
        b_res = run_bayesian_optimization(b_ev.evaluate, config=replace(bo_cfg, seed=seed), verbose=False)

        r_ev = CandidateEvaluator(
            bundle, t_cfg, use_cache=use_cache, cache_db=cache_db, namespace=f"rand_{train_cfg.arch}_s{seed}"
        )
        r_res = run_random_baseline(r_ev, budget=budget, seed=seed)

        ga_best30 = float(max(r["target"] for r in g_res["eval_trajectory"][:budget]))
        rows.append(
            {
                "seed": seed,
                "ga": {
                    "selected": g_res["selected"],
                    "global_best": g_res["global_best"],
                    "global_best_aged_out": g_res["global_best_aged_out"],
                    "best_at_30": ga_best30,
                    "gen_mean_trajectory": [h["mean_fitness"] for h in g_res["history"]],
                    "gen_max_trajectory": [h["max_fitness"] for h in g_res["history"]],
                    "best_trajectory_30": [r["best_so_far"] for r in g_res["eval_trajectory"][:budget]],
                    "anytime_30": anytime_metrics(g_res["eval_trajectory"], budget=budget),
                    "anytime_full": anytime_metrics(g_res["eval_trajectory"], budget=len(g_res["eval_trajectory"])),
                    "unique_compute_seconds": _unique_compute_seconds(g_res["eval_trajectory"]),
                    "evaluator": g_ev.stats(),
                },
                "bo": {
                    "selected": b_res["selected"],
                    "best_trajectory": [it["best_so_far"] for it in b_res["iterations"]],
                    "anytime_30": anytime_metrics(b_res["iterations"], budget=budget),
                    "unique_compute_seconds": _unique_compute_seconds(b_res["iterations"]),
                    "evaluator": b_ev.stats(),
                },
                "random": {
                    "selected": r_res["selected"],
                    "best_trajectory": [it["best_so_far"] for it in r_res["iterations"]],
                    "anytime_30": anytime_metrics(r_res["iterations"], budget=budget),
                    "unique_compute_seconds": _unique_compute_seconds(r_res["iterations"]),
                    "evaluator": r_ev.stats(),
                },
            }
        )

    def _agg(values: list[float]) -> dict:
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "sd_sample": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "sd_pop": float(np.std(arr, ddof=0)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    agg = {
        "ga_last": _agg([r["ga"]["selected"]["val_f1"] for r in rows]),
        "ga_peak": _agg([r["ga"]["global_best"]["val_f1"] for r in rows]),
        "ga_at_30": _agg([r["ga"]["best_at_30"] for r in rows]),
        "bo": _agg([r["bo"]["selected"]["val_f1"] for r in rows]),
        "random": _agg([r["random"]["selected"].get("val_f1", r["random"]["selected"]["target"]) for r in rows]),
        "aubc_30": {
            "ga": _agg([r["ga"]["anytime_30"]["aubc"] for r in rows]),
            "bo": _agg([r["bo"]["anytime_30"]["aubc"] for r in rows]),
            "random": _agg([r["random"]["anytime_30"]["aubc"] for r in rows]),
        },
        "evals_to_0_995": {
            "ga": [r["ga"]["anytime_30"]["evals_to_0_995"] for r in rows],
            "bo": [r["bo"]["anytime_30"]["evals_to_0_995"] for r in rows],
            "random": [r["random"]["anytime_30"]["evals_to_0_995"] for r in rows],
        },
        "evals_to_0_996": {
            "ga": [r["ga"]["anytime_full"]["evals_to_0_996"] for r in rows],
            "bo": [r["bo"]["anytime_30"]["evals_to_0_996"] for r in rows],
            "random": [r["random"]["anytime_30"]["evals_to_0_996"] for r in rows],
        },
    }
    summary = {"seeds": seeds, "budget": budget, "split_sha256": split.manifest["split_sha256"], "summary": agg, "runs": rows}
    save_json(results_dir / "multiseed.json", summary)
    return summary


def freeze_selection(results_dir: Path) -> dict:
    """Freeze selected GA and BO final checkpoints before opening held-out test data."""
    split = read_json(results_dir / "split.json")
    targets = []
    for method in ("ga", "bo"):
        retrain = read_json(results_dir / f"{method}_retrain.json")
        ckpt = results_dir / f"{method}_final.pt"
        if sha256(ckpt) != retrain["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for {ckpt}")
        targets.append(
            {
                "method": method,
                "checkpoint": ckpt.name,
                "checkpoint_sha256": retrain["checkpoint_sha256"],
                "selected": retrain["selected"],
                "final_train_f1": retrain["final_train_f1"],
                "epochs_run": retrain["epochs_run"],
                "norm_mean": retrain.get("norm_mean", 0.0),
                "norm_std": retrain.get("norm_std", 1.0),
            }
        )
    manifest = {"split_sha256": split["split_sha256"], "targets": targets}
    save_json(results_dir / "frozen.json", manifest)
    print(f"Froze {len(targets)} checkpoints in {results_dir / 'frozen.json'}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["ga", "bo", "all", "multiseed", "freeze"], default="all")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results", type=Path, default=Path("results_cnn"))
    parser.add_argument("--arch", choices=["cnn", "mlp"], default="cnn")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--no-nesterov", action="store_true")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--clip-grad", type=float, default=5.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=45)
    parser.add_argument("--final-epochs", type=int, default=60)
    parser.add_argument("--min-epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--tol", type=float, default=5e-4)
    parser.add_argument("--early-stop-metric", choices=["val_f1", "val_loss"], default="val_f1")
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--offspring", type=int, default=6)
    parser.add_argument("--crossover-rate", type=float, default=0.80)
    parser.add_argument("--bit-mut", type=float, default=1.0 / GENE_LENGTH)
    parser.add_argument("--roulette-scaling", choices=["proportional", "linear"], default="linear")
    parser.add_argument("--stagger-age", action="store_true")
    parser.add_argument("--ga-batch-scale", choices=["log2", "linear"], default="log2")
    parser.add_argument("--ga-binary", action="store_true", help="Disable Gray coding on GA batch bits")
    parser.add_argument("--ga-repair", choices=["uniform", "mod3"], default="uniform")
    parser.add_argument("--bo-init", type=int, default=6)
    parser.add_argument("--bo-iter", type=int, default=24)
    parser.add_argument("--bo-scale", choices=["log2", "linear"], default="log2")
    parser.add_argument("--bo-encoding", choices=["per_act_1d", "onehot", "scalar2d"], default="per_act_1d")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=1668)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1668, 2026, 42])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    train_cfg = TrainConfig(
        arch=args.arch,
        lr=args.lr,
        momentum=args.momentum,
        nesterov=not args.no_nesterov,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        clip_grad=args.clip_grad,
        dropout=args.dropout,
        augment=not args.no_augment,
        normalize=not args.no_normalize,
        max_epochs=args.max_epochs,
        min_epochs=args.min_epochs,
        patience=args.patience,
        tol=args.tol,
        early_stop_metric=args.early_stop_metric,
        seed=args.seed,
    )
    ga_cfg = GAConfig(
        population_size=args.pop_size,
        generations=args.generations,
        offspring_per_gen=args.offspring,
        crossover_rate=args.crossover_rate,
        bit_mutation_rate=args.bit_mut,
        roulette_scaling=args.roulette_scaling,
        staggered_init_ages=args.stagger_age,
        batch_scale=args.ga_batch_scale,
        gray_code=not args.ga_binary,
        act_repair=args.ga_repair,
        seed=args.seed,
    )
    bo_cfg = BOConfig(
        init_points=args.bo_init,
        n_iter=args.bo_iter,
        scale=args.bo_scale,
        encoding=args.bo_encoding,
        seed=args.seed,
    )
    use_cache = not args.no_cache

    if args.stage in {"ga", "bo", "all"}:
        run_single(
            args.stage,
            args.data_dir,
            args.results,
            train_cfg,
            ga_cfg,
            bo_cfg,
            final_epochs=args.final_epochs,
            use_cache=use_cache,
            device_pref=args.device,
        )
    elif args.stage == "multiseed":
        run_multiseed_comparison(
            args.seeds,
            args.data_dir,
            args.results,
            train_cfg,
            ga_cfg,
            bo_cfg,
            use_cache=use_cache,
            device_pref=args.device,
        )
    elif args.stage == "freeze":
        freeze_selection(args.results)


if __name__ == "__main__":
    main()
