"""Bayesian Optimization wrapper using bayesian-optimization (bayes_opt) and Matern-5/2 GP."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
from bayes_opt import BayesianOptimization
from bayes_opt.acquisition import UpperConfidenceBound
from sklearn.gaussian_process.kernels import Matern

from model import ACTIVATIONS, normalize_activation

MIN_BATCH = 16
MAX_BATCH = 1024


@dataclass(frozen=True)
class BOConfig:
    """Configuration for Bayesian Optimization over (batch_size, activation)."""

    init_points: int = 6
    n_iter: int = 24
    kappa: float = 2.576
    gp_alpha: float = 1e-4
    normalize_y: bool = True
    n_restarts_optimizer: int = 5
    scale: str = "log2"
    encoding: str = "per_act_1d"
    seed: int = 1668


def decode_bo_params(
    batch_param: float,
    act_weights_or_code: tuple[float, float, float] | float | str,
    scale: str = "log2",
    encoding: str = "per_act_1d",
) -> tuple[int, str]:
    """Decode continuous/per-activation BO parameters into valid (batch_size, activation)."""
    if scale == "log2":
        raw_b = 2.0 ** float(batch_param)
    elif scale == "linear":
        raw_b = float(batch_param)
    else:
        raise ValueError(f"Unsupported BO scale {scale!r}; expected 'log2' or 'linear'")
    batch_size = int(max(MIN_BATCH, min(MAX_BATCH, round(raw_b))))

    if encoding == "per_act_1d":
        if isinstance(act_weights_or_code, str):
            return batch_size, normalize_activation(act_weights_or_code)
        idx = int(max(0, min(len(ACTIVATIONS) - 1, int(round(float(act_weights_or_code))))))  # type: ignore[arg-type]
        return batch_size, ACTIVATIONS[idx]
    if encoding == "onehot":
        w = tuple(float(v) for v in act_weights_or_code)  # type: ignore[arg-type]
        if len(w) != len(ACTIVATIONS):
            raise ValueError(f"Expected {len(ACTIVATIONS)} one-hot weights, got {len(w)}")
        act_idx = int(np.argmax(w))
    elif encoding == "scalar2d":
        act_idx = int(max(0, min(len(ACTIVATIONS) - 1, int(np.floor(float(act_weights_or_code))))))  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unsupported BO encoding {encoding!r}; expected 'per_act_1d', 'onehot', or 'scalar2d'")
    return batch_size, ACTIVATIONS[act_idx]


def _extract_length_scale(kernel) -> list[float] | float | None:
    params = kernel.get_params()
    for key in ("length_scale",):
        if key in params:
            val = np.asarray(params[key], dtype=float)
            return float(val) if val.ndim == 0 else [float(v) for v in val.ravel()]
    for key, raw in params.items():
        if key.endswith("length_scale"):
            val = np.asarray(raw, dtype=float)
            return float(val) if val.ndim == 0 else [float(v) for v in val.ravel()]
    return None


def run_bayesian_optimization(
    evaluate_fn: Callable[[int, str], dict],
    config: BOConfig = BOConfig(),
    verbose: bool = True,
) -> dict:
    """Run Bayesian Optimization using Matern(nu=2.5), UCB, and per-activation 1D or joint GPs."""
    if config.scale not in {"log2", "linear"}:
        raise ValueError(f"Unsupported BO scale {config.scale!r}")
    if config.encoding not in {"per_act_1d", "onehot", "scalar2d"}:
        raise ValueError(f"Unsupported BO encoding {config.encoding!r}")
    if config.encoding == "per_act_1d":
        return _run_per_activation_bo(evaluate_fn, config, verbose=verbose)
    return _run_joint_bo(evaluate_fn, config, verbose=verbose)


def _run_per_activation_bo(
    evaluate_fn: Callable[[int, str], dict],
    config: BOConfig,
    verbose: bool = True,
) -> dict:
    """Instantiate three independent 1D Matern-5/2 GPs (one per activation) and select max-UCB."""
    batch_key = "log2_batch" if config.scale == "log2" else "batch_size"
    bounds = (4.0, 10.0) if config.scale == "log2" else (float(MIN_BATCH), float(MAX_BATCH))
    pbounds = {batch_key: bounds}

    optimizers: dict[str, BayesianOptimization] = {}
    for idx, act in enumerate(ACTIVATIONS):
        act_seed = int(np.random.default_rng(np.random.SeedSequence([config.seed, 30 + idx])).integers(0, 2**31 - 1))
        acq = UpperConfidenceBound(kappa=config.kappa, random_state=act_seed)
        opt = BayesianOptimization(
            f=lambda **_: 0.0,
            pbounds=pbounds,
            acquisition_function=acq,
            random_state=act_seed,
            verbose=0,
            allow_duplicate_points=True,
        )
        opt.set_gp_params(
            kernel=Matern(nu=2.5),
            normalize_y=config.normalize_y,
            alpha=config.gp_alpha,
            n_restarts_optimizer=config.n_restarts_optimizer,
        )
        optimizers[act] = opt

    init_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 20]))
    iterations: list[dict] = []
    progress_lines: list[str] = []
    best_so_far = -float("inf")

    header = (
        f"| {'iter':>4} | {'phase':>4} | {'target':>8} | {batch_key:>10} | "
        f"{'batch':>5} | {'act':>7} | {'ucb':>7} | {'best':>8} | {'sec':>6} |"
    )
    divider = "-" * len(header)
    if verbose:
        print(divider, flush=True)
        print(header, flush=True)
        print(divider, flush=True)
    progress_lines.extend([divider, header, divider])

    def record_eval(
        step: int,
        phase: str,
        b_val: float,
        act: str,
        ucb_map: dict[str, float] | None,
    ) -> None:
        nonlocal best_so_far
        batch_size, activation = decode_bo_params(b_val, act, scale=config.scale, encoding="per_act_1d")
        meta = evaluate_fn(batch_size, activation)
        target = float(meta["val_f1"])
        best_so_far = max(best_so_far, target)
        optimizers[activation].register(params={batch_key: float(b_val)}, target=target)

        chosen_ucb = float(ucb_map[activation]) if ucb_map is not None else float("nan")
        row: dict[str, object] = {
            "iter": step,
            "phase": phase,
            "target": target,
            "best_so_far": best_so_far,
            batch_key: float(b_val),
            "batch_size": batch_size,
            "activation": activation,
            "chosen_ucb": None if ucb_map is None else chosen_ucb,
            "ucb_candidates": ucb_map,
            "epochs_run": meta.get("epochs_run"),
            "best_epoch": meta.get("best_epoch"),
            "converged": meta.get("converged"),
            "elapsed_seconds": float(meta.get("elapsed_seconds", 0.0)),
            "from_cache": bool(meta.get("from_cache", False)),
        }
        iterations.append(row)
        ucb_str = f"{chosen_ucb:>7.4f}" if ucb_map is not None else f"{'init':>7s}"
        line = (
            f"| {step:>4} | {phase:>4} | {target:>8.5f} | {b_val:>10.4f} | "
            f"{batch_size:>5d} | {activation:>7s} | {ucb_str} | {best_so_far:>8.5f} | {row['elapsed_seconds']:>6.2f} |"
        )
        progress_lines.append(line)
        if verbose:
            print(line, flush=True)

    # Balanced round-robin initialization (2 points per activation when init_points == 6).
    for step in range(1, config.init_points + 1):
        act = ACTIVATIONS[(step - 1) % len(ACTIVATIONS)]
        b_val = float(init_rng.uniform(bounds[0], bounds[1]))
        record_eval(step, "init", b_val, act, ucb_map=None)

    for offset in range(1, config.n_iter + 1):
        step = config.init_points + offset
        cand_x: dict[str, float] = {}
        cand_ucb: dict[str, float] = {}
        empty_acts = [a for a in ACTIVATIONS if len(optimizers[a]._space) == 0]
        if empty_acts:
            chosen_act = empty_acts[0]
            chosen_b = float(init_rng.uniform(bounds[0], bounds[1]))
            record_eval(step, "init", chosen_b, chosen_act, ucb_map=None)
            continue

        for act in ACTIVATIONS:
            opt = optimizers[act]
            cand = opt.suggest()
            b_cand = float(cand[batch_key])
            mu, std = opt._gp.predict(np.array([[b_cand]], dtype=float), return_std=True)
            cand_x[act] = b_cand
            cand_ucb[act] = float(mu[0] + config.kappa * std[0])

        chosen_act = max(ACTIVATIONS, key=lambda a: (cand_ucb[a], -ACTIVATIONS.index(a)))
        record_eval(step, "bo", cand_x[chosen_act], chosen_act, ucb_map=cand_ucb)

    progress_lines.append(divider)
    if verbose:
        print(divider, flush=True)

    best_row = max(iterations, key=lambda r: (float(r["target"]), -int(r["iter"])))
    gp_slices = _sample_gp_posterior_per_act(optimizers, config.scale)
    length_scales = {act: sl.get("length_scale") for act, sl in gp_slices.items()}

    selected = {
        "batch_size": best_row["batch_size"],
        "activation": best_row["activation"],
        "val_f1": best_row["target"],
        "best_iter": best_row["iter"],
        batch_key: best_row[batch_key],
    }
    return {
        "config": asdict(config),
        "pbounds": {batch_key: list(bounds), "activation": list(ACTIVATIONS)},
        "iterations": iterations,
        "progress_table": "\n".join(progress_lines),
        "selected": selected,
        "gp_slices": gp_slices,
        "gp_length_scale": length_scales,
    }


def _run_joint_bo(
    evaluate_fn: Callable[[int, str], dict],
    config: BOConfig,
    verbose: bool = True,
) -> dict:
    """Run legacy joint 2D/4D Matern(nu=2.5) BO baseline (for scalar2d / 4D 1-hot ablations)."""

    batch_key = "log2_batch" if config.scale == "log2" else "batch_size"
    pbounds: dict[str, tuple[float, float]] = {
        batch_key: (4.0, 10.0) if config.scale == "log2" else (float(MIN_BATCH), float(MAX_BATCH)),
    }
    if config.encoding == "onehot":
        pbounds.update({"w_relu": (0.0, 1.0), "w_sigmoid": (0.0, 1.0), "w_tanh": (0.0, 1.0)})
    else:
        pbounds["act_code"] = (0.0, 3.0)

    iterations: list[dict] = []
    progress_lines: list[str] = []
    best_so_far = -float("inf")

    act_cols_header = f"{'w_relu':>6} {'w_sig':>6} {'w_tanh':>6}" if config.encoding == "onehot" else f"{'act_code':>8}"
    header = (
        f"| {'iter':>4} | {'target':>8} | {act_cols_header} | {batch_key:>10} | "
        f"{'batch':>5} | {'act':>7} | {'best':>8} | {'sec':>6} |"
    )
    divider = "-" * len(header)
    if verbose:
        print(divider, flush=True)
        print(header, flush=True)
        print(divider, flush=True)
    progress_lines.extend([divider, header, divider])

    def objective(**kwargs: float) -> float:
        nonlocal best_so_far
        b_val = float(kwargs[batch_key])
        if config.encoding == "onehot":
            weights = (float(kwargs["w_relu"]), float(kwargs["w_sigmoid"]), float(kwargs["w_tanh"]))
            batch_size, activation = decode_bo_params(b_val, weights, scale=config.scale, encoding="onehot")
        else:
            a_val = float(kwargs["act_code"])
            batch_size, activation = decode_bo_params(b_val, a_val, scale=config.scale, encoding="scalar2d")

        meta = evaluate_fn(batch_size, activation)
        target = float(meta["val_f1"])
        best_so_far = max(best_so_far, target)
        step = len(iterations) + 1
        phase = "init" if step <= config.init_points else "bo"

        row: dict[str, object] = {
            "iter": step,
            "phase": phase,
            "target": target,
            "best_so_far": best_so_far,
            batch_key: b_val,
            "batch_size": batch_size,
            "activation": activation,
            "epochs_run": meta.get("epochs_run"),
            "best_epoch": meta.get("best_epoch"),
            "converged": meta.get("converged"),
            "elapsed_seconds": float(meta.get("elapsed_seconds", 0.0)),
            "from_cache": bool(meta.get("from_cache", False)),
        }
        if config.encoding == "onehot":
            row.update(w_relu=weights[0], w_sigmoid=weights[1], w_tanh=weights[2])
            act_str = f"{weights[0]:>6.3f} {weights[1]:>6.3f} {weights[2]:>6.3f}"
        else:
            row["act_code"] = a_val
            act_str = f"{a_val:>8.4f}"

        iterations.append(row)
        line = (
            f"| {step:>4} | {target:>8.5f} | {act_str} | {b_val:>10.4f} | "
            f"{batch_size:>5d} | {activation:>7s} | {best_so_far:>8.5f} | {row['elapsed_seconds']:>6.2f} |"
        )
        progress_lines.append(line)
        if verbose:
            print(line, flush=True)
        return target

    acq = UpperConfidenceBound(kappa=config.kappa, random_state=config.seed)
    optimizer = BayesianOptimization(
        f=objective,
        pbounds=pbounds,
        acquisition_function=acq,
        random_state=config.seed,
        verbose=0,
        allow_duplicate_points=True,
    )
    optimizer.set_gp_params(
        kernel=Matern(nu=2.5),
        normalize_y=config.normalize_y,
        alpha=config.gp_alpha,
        n_restarts_optimizer=config.n_restarts_optimizer,
    )
    optimizer.maximize(init_points=config.init_points, n_iter=config.n_iter)
    progress_lines.append(divider)
    if verbose:
        print(divider, flush=True)

    best_row = max(iterations, key=lambda r: (float(r["target"]), -int(r["iter"])))
    gp_slices = _sample_gp_posterior(optimizer, config.scale, config.encoding)
    length_scale = _extract_length_scale(optimizer._gp.kernel_) if hasattr(optimizer, "_gp") and hasattr(optimizer._gp, "kernel_") else None

    selected = {
        "batch_size": best_row["batch_size"],
        "activation": best_row["activation"],
        "val_f1": best_row["target"],
        "best_iter": best_row["iter"],
        batch_key: best_row[batch_key],
    }
    if config.encoding == "onehot":
        selected.update(w_relu=best_row["w_relu"], w_sigmoid=best_row["w_sigmoid"], w_tanh=best_row["w_tanh"])
    else:
        selected["act_code"] = best_row["act_code"]

    return {
        "config": asdict(config),
        "pbounds": {k: list(v) for k, v in pbounds.items()},
        "iterations": iterations,
        "progress_table": "\n".join(progress_lines),
        "selected": selected,
        "gp_slices": gp_slices,
        "gp_length_scale": length_scale,
    }


def _sample_gp_posterior_per_act(
    optimizers: dict[str, BayesianOptimization],
    scale: str,
    grid_n: int = 120,
) -> dict:
    """Refit each independent 1D activation GP on all its points and evaluate posterior mean/std."""
    batch_grid = np.linspace(4.0, 10.0, grid_n) if scale == "log2" else np.linspace(float(MIN_BATCH), float(MAX_BATCH), grid_n)
    b_values = (2.0 ** batch_grid) if scale == "log2" else batch_grid
    slices = {}
    for act, opt in optimizers.items():
        if len(opt._space) == 0:
            slices[act] = {"batch_values": [float(v) for v in b_values], "mean": [0.0] * grid_n, "std": [0.0] * grid_n, "length_scale": None}
            continue
        opt._gp.fit(opt._space.params, opt._space.target)
        mean, std = opt._gp.predict(batch_grid[:, None], return_std=True)
        slices[act] = {
            "batch_values": [float(v) for v in b_values],
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
            "length_scale": _extract_length_scale(opt._gp.kernel_),
        }
    return slices


def _sample_gp_posterior(
    optimizer: BayesianOptimization,
    scale: str,
    encoding: str,
    grid_n: int = 120,
) -> dict:
    """Evaluate fitted GP posterior mean and std across each activation slice."""
    if not hasattr(optimizer, "_gp") or not hasattr(optimizer._gp, "X_train_"):
        return {}
    batch_grid = np.linspace(4.0, 10.0, grid_n) if scale == "log2" else np.linspace(float(MIN_BATCH), float(MAX_BATCH), grid_n)
    b_values = (2.0 ** batch_grid) if scale == "log2" else batch_grid

    ordered_keys = list(optimizer._space.keys)
    batch_key = "log2_batch" if scale == "log2" else "batch_size"
    one_hot_map = {"RELU": "w_relu", "sigmoid": "w_sigmoid", "tanh": "w_tanh"}

    slices = {}
    for idx, act in enumerate(ACTIVATIONS):
        cols = []
        for k in ordered_keys:
            if k == batch_key:
                cols.append(batch_grid)
            elif encoding == "onehot":
                cols.append(np.ones(grid_n) if k == one_hot_map[act] else np.zeros(grid_n))
            else:
                cols.append(np.full(grid_n, idx + 0.5))
        grid_x = np.column_stack(cols)
        mean, std = optimizer._gp.predict(grid_x, return_std=True)
        slices[act] = {
            "batch_values": [float(v) for v in b_values],
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
        }
    return slices
