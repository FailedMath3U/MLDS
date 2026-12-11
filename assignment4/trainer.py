"""High-performance deterministic SGD trainer, GPU augmentation, and persistent cache."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from metrics import classification_summary, torch_macro_f1
from model import build_model, normalize_activation

MIN_BATCH = 16
MAX_BATCH = 1024
CACHE_VERSION = 2


@dataclass(frozen=True)
class TrainConfig:
    """Fixed SGD training hyperparameters for evaluating (batch_size, activation)."""

    arch: str = "cnn"
    lr: float = 0.05
    momentum: float = 0.9
    nesterov: bool = True
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    clip_grad: float = 5.0
    dropout: float = 0.2
    augment: bool = True
    rot_deg: float = 10.0
    shift_frac: float = 0.08
    padding_mode: str = "border"
    normalize: bool = True
    max_epochs: int = 45
    min_epochs: int = 12
    patience: int = 6
    tol: float = 5e-4
    early_stop_metric: str = "val_f1"
    min_converge_f1: float = 0.90
    use_cosine: bool = True
    eta_min: float = 1e-4
    seed: int = 1668
    num_classes: int = 10
    allow_unbounded_batch: bool = False


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/GPU RNGs and enforce deterministic CUDA kernels."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_pixel_stats(images: np.ndarray) -> tuple[float, float]:
    """Compute scalar pixel mean and guarded std strictly from a split array."""
    arr = np.asarray(images, dtype=np.float32)
    mu = float(arr.mean())
    sigma = max(float(arr.std()), 1e-6)
    return mu, sigma


class DeviceDataset:
    """Preloaded device tensors eliminating DataLoader IPC and normalizing without leakage."""

    def __init__(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        val_x: np.ndarray | None = None,
        val_y: np.ndarray | None = None,
        device: torch.device | str = "cpu",
        normalize: bool = True,
        norm_mean: float | None = None,
        norm_std: float | None = None,
    ):
        self.device = torch.device(device)
        self.normalize = bool(normalize)
        if not self.normalize:
            self.norm_mean, self.norm_std = 0.0, 1.0
        elif norm_mean is not None and norm_std is not None:
            self.norm_mean = float(norm_mean)
            self.norm_std = max(float(norm_std), 1e-6)
        else:
            self.norm_mean, self.norm_std = compute_pixel_stats(train_x)

        raw_train = torch.from_numpy(np.ascontiguousarray(train_x, dtype=np.float32)).to(self.device)
        self.train_x_raw = raw_train
        self.train_x = self.apply_norm(raw_train)
        self.train_y = torch.from_numpy(np.ascontiguousarray(train_y, dtype=np.int64)).to(self.device)

        if val_x is not None and val_y is not None:
            raw_val = torch.from_numpy(np.ascontiguousarray(val_x, dtype=np.float32)).to(self.device)
            self.val_x_raw = raw_val
            self.val_x = self.apply_norm(raw_val)
            self.val_y = torch.from_numpy(np.ascontiguousarray(val_y, dtype=np.int64)).to(self.device)
        else:
            self.val_x_raw = None
            self.val_x = None
            self.val_y = None

    def apply_norm(self, x: torch.Tensor) -> torch.Tensor:
        """Apply precomputed training split mean/std normalization on device."""
        if not self.normalize:
            return x
        return (x - self.norm_mean) / self.norm_std


def validate_batch_size(batch_size: int, allow_unbounded: bool = False) -> int:
    """Ensure batch_size is a valid integer within [16, 1024] unless explicitly relaxed."""
    b = int(batch_size)
    if allow_unbounded:
        if b < 1:
            raise ValueError(f"batch_size must be >= 1, got {b}")
        return b
    if not (MIN_BATCH <= b <= MAX_BATCH):
        raise ValueError(f"batch_size must lie in [{MIN_BATCH}, {MAX_BATCH}], got {b}")
    return b


def augment_digits_gpu(
    x_raw: torch.Tensor,
    gen: torch.Generator,
    rot_deg: float = 10.0,
    shift_frac: float = 0.08,
    padding_mode: str = "border",
) -> torch.Tensor:
    """Apply vectorized digit-preserving affine rotation and translation on raw [0, 1] tensors."""
    n = x_raw.shape[0]
    draws = torch.rand((n, 3), generator=gen, device="cpu").to(x_raw.device)
    angles = (draws[:, 0] * 2.0 - 1.0) * math.radians(float(rot_deg))
    # affine_grid coordinates span [-1, 1] (length 2.0), so image shift_frac scales by 2.0.
    dx = (draws[:, 1] * 2.0 - 1.0) * (2.0 * float(shift_frac))
    dy = (draws[:, 2] * 2.0 - 1.0) * (2.0 * float(shift_frac))
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    theta = torch.zeros((n, 2, 3), device=x_raw.device, dtype=x_raw.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = dx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = dy

    grid = F.affine_grid(theta, (n, 1, x_raw.shape[1], x_raw.shape[2]), align_corners=False)
    warped = F.grid_sample(
        x_raw.unsqueeze(1),
        grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=False,
    )
    return warped.squeeze(1)


@torch.inference_mode()
def evaluate_tensors(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int = 10,
    chunk_size: int = 2048,
) -> tuple[float, float, np.ndarray]:
    """Evaluate macro-F1, mean unsmoothed cross-entropy loss, and predictions on device tensors."""
    model.eval()
    n = len(y)
    preds_parts = []
    loss_sum = 0.0
    for start in range(0, n, chunk_size):
        xb = x[start : start + chunk_size]
        yb = y[start : start + chunk_size]
        logits = model(xb)
        loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
        preds_parts.append(logits.argmax(dim=1))
    preds = torch.cat(preds_parts, dim=0)
    f1 = torch_macro_f1(preds, y, num_classes=num_classes)
    return f1, loss_sum / max(n, 1), preds.cpu().numpy()


def _copy_state_to_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_model(
    bundle: DeviceDataset,
    batch_size: int,
    activation: str,
    config: TrainConfig,
    use_early_stop: bool = True,
    track_history: bool = True,
) -> dict:
    """Train with SGD mini-batches until convergence or max_epochs, restoring best val-F1 weights."""
    b_req = validate_batch_size(batch_size, allow_unbounded=config.allow_unbounded_batch)
    act_name = normalize_activation(activation)
    if config.early_stop_metric not in {"val_f1", "val_loss"}:
        raise ValueError(f"Unsupported early_stop_metric {config.early_stop_metric!r}; expected 'val_f1' or 'val_loss'")
    n_train = len(bundle.train_y)
    if n_train == 0:
        raise ValueError("Cannot train on an empty dataset")
    eff_batch = min(b_req, n_train)

    seed_everything(config.seed)
    t0 = perf_counter()
    model = build_model(
        activation=act_name,
        arch=config.arch,
        seed=config.seed,
        num_classes=config.num_classes,
        dropout=config.dropout,
        device=bundle.device,
    )
    use_nesterov = bool(config.nesterov and config.momentum > 0.0)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        nesterov=use_nesterov,
        weight_decay=config.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.max_epochs, eta_min=config.eta_min
        )
        if config.use_cosine and config.max_epochs > 1
        else None
    )
    gen = torch.Generator(device="cpu").manual_seed(int(config.seed))

    train_f1_hist, train_loss_hist = [], []
    val_f1_hist, val_loss_hist = [], []
    best_val_f1 = -1.0
    best_val_f1_loss = float("inf")
    es_best_val_f1 = -1.0
    es_best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    converged = False
    has_val = bundle.val_x is not None and bundle.val_y is not None
    need_val_eval = has_val and (track_history or (use_early_stop and config.patience > 0))

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen).to(bundle.device)
        x_epoch_raw = bundle.train_x_raw[perm]
        if config.augment:
            x_epoch_raw = augment_digits_gpu(
                x_epoch_raw,
                gen,
                rot_deg=config.rot_deg,
                shift_frac=config.shift_frac,
                padding_mode=config.padding_mode,
            )
        xs = bundle.apply_norm(x_epoch_raw)
        ys = bundle.train_y[perm]

        start = 0
        while start < n_train:
            end = min(start + eff_batch, n_train)
            # Merge a 1-sample trailing remainder into the previous batch to prevent BatchNorm ValueError.
            if n_train - end == 1 and n_train > 1:
                end = n_train
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(
                model(xs[start:end]),
                ys[start:end],
                label_smoothing=float(config.label_smoothing),
            )
            loss.backward()
            if config.clip_grad > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.clip_grad))
            optimizer.step()
            start = end

        if scheduler is not None:
            scheduler.step()

        is_last = epoch == config.max_epochs
        if track_history:
            tr_f1, tr_loss, _ = evaluate_tensors(model, bundle.train_x, bundle.train_y, num_classes=config.num_classes)
            train_f1_hist.append(tr_f1)
            train_loss_hist.append(tr_loss)

        if need_val_eval or (has_val and is_last):
            va_f1, va_loss, _ = evaluate_tensors(model, bundle.val_x, bundle.val_y, num_classes=config.num_classes)
            val_f1_hist.append(va_f1)
            val_loss_hist.append(va_loss)

            if (va_f1 > best_val_f1) or (abs(va_f1 - best_val_f1) <= 1e-12 and va_loss < best_val_f1_loss):
                best_val_f1 = va_f1
                best_val_f1_loss = va_loss
                best_epoch = epoch
                if use_early_stop:
                    best_state = _copy_state_to_cpu(model)

            if use_early_stop and config.patience > 0:
                gate_open = (config.min_converge_f1 <= 0.0) or (best_val_f1 >= config.min_converge_f1)
                if epoch <= config.min_epochs or not gate_open:
                    es_best_val_f1 = max(es_best_val_f1, va_f1)
                    es_best_val_loss = min(es_best_val_loss, va_loss)
                    stale = 0
                else:
                    if config.early_stop_metric == "val_f1":
                        improved = va_f1 > es_best_val_f1 + config.tol
                        if improved:
                            es_best_val_f1 = va_f1
                    else:
                        improved = va_loss < es_best_val_loss - config.tol
                        if improved:
                            es_best_val_loss = va_loss
                    stale = 0 if improved else (stale + 1)
                    if stale >= config.patience:
                        converged = True
                        break

    epochs_run = epoch
    if use_early_stop and has_val and best_state is not None:
        model.load_state_dict({k: v.to(bundle.device) for k, v in best_state.items()})
        cpu_state = best_state
    else:
        cpu_state = _copy_state_to_cpu(model)

    if not track_history:
        tr_f1, tr_loss, _ = evaluate_tensors(model, bundle.train_x, bundle.train_y, num_classes=config.num_classes)
        train_f1_hist.append(tr_f1)
        train_loss_hist.append(tr_loss)

    if bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)
    elapsed = perf_counter() - t0

    result = {
        "batch_size": b_req,
        "effective_batch_size": eff_batch,
        "activation": act_name,
        "norm_mean": float(bundle.norm_mean),
        "norm_std": float(bundle.norm_std),
        "epochs_run": epochs_run,
        "best_epoch": int(best_epoch if best_epoch > 0 else epochs_run),
        "converged": bool(converged or (epochs_run == config.max_epochs)),
        "stopped_early": bool(converged),
        "elapsed_seconds": float(elapsed),
        "train_f1_history": train_f1_hist,
        "train_loss_history": train_loss_hist,
        "final_train_f1": float(train_f1_hist[-1]),
        "final_train_loss": float(train_loss_hist[-1]),
    }
    if has_val:
        result.update(
            val_f1_history=val_f1_hist,
            val_loss_history=val_loss_hist,
            final_val_f1=float(val_f1_hist[-1]),
            best_val_f1=float(max(val_f1_hist)),
            restored_val_f1=float(best_val_f1 if best_state is not None else val_f1_hist[-1]),
            final_val_loss=float(val_loss_hist[-1]),
            best_val_loss=float(min(val_loss_hist)),
        )
    return {"metrics": result, "state": cpu_state}


class EvaluationCache:
    """Persistent SQLite cache keyed by (namespace, config_hash, batch_size, activation)."""

    def __init__(self, db_path: Path | None, namespace: str, config: TrainConfig):
        self.db_path = Path(db_path) if db_path is not None else None
        self.namespace = namespace
        hash_payload = {"cache_version": CACHE_VERSION, "config": asdict(config)}
        self.config_hash = hashlib.sha256(
            json.dumps(hash_payload, sort_keys=True).encode()
        ).hexdigest()[:16]
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS evaluations (
                        namespace TEXT NOT NULL,
                        config_hash TEXT NOT NULL,
                        batch_size INTEGER NOT NULL,
                        activation TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        PRIMARY KEY (namespace, config_hash, batch_size, activation)
                    )
                    """
                )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=30.0)

    def get(self, batch_size: int, activation: str) -> dict | None:
        if self.db_path is None:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT payload FROM evaluations
                WHERE namespace = ? AND config_hash = ? AND batch_size = ? AND activation = ?
                """,
                (self.namespace, self.config_hash, int(batch_size), activation),
            ).fetchone()
        return json.loads(row[0]) if row is not None else None

    def put(self, batch_size: int, activation: str, summary: dict) -> None:
        if self.db_path is None:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluations (namespace, config_hash, batch_size, activation, payload)
                VALUES (?, ?, ?, ?, ?)
                """,
                (self.namespace, self.config_hash, int(batch_size), activation, json.dumps(summary, allow_nan=False)),
            )


class CandidateEvaluator:
    """Deterministic cached black-box evaluator mapping (batch_size, activation) -> validation F1."""

    def __init__(
        self,
        bundle: DeviceDataset,
        config: TrainConfig,
        use_cache: bool = True,
        cache_db: Path | None = None,
        namespace: str = "default",
    ):
        self.bundle = bundle
        self.config = config
        self.use_cache = bool(use_cache)
        self.mem_cache: dict[tuple[int, str], dict] = {}
        self.disk_cache = EvaluationCache(cache_db, namespace, config) if (use_cache and cache_db is not None) else None
        self.total_queries = 0
        self.cache_hits = 0
        self.unique_evaluations = 0
        self.compute_seconds = 0.0

    def evaluate(self, batch_size: int, activation: str) -> dict:
        """Evaluate candidate hyperparameters and return convergence summary metrics."""
        b = validate_batch_size(batch_size, allow_unbounded=self.config.allow_unbounded_batch)
        act = normalize_activation(activation)
        key = (b, act)
        self.total_queries += 1

        if self.use_cache:
            cached = self.mem_cache.get(key)
            if cached is None and self.disk_cache is not None:
                cached = self.disk_cache.get(b, act)
                if cached is not None:
                    self.mem_cache[key] = cached
            if cached is not None:
                self.cache_hits += 1
                out_copy = dict(cached)
                out_copy["from_cache"] = True
                return out_copy

        out = train_model(self.bundle, b, act, self.config, use_early_stop=True, track_history=False)["metrics"]
        self.unique_evaluations += 1
        self.compute_seconds += out["elapsed_seconds"]
        val_score = float(out["restored_val_f1"] if self.config.patience > 0 else out["final_val_f1"])
        summary = {
            "batch_size": b,
            "activation": act,
            "val_f1": val_score,
            "best_val_f1": out["best_val_f1"],
            "final_val_f1": out["final_val_f1"],
            "val_loss": out["final_val_loss"],
            "best_val_loss": out["best_val_loss"],
            "train_f1": out["final_train_f1"],
            "best_epoch": out["best_epoch"],
            "epochs_run": out["epochs_run"],
            "converged": out["converged"],
            "stopped_early": out["stopped_early"],
            "elapsed_seconds": out["elapsed_seconds"],
            "from_cache": False,
        }
        if self.use_cache:
            self.mem_cache[key] = summary
            if self.disk_cache is not None:
                self.disk_cache.put(b, act, summary)
        return dict(summary)

    def stats(self) -> dict:
        """Return query/cache/timing telemetry."""
        return {
            "total_queries": self.total_queries,
            "unique_evaluations": self.unique_evaluations,
            "cache_hits": self.cache_hits,
            "compute_seconds": float(self.compute_seconds),
            "config": asdict(self.config),
        }


def train_full_development(
    full_x: np.ndarray,
    full_y: np.ndarray,
    batch_size: int,
    activation: str,
    config: TrainConfig,
    device: torch.device | str = "cpu",
) -> dict:
    """Retrain selected hyperparameters from scratch on 100% of training+validation data."""
    bundle = DeviceDataset(full_x, full_y, val_x=None, val_y=None, device=device, normalize=config.normalize)
    out = train_model(bundle, batch_size, activation, config, use_early_stop=False, track_history=True)
    model = build_model(
        activation=activation,
        arch=config.arch,
        seed=config.seed,
        num_classes=config.num_classes,
        dropout=config.dropout,
        device=bundle.device,
    )
    model.load_state_dict({k: v.to(bundle.device) for k, v in out["state"].items()})
    _, mean_loss, preds = evaluate_tensors(model, bundle.train_x, bundle.train_y, num_classes=config.num_classes)
    summary = classification_summary(full_y, preds, num_classes=config.num_classes, loss_sum=mean_loss * len(full_y))
    out["metrics"]["dev_classification"] = summary
    return out
