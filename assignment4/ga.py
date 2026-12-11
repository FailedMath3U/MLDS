"""Custom 12-bit binary Genetic Algorithm with roulette selection, 1-point crossover, and age eviction."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
from typing import Callable

import numpy as np

from model import ACTIVATIONS, normalize_activation

MIN_BATCH = 16
MAX_BATCH = 1024
BATCH_BITS = 10
ACT_BITS = 2
GENE_LENGTH = BATCH_BITS + ACT_BITS


@dataclass(frozen=True)
class GAConfig:
    """Configuration for the custom 12-bit binary Genetic Algorithm."""

    population_size: int = 12
    generations: int = 10
    offspring_per_gen: int = 6
    crossover_rate: float = 0.80
    bit_mutation_rate: float = 1.0 / GENE_LENGTH
    roulette_scaling: str = "linear"
    roulette_floor: float = 0.02
    staggered_init_ages: bool = False
    batch_scale: str = "log2"
    gray_code: bool = True
    act_repair: str = "uniform"
    seed: int = 1668


@dataclass
class Individual:
    """Single chromosome in the population with genealogy, repair, and age metadata."""

    uid: int
    gene: tuple[int, ...]
    batch_size: int
    activation: str
    repaired_act: bool
    fitness: float
    age: int
    born_gen: int
    parents: tuple[int, int] | None = None
    eval_meta: dict | None = None


def _bits_to_int(bits: tuple[int, ...] | list[int]) -> int:
    val = 0
    for bit in bits:
        val = (val << 1) | (1 if int(bit) > 0 else 0)
    return val


def _bin_to_gray(u: int) -> int:
    return int(u) ^ (int(u) >> 1)


def _gray_to_bin(g: int) -> int:
    u = int(g)
    shift = 1
    while shift < BATCH_BITS:
        u ^= u >> shift
        shift <<= 1
    return u


def decode_batch(
    bits: tuple[int, ...] | list[int],
    scale: str = "log2",
    gray: bool = True,
) -> int:
    """Decode 10 binary/Gray bits (0..1023) into an integer batch size in [16, 1024]."""
    if len(bits) != BATCH_BITS:
        raise ValueError(f"Expected {BATCH_BITS} batch bits, got {len(bits)}")
    raw = _bits_to_int(bits)
    u = _gray_to_bin(raw) if gray else raw
    frac = u / float((1 << BATCH_BITS) - 1)
    if scale == "log2":
        b = round(2.0 ** (4.0 + frac * 6.0))
    elif scale == "linear":
        b = MIN_BATCH + round(frac * float(MAX_BATCH - MIN_BATCH))
    else:
        raise ValueError(f"Unsupported GA batch scale {scale!r}; expected 'log2' or 'linear'")
    return int(max(MIN_BATCH, min(MAX_BATCH, b)))


def encode_batch(
    batch_size: int,
    scale: str = "log2",
    gray: bool = True,
) -> tuple[int, ...]:
    """Encode integer batch size in [16, 1024] into a 10-bit Gray or binary tuple."""
    b = int(max(MIN_BATCH, min(MAX_BATCH, int(batch_size))))
    if scale == "log2":
        frac = (math.log2(float(b)) - 4.0) / 6.0
    elif scale == "linear":
        frac = (b - MIN_BATCH) / float(MAX_BATCH - MIN_BATCH)
    else:
        raise ValueError(f"Unsupported GA batch scale {scale!r}; expected 'log2' or 'linear'")
    u = int(round(frac * float((1 << BATCH_BITS) - 1)))
    u = max(0, min((1 << BATCH_BITS) - 1, u))
    code = _bin_to_gray(u) if gray else u
    return tuple((code >> shift) & 1 for shift in range(BATCH_BITS - 1, -1, -1))


def decode_activation_bits(
    bits: tuple[int, ...] | list[int],
    rng: np.random.Generator | None = None,
    repair: str = "uniform",
) -> tuple[str, bool]:
    """Decode 2 activation bits (0..3) into activation name, repairing redundant state 11."""
    if len(bits) != ACT_BITS:
        raise ValueError(f"Expected {ACT_BITS} activation bits, got {len(bits)}")
    code = _bits_to_int(bits)
    if code < len(ACTIVATIONS):
        return ACTIVATIONS[code], False
    if repair == "uniform":
        gen = rng if rng is not None else np.random.default_rng()
        return ACTIVATIONS[int(gen.integers(0, len(ACTIVATIONS)))], True
    if repair == "mod3":
        return ACTIVATIONS[code % len(ACTIVATIONS)], True
    raise ValueError(f"Unsupported GA repair {repair!r}; expected 'uniform' or 'mod3'")


def decode_gene_with_meta(
    gene: tuple[int, ...] | list[int],
    scale: str = "log2",
    gray: bool = True,
    rng: np.random.Generator | None = None,
    repair: str = "uniform",
) -> tuple[int, str, bool]:
    """Decode length-12 binary chromosome [b0..b9, a0, a1] into (batch_size, activation, repaired)."""
    if len(gene) != GENE_LENGTH:
        raise ValueError(f"Expected gene length {GENE_LENGTH}, got {len(gene)}")
    clean = tuple(1 if int(g) > 0 else 0 for g in gene)
    batch_size = decode_batch(clean[:BATCH_BITS], scale=scale, gray=gray)
    activation, repaired = decode_activation_bits(clean[BATCH_BITS:], rng=rng, repair=repair)
    return batch_size, activation, repaired


def decode_gene(
    gene: tuple[int, ...] | list[int],
    scale: str = "log2",
    gray: bool = True,
    rng: np.random.Generator | None = None,
    repair: str = "uniform",
) -> tuple[int, str]:
    """Decode length-12 binary chromosome [b0..b9, a0, a1] into (batch_size, activation)."""
    batch_size, activation, _ = decode_gene_with_meta(gene, scale=scale, gray=gray, rng=rng, repair=repair)
    return batch_size, activation


def encode_gene(
    batch_size: int,
    activation: str,
    scale: str = "log2",
    gray: bool = True,
) -> tuple[int, ...]:
    """Encode (batch_size, activation) into a length-12 binary chromosome [b0..b9, a0, a1]."""
    act_idx = ACTIVATIONS.index(normalize_activation(activation))
    act_bits = ((act_idx >> 1) & 1, act_idx & 1)
    return encode_batch(batch_size, scale=scale, gray=gray) + act_bits


def random_gene(rng: np.random.Generator) -> tuple[int, ...]:
    """Sample a uniform 12-bit binary chromosome."""
    return tuple(int(x) for x in rng.integers(0, 2, size=GENE_LENGTH))


def roulette_probabilities(
    fitnesses: np.ndarray | list[float],
    scaling: str = "proportional",
    floor: float = 0.02,
) -> np.ndarray:
    """Compute roulette selection probabilities using proportional f_i/sum(f) or min-shifted scaling."""
    f = np.asarray(fitnesses, dtype=np.float64)
    if f.ndim != 1 or len(f) == 0:
        raise ValueError("Fitness vector must be a non-empty 1D array")
    if not np.all(np.isfinite(f)):
        raise ValueError("Fitness vector contains NaN or Inf")
    if scaling == "proportional":
        clipped = np.maximum(f, 0.0)
        total = float(clipped.sum())
        if total <= 1e-12:
            return np.full(len(f), 1.0 / len(f), dtype=np.float64)
        return clipped / total
    if scaling == "linear":
        if floor < 0:
            raise ValueError("Roulette floor must be non-negative")
        span = float(f.max() - f.min())
        if span <= 1e-12:
            return np.full(len(f), 1.0 / len(f), dtype=np.float64)
        weights = (f - float(f.min())) + floor * span
        total = float(weights.sum())
        if total <= 0.0 or not np.isfinite(total):
            return np.full(len(f), 1.0 / len(f), dtype=np.float64)
        return weights / total
    raise ValueError(f"Unknown roulette scaling {scaling!r}; expected 'proportional' or 'linear'")


def roulette_select(
    population: list[Individual],
    rng: np.random.Generator,
    scaling: str = "proportional",
    floor: float = 0.02,
) -> Individual:
    """Select one parent individual using cumulative roulette-wheel probabilities."""
    probs = roulette_probabilities([ind.fitness for ind in population], scaling=scaling, floor=floor)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    idx = int(np.searchsorted(cdf, float(rng.random()), side="right"))
    return population[min(idx, len(population) - 1)]


def one_point_crossover(
    parent1: tuple[int, ...],
    parent2: tuple[int, ...],
    rng: np.random.Generator,
    crossover_rate: float = 0.80,
) -> tuple[tuple[int, ...], tuple[int, ...], int | None]:
    """Perform single-point crossover at cut index k in [1, L - 1]."""
    length = len(parent1)
    if length < 2 or len(parent2) != length or float(rng.random()) >= crossover_rate:
        return tuple(parent1), tuple(parent2), None
    cut = int(rng.integers(1, length))
    c1 = tuple(parent1[:cut]) + tuple(parent2[cut:])
    c2 = tuple(parent2[:cut]) + tuple(parent1[cut:])
    return c1, c2, cut


def mutate_gene(
    gene: tuple[int, ...],
    rng: np.random.Generator,
    bit_mutation_rate: float = 1.0 / GENE_LENGTH,
) -> tuple[int, ...]:
    """Flip each bit independently with probability bit_mutation_rate."""
    out = []
    for raw in gene:
        bit = 1 if int(raw) > 0 else 0
        if float(rng.random()) < bit_mutation_rate:
            bit = 1 - bit
        out.append(bit)
    return tuple(out)


def age_based_select(
    survivors: list[Individual],
    offspring: list[Individual],
    target_size: int,
) -> tuple[list[Individual], list[int]]:
    """Increment survivor ages by +1, admit offspring at age 0, and remove oldest until size == target_size."""
    aged = [
        Individual(
            uid=ind.uid,
            gene=ind.gene,
            batch_size=ind.batch_size,
            activation=ind.activation,
            repaired_act=ind.repaired_act,
            fitness=ind.fitness,
            age=ind.age + 1,
            born_gen=ind.born_gen,
            parents=ind.parents,
            eval_meta=ind.eval_meta,
        )
        for ind in survivors
    ]
    pool = aged + list(offspring)
    # Retain youngest individuals; break equal-age ties by highest fitness.
    ranked = sorted(pool, key=lambda ind: (ind.age, -ind.fitness, ind.uid))
    kept = ranked[:target_size]
    evicted = [ind.uid for ind in ranked[target_size:]]
    return kept, evicted


def _snapshot(gen: int, population: list[Individual], evicted_uids: list[int], crossovers: list[dict]) -> dict:
    fits = [ind.fitness for ind in population]
    best = max(population, key=lambda ind: (ind.fitness, -ind.age, -ind.uid))
    return {
        "generation": gen,
        "mean_fitness": float(np.mean(fits)),
        "std_fitness": float(np.std(fits)),
        "max_fitness": float(best.fitness),
        "min_fitness": float(min(fits)),
        "best": {
            "uid": best.uid,
            "batch_size": best.batch_size,
            "activation": best.activation,
            "repaired_act": best.repaired_act,
            "fitness": best.fitness,
            "age": best.age,
            "born_gen": best.born_gen,
            "gene": list(best.gene),
        },
        "evicted_uids": evicted_uids,
        "crossovers": crossovers,
        "population": [
            {
                "uid": ind.uid,
                "batch_size": ind.batch_size,
                "activation": ind.activation,
                "repaired_act": ind.repaired_act,
                "fitness": ind.fitness,
                "age": ind.age,
                "born_gen": ind.born_gen,
                "parents": list(ind.parents) if ind.parents is not None else None,
            }
            for ind in population
        ],
    }


def _ind_summary(ind: Individual) -> dict:
    return {
        "batch_size": ind.batch_size,
        "activation": ind.activation,
        "val_f1": ind.fitness,
        "age": ind.age,
        "born_gen": ind.born_gen,
        "uid": ind.uid,
        "gene": list(ind.gene),
        "repaired_act": ind.repaired_act,
    }


def run_genetic_algorithm(
    evaluate_fn: Callable[[int, str], dict],
    config: GAConfig = GAConfig(),
    verbose: bool = True,
) -> dict:
    """Run custom 12-bit GA using roulette selection, one-point crossover, and age-based eviction."""
    if config.population_size < 2 or config.generations < 1:
        raise ValueError("GA requires population_size >= 2 and generations >= 1")
    if config.offspring_per_gen < 2 or config.offspring_per_gen % 2 != 0:
        raise ValueError("offspring_per_gen must be an even integer >= 2")

    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 10]))
    next_uid = 0
    repaired_count = 0
    all_created: list[Individual] = []
    eval_trajectory: list[dict] = []
    best_so_far = -float("inf")

    def spawn(gene: tuple[int, ...], born_gen: int, age: int = 0, parents: tuple[int, int] | None = None) -> Individual:
        nonlocal next_uid, repaired_count, best_so_far
        clean = tuple(1 if int(g) > 0 else 0 for g in gene)
        b, act, repaired = decode_gene_with_meta(
            clean,
            scale=config.batch_scale,
            gray=config.gray_code,
            rng=rng,
            repair=config.act_repair,
        )
        stored_gene = clean
        if repaired:
            repaired_count += 1
            if config.act_repair == "uniform":
                act_idx = ACTIVATIONS.index(act)
                stored_gene = clean[:BATCH_BITS] + ((act_idx >> 1) & 1, act_idx & 1)
        meta = evaluate_fn(b, act)
        score = float(meta["val_f1"])
        best_so_far = max(best_so_far, score)
        eval_trajectory.append(
            {
                "eval_idx": next_uid + 1,
                "generation": born_gen,
                "batch_size": b,
                "activation": act,
                "target": score,
                "best_so_far": best_so_far,
                "repaired_act": repaired,
                "elapsed_seconds": float(meta.get("elapsed_seconds", 0.0)),
                "from_cache": bool(meta.get("from_cache", False)),
            }
        )
        ind = Individual(
            uid=next_uid,
            gene=stored_gene,
            batch_size=b,
            activation=act,
            repaired_act=repaired,
            fitness=score,
            age=int(age),
            born_gen=born_gen,
            parents=parents,
            eval_meta=meta,
        )
        all_created.append(ind)
        next_uid += 1
        return ind

    population = [
        spawn(random_gene(rng), born_gen=0, age=(idx if config.staggered_init_ages else 0))
        for idx in range(config.population_size)
    ]
    history = [_snapshot(0, population, evicted_uids=[], crossovers=[])]
    if verbose:
        b0 = history[-1]
        print(
            f"[GA gen 00/{config.generations:02d}] mean={b0['mean_fitness']:.4f} "
            f"max={b0['max_fitness']:.4f} best=(B={b0['best']['batch_size']}, {b0['best']['activation']})",
            flush=True,
        )

    for gen in range(1, config.generations + 1):
        offspring: list[Individual] = []
        crossovers: list[dict] = []
        while len(offspring) < config.offspring_per_gen:
            p1 = roulette_select(population, rng, scaling=config.roulette_scaling, floor=config.roulette_floor)
            p2 = roulette_select(population, rng, scaling=config.roulette_scaling, floor=config.roulette_floor)
            g1, g2, cut = one_point_crossover(p1.gene, p2.gene, rng, crossover_rate=config.crossover_rate)
            m1 = mutate_gene(g1, rng, config.bit_mutation_rate)
            m2 = mutate_gene(g2, rng, config.bit_mutation_rate)
            c1 = spawn(m1, born_gen=gen, age=0, parents=(p1.uid, p2.uid))
            c2 = spawn(m2, born_gen=gen, age=0, parents=(p1.uid, p2.uid))
            offspring.extend([c1, c2])
            crossovers.append({"p1": p1.uid, "p2": p2.uid, "cut": cut, "c1": c1.uid, "c2": c2.uid})

        population, evicted = age_based_select(population, offspring, config.population_size)
        history.append(_snapshot(gen, population, evicted_uids=evicted, crossovers=crossovers))
        if verbose:
            snap = history[-1]
            print(
                f"[GA gen {gen:02d}/{config.generations:02d}] mean={snap['mean_fitness']:.4f} "
                f"max={snap['max_fitness']:.4f} best=(B={snap['best']['batch_size']}, {snap['best']['activation']})",
                flush=True,
            )

    final_best = max(population, key=lambda ind: (ind.fitness, -ind.age, -ind.uid))
    global_best = max(all_created, key=lambda ind: (ind.fitness, -ind.uid))
    final_uids = {ind.uid for ind in population}
    return {
        "config": asdict(config),
        "history": history,
        "eval_trajectory": eval_trajectory,
        "selected": _ind_summary(final_best),
        "global_best": _ind_summary(global_best),
        "global_best_aged_out": bool(global_best.uid not in final_uids),
        "final_gen_regressed": bool(final_best.fitness < global_best.fitness - 1e-12),
        "repaired_state11_count": int(repaired_count),
        "total_individuals_created": next_uid,
    }
