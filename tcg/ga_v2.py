"""Redesigned Genetic Algorithm & Fair Non-Evolutionary Controls for CardMatch (v2).

Supports task-specific, mathematically justified GA optimization over the 12-group visual
representation (tcg.features_v2) while also preserving legacy binary 16-region GA (tcg.genetic):

1. Mode 'group_weights' (Card Identity Retrieval & Franchise Classification):
   - Chromosome: continuous group-weight vector w in [0, 1]^G (G = 12 semantic visual groups),
     normalized onto the probability simplex (sum(w) = 1) with optional sparsity pruning
     (w_g < prune_threshold -> 0.0) so irrelevant/noisy groups can be cleanly dropped for
     both robustness and computational efficiency.
   - Operators:
     * Initialization: deterministic uniform vector + single-group specialists + Dirichlet/uniform random
     * Selection: k-tournament selection (default tournament=3)
     * Crossover: BLX-alpha / convex blend crossover (probability 0.8)
     * Mutation: Gaussian perturbation + sparse zero-toggle/re-injection mutation
     * Repair: non-negative clipping, sparsity pruning, non-zero fallback repair, simplex normalization
     * Elitism: top `elites` individuals preserved intact each generation
   - Fitness:
     * Franchise task: validation_macro_f1 - penalty * active_feature_fraction
     * Retrieval task: validation_primary_metric (e.g. 0.6*top1 + 0.4*mrr, or pure top1) - penalty * active_feature_fraction

2. Mode 'joint_weights_knn' (Franchise Classification):
   - Hybrid chromosome = (continuous group weights w in Delta^{G-1}, discrete k in K_CANDIDATES,
     discrete voting in {'uniform', 'distance'}).
   - Justifies GA cleanly because the joint continuous-simplex x discrete-KNN search space
     cannot be solved exhaustively by grid search.

3. Fair Matched Controls (identical feature foundation, seeds, validation split, and evaluation budget):
   - Uniform Baseline (equal weights 1/G, default k/voting)
   - Single-Group Ablation (each of the 12 groups alone)
   - Matched Random Search (exact same unique evaluation budget and sparsity repair across same seeds)

Full atomic JSON checkpointing & deterministic RNG resume per generation.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any, Callable

import numpy as np

from .common import read_json, write_json
from .features_v2 import GROUP_NAMES, GROUP_SPECS, TOTAL_DIM_V2
from .knn_v2 import UNIFORM_GROUP_WEIGHTS

K_CANDIDATES = (1, 3, 5, 7, 9, 11)
VOTING_CANDIDATES = ("uniform", "distance")


@dataclass
class GAConfig:
    mode: str = "group_weights"  # "group_weights" | "joint_weights_knn"
    population: int = 24
    generations: int = 30
    tournament: int = 3
    crossover: float = 0.8
    mutation_prob: float = 0.25
    mutation_sigma: float = 0.14
    zero_toggle_prob: float = 0.08
    prune_threshold: float = 0.025
    elites: int = 2
    penalty: float = 0.01  # parsimony penalty on active feature fraction (fixed before test!)
    seeds: tuple[int, ...] = (11, 22, 33)
    blx_alpha: float = 0.25
    fixed_k: int = 1
    fixed_voting: str = "distance"
    quantize_decimals: int = 3  # quantization for clean cache keys & reproducibility

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        return d


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    write_json(tmp, obj)
    tmp.replace(path)


def repair_weights(
    w: np.ndarray,
    rng: Random,
    prune_threshold: float = 0.025,
    quantize_decimals: int = 3,
) -> tuple[float, ...]:
    """Repair raw continuous weights -> non-negative, pruned, simplex-normalized, quantized tuple."""
    arr = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    total = float(arr.sum())
    if total <= 1e-12:
        idx = rng.randrange(len(arr))
        arr = np.zeros_like(arr)
        arr[idx] = 1.0
    else:
        arr = arr / total
    if prune_threshold > 0:
        pruned = np.where(arr < prune_threshold, 0.0, arr)
        if float(pruned.sum()) <= 1e-12:
            pruned = np.zeros_like(arr)
            pruned[int(np.argmax(arr))] = 1.0
        arr = pruned / float(pruned.sum())
    # Quantize & re-normalize slightly for clean deterministic cache key
    arr = np.round(arr, quantize_decimals)
    if float(arr.sum()) <= 1e-12:
        arr[rng.randrange(len(arr))] = 1.0
    else:
        arr = np.round(arr / float(arr.sum()), quantize_decimals)
    return tuple(float(x) for x in arr)


def active_feature_stats(weights: tuple[float, ...]) -> tuple[int, int, float]:
    """Return (active_group_count, active_feature_dims, active_feature_fraction)."""
    active_groups = 0
    active_dims = 0
    for wg, spec in zip(weights, GROUP_SPECS):
        if wg > 0.0:
            active_groups += 1
            active_dims += spec.dim
    return active_groups, active_dims, active_dims / float(TOTAL_DIM_V2)


def make_genome(weights: tuple[float, ...], k: int, voting: str) -> dict[str, Any]:
    return {"weights": list(weights), "k": int(k), "voting": str(voting)}


def genome_key(genome: dict[str, Any]) -> str:
    w_str = ",".join(f"{x:.3f}" for x in genome["weights"])
    return f"w=[{w_str}]|k={genome['k']}|v={genome['voting']}"


def ranking_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """Deterministic minimization key: higher fitness -> fewer dims -> fewer groups -> lexicographic key."""
    return (
        -round(float(record["fitness"]), 8),
        int(record["active_dims"]),
        int(record["active_groups"]),
        str(record["key"]),
    )


def init_population(cfg: GAConfig, rng: Random) -> list[dict[str, Any]]:
    """Seed initial population with uniform baseline + zone priors + random simplex individuals."""
    n_g = len(GROUP_SPECS)
    pop: list[dict[str, Any]] = []

    # 1. Uniform baseline always in initial population (guarantees GA >= uniform on validation!)
    u_w = repair_weights(UNIFORM_GROUP_WEIGHTS, rng, prune_threshold=0.0, quantize_decimals=cfg.quantize_decimals)
    pop.append(make_genome(u_w, cfg.fixed_k, cfg.fixed_voting))

    # 2. Domain-motivated seeds: artwork-focused and layout-focused priors
    art_w = np.array([0.02 if g.zone != "artwork" else 1.0 for g in GROUP_SPECS], dtype=np.float64)
    layout_w = np.array([1.0 if g.zone in ("border", "header", "text_box", "full") else 0.02 for g in GROUP_SPECS], dtype=np.float64)
    for prior in (art_w, layout_w):
        if len(pop) < cfg.population:
            rw = repair_weights(prior, rng, cfg.prune_threshold, cfg.quantize_decimals)
            k = rng.choice(K_CANDIDATES) if cfg.mode == "joint_weights_knn" else cfg.fixed_k
            v = rng.choice(VOTING_CANDIDATES) if cfg.mode == "joint_weights_knn" else cfg.fixed_voting
            pop.append(make_genome(rw, k, v))

    # 3. Diverse random individuals (mix of dense and sparse Dirichlet-like exponential draws)
    while len(pop) < cfg.population:
        # Random sparsity mask + exponential draws for good simplex coverage
        raw = np.array([-np.log(max(1e-9, 1.0 - rng.random())) for _ in range(n_g)], dtype=np.float64)
        if rng.random() < 0.5:
            # Sparse random subset (keep 2..8 groups)
            keep_n = rng.randint(2, max(2, n_g - 3))
            keep_idx = set(rng.sample(range(n_g), keep_n))
            for i in range(n_g):
                if i not in keep_idx:
                    raw[i] = 0.0
        rw = repair_weights(raw, rng, cfg.prune_threshold, cfg.quantize_decimals)
        k = rng.choice(K_CANDIDATES) if cfg.mode == "joint_weights_knn" else cfg.fixed_k
        v = rng.choice(VOTING_CANDIDATES) if cfg.mode == "joint_weights_knn" else cfg.fixed_voting
        pop.append(make_genome(rw, k, v))
    return pop


def breed_generation(
    population: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]],
    cfg: GAConfig,
    rng: Random,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Tournament selection, BLX-alpha/blend crossover, Gaussian + sparse mutation, elitism."""
    scored_pop = sorted(population, key=lambda g: ranking_key(cache[genome_key(g)]))
    children: list[dict[str, Any]] = []
    # Deduplicated elitism: preserve top distinct elites
    seen_elites: set[str] = set()
    for ind in scored_pop:
        k_str = genome_key(ind)
        if k_str not in seen_elites:
            children.append(ind)
            seen_elites.add(k_str)
            if len(children) >= cfg.elites:
                break

    def tournament() -> tuple[dict[str, Any], list[str]]:
        pool = rng.sample(population, min(cfg.tournament, len(population)))
        winner = min(pool, key=lambda g: ranking_key(cache[genome_key(g)]))
        return winner, [genome_key(x) for x in pool]

    trace: dict[str, Any] | None = None
    n_g = len(GROUP_SPECS)

    while len(children) < cfg.population:
        pa, pool_a = tournament()
        pb, pool_b = tournament()
        wa = np.asarray(pa["weights"], dtype=np.float64)
        wb = np.asarray(pb["weights"], dtype=np.float64)

        did_cross = rng.random() < cfg.crossover
        if did_cross:
            # BLX-alpha blend crossover per gene
            lo = np.minimum(wa, wb)
            hi = np.maximum(wa, wb)
            span = hi - lo
            c1_w = np.array([rng.uniform(lo[i] - cfg.blx_alpha * span[i], hi[i] + cfg.blx_alpha * span[i]) for i in range(n_g)])
            c2_w = np.array([rng.uniform(lo[i] - cfg.blx_alpha * span[i], hi[i] + cfg.blx_alpha * span[i]) for i in range(n_g)])
            if cfg.mode == "joint_weights_knn":
                c1_k, c2_k = (pa["k"], pb["k"]) if rng.random() < 0.5 else (pb["k"], pa["k"])
                c1_v, c2_v = (pa["voting"], pb["voting"]) if rng.random() < 0.5 else (pb["voting"], pa["voting"])
            else:
                c1_k = c2_k = cfg.fixed_k
                c1_v = c2_v = cfg.fixed_voting
        else:
            c1_w, c2_w = wa.copy(), wb.copy()
            c1_k, c2_k = pa["k"], pb["k"]
            c1_v, c2_v = pa["voting"], pb["voting"]

        for cw, ck, cv in ((c1_w, c1_k, c1_v), (c2_w, c2_k, c2_v)):
            before_mut = cw.copy()
            mutated_genes: list[int] = []
            for i in range(n_g):
                if rng.random() < cfg.mutation_prob:
                    cw[i] = cw[i] + rng.gauss(0.0, cfg.mutation_sigma)
                    mutated_genes.append(i)
                if rng.random() < cfg.zero_toggle_prob:
                    # Encourage sparsity exploration or reactivate pruned group
                    cw[i] = 0.0 if cw[i] > 0 else rng.uniform(0.05, 0.25)
                    if i not in mutated_genes:
                        mutated_genes.append(i)
            if cfg.mode == "joint_weights_knn":
                if rng.random() < 0.20:
                    ck = rng.choice(K_CANDIDATES)
                if rng.random() < 0.15:
                    cv = rng.choice(VOTING_CANDIDATES)

            repaired_w = repair_weights(cw, rng, cfg.prune_threshold, cfg.quantize_decimals)
            child = make_genome(repaired_w, ck, cv)
            children.append(child)

            if trace is None and did_cross and mutated_genes:
                trace = {
                    "parent_a": pa,
                    "parent_a_fitness": cache[genome_key(pa)]["fitness"],
                    "parent_b": pb,
                    "parent_b_fitness": cache[genome_key(pb)]["fitness"],
                    "before_mutation": [round(float(x), 4) for x in before_mut],
                    "mutated_gene_indices": mutated_genes,
                    "mutated_group_names": [GROUP_NAMES[i] for i in mutated_genes],
                    "child_repaired": child,
                }
            if len(children) >= cfg.population:
                break

    return children, trace


def run_ga_search(
    eval_fn: Callable[[np.ndarray, int, str], dict[str, float]],
    primary_metric_key: str,
    cfg: GAConfig,
    checkpoint_path: Path | None = None,
    fingerprint: str = "default",
    stop_after_gens: int | None = None,
) -> dict[str, Any]:
    """Run multi-seed GA with atomic per-generation checkpointing and exact deterministic resume."""
    t_start = perf_counter()
    if checkpoint_path is not None and checkpoint_path.is_file():
        state = read_json(checkpoint_path)
        if state.get("fingerprint") != fingerprint:
            raise ValueError("GA checkpoint fingerprint mismatch; refusing incompatible resume.")
    else:
        state = {
            "fingerprint": fingerprint,
            "config": cfg.to_dict(),
            "history": [],
            "scores": {},
            "traces": [],
            "population": None,
            "rng": None,
        }

    history: list[dict[str, Any]] = state["history"]
    cache: dict[str, dict[str, Any]] = state["scores"]
    total_gens = len(cfg.seeds) * cfg.generations

    def evaluate_genome(genome: dict[str, Any]) -> dict[str, Any]:
        k_str = genome_key(genome)
        if k_str not in cache:
            w_tuple = tuple(float(x) for x in genome["weights"])
            metrics = eval_fn(np.asarray(w_tuple, dtype=np.float64), int(genome["k"]), str(genome["voting"]))
            primary = float(metrics[primary_metric_key])
            n_grp, n_dim, frac = active_feature_stats(w_tuple)
            fitness = primary - cfg.penalty * frac
            cache[k_str] = {
                "key": k_str,
                "genome": genome,
                "fitness": float(fitness),
                "primary_metric": primary,
                "metrics": {m: float(v) for m, v in metrics.items()},
                "active_groups": n_grp,
                "active_dims": n_dim,
                "active_feature_fraction": round(frac, 4),
                "active_group_names": [GROUP_NAMES[i] for i, wv in enumerate(w_tuple) if wv > 0],
            }
        return cache[k_str]

    while len(history) < total_gens:
        si, gi = divmod(len(history), cfg.generations)
        seed = int(cfg.seeds[si])
        rng = Random(seed)
        if gi == 0:
            pop = init_population(cfg, rng)
        else:
            ver, rng_data, gauss_next = state["rng"]
            rng.setstate((ver, tuple(rng_data), gauss_next))
            pop = state["population"]

        gen_evals = [evaluate_genome(ind) for ind in pop]
        best = min(gen_evals, key=ranking_key)
        mean_fit = float(np.mean([e["fitness"] for e in gen_evals]))
        history.append({
            "seed": seed,
            "generation": gi + 1,
            "fitness": best["fitness"],
            "mean_fitness": mean_fit,
            "primary_metric": best["primary_metric"],
            "metrics": best["metrics"],
            "active_groups": best["active_groups"],
            "active_dims": best["active_dims"],
            "active_feature_fraction": best["active_feature_fraction"],
            "key": best["key"],
            "genome": best["genome"],
            "unique_evals_so_far": len(cache),
        })

        if gi + 1 < cfg.generations:
            pop, trace = breed_generation(pop, cache, cfg, rng)
            if gi == 0 and trace is not None:
                state["traces"].append({"seed": seed, "generation": 1, **trace})

        state.update({
            "population": pop,
            "rng": rng.getstate(),
            "last_seed": seed,
            "last_generation": gi + 1,
        })
        if checkpoint_path is not None:
            _atomic_json(checkpoint_path, state)
        if stop_after_gens is not None and len(history) >= stop_after_gens:
            return {"status": "paused", "completed_generations": len(history), "state": state}

    # Finalists across seeds + overall winner
    finalists = [h for h in history if h["generation"] == cfg.generations]
    winner = min(finalists, key=ranking_key)
    elapsed = perf_counter() - t_start

    return {
        "status": "completed",
        "winner": winner,
        "finalists": finalists,
        "history": history,
        "traces": state["traces"],
        "unique_evaluations": len(cache),
        "nominal_slots": len(cfg.seeds) * cfg.generations * cfg.population,
        "elapsed_seconds": round(elapsed, 3),
        "config": cfg.to_dict(),
    }


def run_matched_random_search(
    eval_fn: Callable[[np.ndarray, int, str], dict[str, float]],
    primary_metric_key: str,
    cfg: GAConfig,
    budget_per_seed: int,
) -> dict[str, Any]:
    """Fair non-evolutionary control: random search with identical genome space, repair, seeds, and budget."""
    t_start = perf_counter()
    n_g = len(GROUP_SPECS)
    cache: dict[str, dict[str, Any]] = {}
    finalists: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    for seed in cfg.seeds:
        rng = Random(seed + 10000)  # Independent random stream tied deterministically to seed
        best_seed: dict[str, Any] | None = None
        # Include uniform baseline as draw #1 (exact same starting guarantee as GA!)
        candidates = init_population(GAConfig(**{**cfg.to_dict(), "population": budget_per_seed, "seeds": tuple(cfg.seeds)}), rng)
        for draw_idx, ind in enumerate(candidates, start=1):
            k_str = genome_key(ind)
            if k_str not in cache:
                w_tuple = tuple(float(x) for x in ind["weights"])
                metrics = eval_fn(np.asarray(w_tuple, dtype=np.float64), int(ind["k"]), str(ind["voting"]))
                primary = float(metrics[primary_metric_key])
                n_grp, n_dim, frac = active_feature_stats(w_tuple)
                fitness = primary - cfg.penalty * frac
                cache[k_str] = {
                    "key": k_str,
                    "genome": ind,
                    "fitness": float(fitness),
                    "primary_metric": primary,
                    "metrics": {m: float(v) for m, v in metrics.items()},
                    "active_groups": n_grp,
                    "active_dims": n_dim,
                    "active_feature_fraction": round(frac, 4),
                    "active_group_names": [GROUP_NAMES[i] for i, wv in enumerate(w_tuple) if wv > 0],
                }
            rec = cache[k_str]
            if best_seed is None or ranking_key(rec) < ranking_key(best_seed):
                best_seed = rec
            if draw_idx % max(1, cfg.population) == 0 or draw_idx == len(candidates):
                history.append({
                    "seed": int(seed),
                    "eval_step": draw_idx,
                    "fitness": best_seed["fitness"],
                    "primary_metric": best_seed["primary_metric"],
                    "active_groups": best_seed["active_groups"],
                    "active_dims": best_seed["active_dims"],
                })
        assert best_seed is not None
        finalists.append({"seed": int(seed), **best_seed})

    winner = min(finalists, key=ranking_key)
    return {
        "winner": winner,
        "finalists": finalists,
        "history": history,
        "unique_evaluations": len(cache),
        "budget_per_seed": budget_per_seed,
        "elapsed_seconds": round(perf_counter() - t_start, 3),
    }


def run_single_group_ablation(
    eval_fn: Callable[[np.ndarray, int, str], dict[str, float]],
    k: int,
    voting: str,
) -> list[dict[str, Any]]:
    """Evaluate every individual feature group alone + uniform all-groups baseline."""
    rows: list[dict[str, Any]] = []
    # Uniform all groups
    u_metrics = eval_fn(UNIFORM_GROUP_WEIGHTS, k, voting)
    rows.append({
        "group": "ALL_UNIFORM",
        "zone": "all",
        "cue": "all",
        "dim": TOTAL_DIM_V2,
        **{m: round(float(v), 5) for m, v in u_metrics.items()},
    })
    for gi, spec in enumerate(GROUP_SPECS):
        w = np.zeros(len(GROUP_SPECS), dtype=np.float64)
        w[gi] = 1.0
        m = eval_fn(w, k, voting)
        rows.append({
            "group": spec.name,
            "zone": spec.zone,
            "cue": spec.cue,
            "dim": spec.dim,
            **{mk: round(float(mv), 5) for mk, mv in m.items()},
        })
    return rows
