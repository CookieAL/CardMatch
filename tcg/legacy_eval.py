"""Reproducible legacy 4x4 HSV (256-dim) + StandardScaler + 16-bit binary GA & matched random control.

Provides fast GPU-accelerated exact reproduction of the legacy 16-region method on identical
CardMatch evaluation partitions so legacy vs. v2 comparisons are strictly apples-to-apples.
"""
from __future__ import annotations

from random import Random
from time import perf_counter
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from .common import GA
from .features import columns, regions
from .genetic import FULL, breed, ranking, repair


class LegacyRegionEvaluator:
    """Precomputed 16-region squared L2 distances over z-scored legacy 256-dim HSV features."""

    def __init__(
        self,
        ref_x256: np.ndarray,
        ref_labels: list[str] | np.ndarray,
        val_x256: np.ndarray,
        val_labels: list[str] | np.ndarray,
        scaler: StandardScaler | None = None,
        device: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.scaler = scaler or StandardScaler().fit(ref_x256)
        r_std = self.scaler.transform(ref_x256).astype(np.float32)
        v_std = self.scaler.transform(val_x256).astype(np.float32)

        self.ref_labels = np.asarray(ref_labels, dtype=object)
        self.val_labels = np.asarray(val_labels, dtype=object)
        uniq = sorted(set(self.ref_labels.tolist()) | set(self.val_labels.tolist()))
        self.label_to_int = {l: i for i, l in enumerate(uniq)}
        self.ref_y = np.array([self.label_to_int[l] for l in self.ref_labels], dtype=np.int64)
        self.val_y = np.array([self.label_to_int[l] for l in self.val_labels], dtype=np.int64)
        self.present_y = np.unique(self.val_y)

        # Precompute squared Euclidean distance for each of the 16 regions (16 cols each)
        n_q, n_r = len(v_std), len(r_std)
        self.reg_d2 = torch.empty((16, n_q, n_r), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            for reg in range(16):
                c0, c1 = reg * 16, (reg + 1) * 16
                qt = torch.from_numpy(v_std[:, c0:c1]).to(self.device)
                rt = torch.from_numpy(r_std[:, c0:c1]).to(self.device)
                for r0 in range(0, n_r, 4096):
                    r1 = min(n_r, r0 + 4096)
                    d = torch.cdist(qt, rt[r0:r1], p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
                    self.reg_d2[reg, :, r0:r1] = d * d

    @torch.inference_mode()
    def predict_mask(self, mask: str, k: int = 1) -> np.ndarray:
        bits = torch.tensor([1.0 if b == "1" else 0.0 for b in mask], dtype=torch.float32, device=self.device).view(16, 1, 1)
        d2 = torch.sum(self.reg_d2 * bits, dim=0)
        _, idx = torch.topk(d2, k=k, dim=1, largest=False, sorted=True)
        idx_np = idx.cpu().numpy()
        if k == 1:
            return self.ref_y[idx_np[:, 0]]
        preds = np.empty(len(idx_np), dtype=np.int64)
        for qi, nbrs in enumerate(idx_np):
            lbls, cnts = np.unique(self.ref_y[nbrs], return_counts=True)
            preds[qi] = lbls[cnts.argmax()]
        return preds

    def evaluate_mask(self, mask: str, k: int = 1, penalty: float = 0.02, metric_mode: str = "macro_f1") -> dict[str, Any]:
        preds = self.predict_mask(mask, k=k)
        acc = float(np.mean(preds == self.val_y))
        f1 = float(f1_score(self.val_y, preds, labels=self.present_y, average="macro", zero_division=0))
        primary = f1 if metric_mode == "macro_f1" else acc
        n = mask.count("1")
        return {
            "mask": mask,
            "fitness": primary - penalty * n / 16.0,
            "validation_macro_f1": f1,
            "validation_accuracy": acc,
            "region_count": n,
            "feature_count": n * 16,
            "active_regions": " ".join(regions(mask)),
        }


def run_legacy_ga_and_random_control(
    evaluator: LegacyRegionEvaluator,
    k: int = 1,
    metric_mode: str = "macro_f1",
    seeds: tuple[int, ...] = (11, 22, 33),
    population_size: int = 20,
    generations: int = 30,
    penalty: float = 0.02,
) -> dict[str, Any]:
    """Run legacy 16-bit binary GA + matched random-mask control with identical budget & seeds."""
    t0 = perf_counter()
    ga_orig = GA.copy()
    GA.update(population=population_size, generations=generations, tournament=3,
              crossover=0.8, mutation=1 / 16, elites=1, penalty=penalty, seeds=list(seeds))
    try:
        cache: dict[str, dict[str, Any]] = {}
        def eval_cached(mask: str) -> dict[str, Any]:
            if mask not in cache:
                cache[mask] = evaluator.evaluate_mask(mask, k=k, penalty=penalty, metric_mode=metric_mode)
            return cache[mask]

        baseline = eval_cached(FULL)
        history, finalists = [], []
        for seed in seeds:
            rng = Random(seed)
            pop = [FULL] + [repair("".join(rng.choice("01") for _ in range(16)), rng) for _ in range(population_size - 1)]
            for gen in range(1, generations + 1):
                best = min((eval_cached(m) for m in pop), key=ranking)
                row = {"seed": seed, "generation": gen, **best}
                history.append(row)
                if gen < generations:
                    pop, _ = breed(pop, cache, rng)
            finalists.append(row)
        ga_winner = min(finalists, key=ranking)
        ga_unique_evals = len(cache)
        ga_sec = perf_counter() - t0

        # Matched Random-Mask Control (exact same unique evaluation budget per seed!)
        t1 = perf_counter()
        budget_per_seed = max(population_size, ga_unique_evals // len(seeds))
        rnd_cache: dict[str, dict[str, Any]] = {}
        rnd_finalists = []
        for seed in seeds:
            rng = Random(seed + 5000)
            best_s = None
            masks = [FULL] + [repair("".join(rng.choice("01") for _ in range(16)), rng) for _ in range(budget_per_seed - 1)]
            for m in masks:
                if m not in rnd_cache:
                    rnd_cache[m] = evaluator.evaluate_mask(m, k=k, penalty=penalty, metric_mode=metric_mode)
                rec = rnd_cache[m]
                if best_s is None or ranking(rec) < ranking(best_s):
                    best_s = rec
            assert best_s is not None
            rnd_finalists.append({"seed": seed, **best_s})
        rnd_winner = min(rnd_finalists, key=ranking)
        rnd_sec = perf_counter() - t1

        return {
            "baseline_all_16": baseline,
            "ga_winner": ga_winner,
            "ga_finalists": finalists,
            "ga_unique_evals": ga_unique_evals,
            "ga_seconds": round(ga_sec, 3),
            "random_control_winner": rnd_winner,
            "random_control_finalists": rnd_finalists,
            "random_control_unique_evals": len(rnd_cache),
            "random_control_seconds": round(rnd_sec, 3),
        }
    finally:
        GA.update(ga_orig)
