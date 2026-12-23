"""Unit test terisolasi untuk Simple Genetic Algorithm (CardMatch v2.2).

Memverifikasi perilaku operator genetika, determinisme, dan keamanan eksekusi:
1. Dekode kromosom biner Kandidat A (12-bit) & Kandidat B (48-bit) serta penolakan all-zero.
2. Fungsi fitness non-negatif (`inverse_error` & `direct_nonnegative`) dan penanganan nilai negatif/NaN.
3. Probabilitas Roulette Wheel Selection, interval kumulatif C_i, pengecualian fitness=0, dan fallback aman.
4. One-point binary crossover dan per-bit binary flip mutation (Skema 1).
5. Generational replacement tanpa elitisme + pelacakan best-ever terpisah yang monoton.
6. Checkpoint atomik per generasi, resume deterministik bit-demi-bit lengkap dengan status RNG,
   penolakan fingerprint tidak cocok, serta jejak Generasi-1 lengkap.
7. Paritas dan resume Matched Binary Random Search Control.
"""
from __future__ import annotations

from pathlib import Path
from random import Random

import numpy as np
import pytest

from tcg.features_v2 import GROUP_SPECS, TOTAL_DIM_V2
from tcg.sga import (
    SGAConfig,
    compute_sga_fitness,
    decode_chromosome,
    format_sga_generation_trace_markdown,
    one_point_crossover,
    per_bit_mutation,
    roulette_wheel_select,
    run_binary_random_control,
    run_sga_search,
)


def test_decode_candidate_a_and_b_and_all_zero_invalid() -> None:
    # Candidate A: 12-bit selection
    zero_a = decode_chromosome("0" * 12, "binary_selection")
    assert not zero_a.is_valid
    assert zero_a.weights is None
    assert zero_a.active_dims == 0
    assert zero_a.weight_cache_key == "INVALID_ALL_ZERO"

    sel_bits = "100000000101"  # groups 0, 9, 11
    dec_a = decode_chromosome(sel_bits, "binary_selection")
    assert dec_a.is_valid
    assert dec_a.active_groups == 3
    assert dec_a.weights is not None
    assert np.isclose(sum(dec_a.weights), 1.0)
    assert np.isclose(dec_a.weights[0], 1.0 / 3.0)
    assert np.isclose(dec_a.weights[1], 0.0)
    assert dec_a.active_dims == GROUP_SPECS[0].dim + GROUP_SPECS[9].dim + GROUP_SPECS[11].dim

    # Candidate B: 48-bit weighting (4 bits per group)
    zero_b = decode_chromosome("0" * 48, "binary_weighting")
    assert not zero_b.is_valid
    assert zero_b.weights is None

    # group 0 = 0101 (5), group 1 = 1111 (15), rest 0000 (0) -> weights 5/20=0.25, 15/20=0.75
    bits_b = "0101" + "1111" + ("0000" * 10)
    dec_b = decode_chromosome(bits_b, "binary_weighting")
    assert dec_b.is_valid
    assert dec_b.raw_integers[:3] == (5, 15, 0)
    assert dec_b.weights is not None
    assert np.isclose(dec_b.weights[0], 0.25)
    assert np.isclose(dec_b.weights[1], 0.75)
    assert np.isclose(sum(dec_b.weights), 1.0)
    assert dec_b.active_groups == 2
    assert dec_b.active_dims == GROUP_SPECS[0].dim + GROUP_SPECS[1].dim

    # Two distinct 48-bit chromosomes encoding identical normalized ratios share weight_cache_key
    bits_b2 = "0001" + "0011" + ("0000" * 10)  # 1 and 3 -> 0.25, 0.75
    dec_b2 = decode_chromosome(bits_b2, "binary_weighting")
    assert dec_b2.weight_cache_key == dec_b.weight_cache_key


def test_fitness_nonnegative_and_edge_cases() -> None:
    # All-zero invalid chromosome -> fitness == 0.0
    assert compute_sga_fitness(0.95, 0.0, is_valid=False, fitness_mode="inverse_error")[0] == 0.0
    assert compute_sga_fitness(0.95, 0.0, is_valid=False, fitness_mode="direct_nonnegative")[0] == 0.0

    # Negative objective safely yields nonnegative fitness
    f_inv, _ = compute_sga_fitness(-0.5, 0.5, is_valid=True, fitness_mode="inverse_error")
    f_dir, _ = compute_sga_fitness(-0.5, 0.5, is_valid=True, fitness_mode="direct_nonnegative")
    assert f_inv > 0.0
    assert f_dir == 0.0

    # Better metric strictly yields higher fitness
    f_hi, _ = compute_sga_fitness(0.95, 0.4, is_valid=True, fitness_mode="inverse_error", penalty=0.01, fitness_eps=0.05)
    f_lo, _ = compute_sga_fitness(0.75, 0.4, is_valid=True, fitness_mode="inverse_error", penalty=0.01, fitness_eps=0.05)
    assert f_hi > f_lo


def test_roulette_wheel_telu_case2_and_zero_total_fallback() -> None:
    # Fixed reference case: K1=650, K2=200, K3=0 (invalid), K4=350 -> total 1200
    pop = ["0101100", "0010010", "1111000", "0100011"]
    fits = [650.0, 200.0, 0.0, 350.0]
    rng = Random(42)
    pairs, info = roulette_wheel_select(pop, fits, rng)
    assert info["total_fitness"] == 1200.0
    assert not info["zero_total_fitness_fallback"]
    assert np.isclose(info["selection_probabilities"][0], 650.0 / 1200.0, atol=1e-5)
    assert info["selection_probabilities"][2] == 0.0
    assert info["wheel_intervals"][2] is None
    assert len(pairs) == 2
    # Zero-fitness chromosome K3 (index 2) must NEVER be selected
    for _ in range(50):
        ps, _ = roulette_wheel_select(pop, fits, rng)
        for a, b in ps:
            assert a != 2 and b != 2

    # Edge case: all chromosomes have 0 fitness -> safe uniform fallback, no division by zero
    pairs_z, info_z = roulette_wheel_select(pop, [0.0, 0.0, 0.0, 0.0], rng)
    assert info_z["zero_total_fitness_fallback"] is True
    assert len(pairs_z) == 2
    assert all(np.isclose(p, 0.25) for p in info_z["selection_probabilities"])


def test_one_point_crossover_and_per_bit_mutation() -> None:
    # Deterministic crossover always happens when P_c = 1.0
    p1 = "11111111"
    p2 = "00000000"
    c1, c2, meta = one_point_crossover(p1, p2, crossover_prob=1.0, rng=Random(7))
    assert meta["did_crossover"] is True
    cut = meta["cut_point_1based"]
    assert 1 <= cut <= 7
    assert c1 == "1" * cut + "0" * (8 - cut)
    assert c2 == "0" * cut + "1" * (8 - cut)

    # No crossover when P_c = 0.0
    c1_n, c2_n, meta_n = one_point_crossover(p1, p2, crossover_prob=0.0, rng=Random(7))
    assert meta_n["did_crossover"] is False
    assert (c1_n, c2_n) == (p1, p2)

    # Per-bit flip mutation: P_m = 1.0 flips every bit; P_m = 0.0 flips none
    m_all, flips_all = per_bit_mutation("101010", mutation_prob=1.0, rng=Random(1))
    assert m_all == "010101"
    assert len(flips_all) == 6
    m_none, flips_none = per_bit_mutation("101010", mutation_prob=0.0, rng=Random(1))
    assert m_none == "101010"
    assert len(flips_none) == 0


def test_sga_checkpoint_exact_resume_trace_and_random_control(tmp_path: Path) -> None:
    # Synthetic deterministic objective peaking around groups 1 and 9
    target = np.zeros(len(GROUP_SPECS), dtype=np.float64)
    target[1] = 0.65
    target[9] = 0.35

    def fake_eval(weights: np.ndarray, k: int, voting: str) -> dict[str, float]:
        dist = float(np.linalg.norm(weights - target))
        score = max(0.0, 1.0 - 0.8 * dist)
        return {"primary": score}

    for rep in ("binary_selection", "binary_weighting"):
        cfg = SGAConfig(
            representation=rep,
            population=8,
            generations=5,
            crossover_prob=0.85,
            mutation_prob=0.02,
            fitness_mode="inverse_error",
            fitness_eps=0.05,
            penalty=0.01,
            seeds=(11, 22),
            fixed_k=5,
            fixed_voting="distance",
        )
        # 1. Full uninterrupted run
        full_res = run_sga_search(fake_eval, "primary", cfg, checkpoint_path=None, fingerprint=f"fp_{rep}")

        # 2. Interrupted run paused after 3 generations, then resumed from atomic checkpoint
        ckpt = tmp_path / f"ckpt_{rep}.json"
        part = run_sga_search(
            fake_eval, "primary", cfg, checkpoint_path=ckpt, fingerprint=f"fp_{rep}",
            dataset_fingerprint="ds_abc", feature_fingerprint="feat_xyz", stop_after_gens=3,
        )
        assert part["status"] == "paused"
        assert part["completed_generations"] == 3
        assert ckpt.is_file()

        # Incompatible fingerprint must raise cleanly
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            run_sga_search(fake_eval, "primary", cfg, checkpoint_path=ckpt, fingerprint="WRONG_FP")

        # Exact deterministic resume must match uninterrupted run bit-for-bit!
        resumed = run_sga_search(
            fake_eval, "primary", cfg, checkpoint_path=ckpt, fingerprint=f"fp_{rep}",
            dataset_fingerprint="ds_abc", feature_fingerprint="feat_xyz",
        )
        assert resumed["status"] == "completed"
        assert resumed["winner"] == full_res["winner"]
        assert resumed["history"] == full_res["history"]

        # Verify Generation-1 trace completeness & manual verifiability
        tr11 = resumed["generation_1_traces"]["11"]
        assert len(tr11["generation_1_population"]) == 8
        assert len(tr11["generation_2_population"]) == 8
        assert len(tr11["selection"]["spin_random_numbers"]) == 8
        assert len(tr11["crossover_pairs"]) == 4
        assert tr11["total_bit_trials"] == 8 * cfg.chromosome_length
        md = format_sga_generation_trace_markdown(tr11)
        assert "Roulette Wheel" in md and "Best-Ever After Gen 2" in md

        # Verify best-ever monotonicity across generations within each seed
        for s in cfg.seeds:
            sh = [h["best_ever_fitness"] for h in resumed["history"] if h["seed"] == s]
            assert all(sh[i] <= sh[i + 1] + 1e-9 for i in range(len(sh) - 1))

        # Verify matched binary random control
        rnd = run_binary_random_control(fake_eval, "primary", cfg, budget_per_seed=12)
        assert rnd["status"] == "completed"
        assert len(rnd["finalists"]) == len(cfg.seeds)
        assert rnd["winner"]["is_valid"] is True


def test_sga_demo_summary_and_loader_guards(tmp_path: Path) -> None:
    from tcg.colab_demo_sga import format_sga_model_summary
    from tcg.model_loader_sga import load_locked_pipelines_v2_2_sga

    spec = {
        "franchise": {
            "representation": "binary_weighting",
            "bits": "0001" + "0000" * 11,
            "raw_integers": [1] + [0] * 11,
            "weights": [1.0] + [0.0] * 11,
            "active_dims": GROUP_SPECS[0].dim,
            "k": 5,
        },
        "identity": {
            "representation": "binary_selection",
            "bits": "010000000000",
            "raw_integers": [0, 1] + [0] * 10,
            "weights": [0.0, 1.0] + [0.0] * 10,
            "active_dims": GROUP_SPECS[1].dim,
            "k": 1,
        },
    }
    txt = format_sga_model_summary(spec)
    assert "CLASSROOM SGA" in txt
    assert "border_color_lab=1.000" in txt
    assert "header_hog=1.000" in txt

    with pytest.raises(FileNotFoundError):
        load_locked_pipelines_v2_2_sga(tmp_path)

    bad_cfg = tmp_path / "v2_2_sga" / "locked_config_v2_2_sga.json"
    bad_cfg.parent.mkdir(parents=True, exist_ok=True)
    bad_cfg.write_text('{"schema": "wrong_schema"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected v2.2 SGA schema"):
        load_locked_pipelines_v2_2_sga(tmp_path)


def test_sga_persists_checkpoint_and_rng_state_every_generation(tmp_path: Path) -> None:
    import json

    target = np.zeros(len(GROUP_SPECS), dtype=np.float64)
    target[0] = 0.5
    target[5] = 0.5

    def fake_eval(weights: np.ndarray, k: int, voting: str) -> dict[str, float]:
        return {"primary": max(0.0, 1.0 - float(np.linalg.norm(weights - target)))}

    cfg = SGAConfig(
        representation="binary_selection",
        population=6,
        generations=3,
        crossover_prob=0.85,
        mutation_prob=0.02,
        seeds=(11, 22),
        fixed_k=5,
        fixed_voting="distance",
    )
    uninterrupted = run_sga_search(fake_eval, "primary", cfg, checkpoint_path=None, fingerprint="every_gen_fp")

    ckpt = tmp_path / "every_gen_ckpt.json"
    total_gens = len(cfg.seeds) * cfg.generations
    for g in range(1, total_gens + 1):
        res = run_sga_search(
            fake_eval, "primary", cfg,
            checkpoint_path=ckpt, fingerprint="every_gen_fp",
            dataset_fingerprint="ds1", feature_fingerprint="ft1",
            stop_after_gens=g,
        )
        disk_state = json.loads(ckpt.read_text(encoding="utf-8"))
        assert disk_state["completed_generations"] == g
        assert disk_state["rng_state_persisted_every_generation"] is True
        assert disk_state["last_completed_rng_state"] is not None
        assert len(disk_state["last_completed_rng_state"]) == 3
        if g % cfg.generations != 0:
            assert disk_state["rng_state"] is not None
            assert res["status"] == "paused"
        else:
            seed_done = str(cfg.seeds[(g // cfg.generations) - 1])
            assert seed_done in disk_state["seed_final_rng_states"]
            assert disk_state["seed_final_rng_states"][seed_done] is not None

    assert res["status"] == "completed"
    assert res["winner"] == uninterrupted["winner"]
    assert res["history"] == uninterrupted["history"]


def test_binary_random_control_checkpoint_and_exact_rng_resume(tmp_path: Path) -> None:
    import json

    target = np.zeros(len(GROUP_SPECS), dtype=np.float64)
    target[2] = 1.0

    def fake_eval(weights: np.ndarray, k: int, voting: str) -> dict[str, float]:
        return {"primary": max(0.0, 1.0 - float(np.linalg.norm(weights - target)))}

    cfg = SGAConfig(
        representation="binary_weighting",
        population=6,
        generations=4,
        seeds=(11, 22),
        fixed_k=1,
        fixed_voting="distance",
    )
    full_rnd = run_binary_random_control(fake_eval, "primary", cfg, budget_per_seed=14)

    ckpt = tmp_path / "rnd_ckpt.json"
    paused = run_binary_random_control(
        fake_eval, "primary", cfg, budget_per_seed=14,
        checkpoint_path=ckpt, fingerprint="rnd_fp",
        dataset_fingerprint="ds1", feature_fingerprint="ft1",
        stop_after_steps=1,
    )
    assert paused["status"] == "paused"
    disk = json.loads(ckpt.read_text(encoding="utf-8"))
    assert disk["rng_state"] is not None
    assert disk["last_completed_rng_state"] is not None

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        run_binary_random_control(fake_eval, "primary", cfg, budget_per_seed=14, checkpoint_path=ckpt, fingerprint="BAD")
    with pytest.raises(ValueError, match="budget mismatch"):
        run_binary_random_control(fake_eval, "primary", cfg, budget_per_seed=15, checkpoint_path=ckpt, fingerprint="rnd_fp")

    resumed = run_binary_random_control(
        fake_eval, "primary", cfg, budget_per_seed=14,
        checkpoint_path=ckpt, fingerprint="rnd_fp",
        dataset_fingerprint="ds1", feature_fingerprint="ft1",
    )
    assert resumed["status"] == "completed"
    assert resumed["winner"] == full_rnd["winner"]
    assert resumed["history"] == full_rnd["history"]
    disk_done = json.loads(ckpt.read_text(encoding="utf-8"))
    assert set(disk_done["seed_final_rng_states"].keys()) == {"11", "22"}


