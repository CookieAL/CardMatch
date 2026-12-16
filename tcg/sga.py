"""Implementasi Simple Genetic Algorithm (SGA) Sesuai Materi Kuliah TEL-U untuk CardMatch v2.2.

Modul ini mengimplementasikan algoritma optimasi utama CardMatch v2.2 yang selaras
langsung dengan 4 materi kuliah Kecerdasan Buatan Universitas Telkom di `references/`:
- 12_Optimasi_AG_part1_2025-TELU.pdf (SGA biner, Roulette Wheel, 1-point crossover, mutasi per bit)
- 13_Optimasi_AG_case 1_2025-TELU.pdf (encoding biner 4-bit [0..15], pelacakan best-ever terpisah)
- 13_Optimasi_AG_case 2_2025-TELU.pdf (seleksi biner 0/1 dengan fitness=0 untuk kromosom tidak valid)
- 14_Optimasi_part3_2025-TELU.pdf (latihan soal SGA biner & kriteria penghentian)

Batasan metodologi utama:
1. Hanya memakai binary chromosome:
   - Kandidat A ("binary_selection", terpilih sebagai model utama): 12 bit (1 bit per feature group;
     0 = nonaktif, 1 = aktif dengan bobot merata; all-zero tidak valid -> fitness = 0).
   - Kandidat B ("binary_weighting"): 48 bit (4 bit per grup x 12 grup; tiap segmen 4-bit
     didekode menjadi integer q_g dalam {0..15}, lalu dinormalisasi w_g = q_g / sum(q)).
   Seluruh operator genetika bekerja langsung pada bit biner; bobot KNN hanyalah fenotipe hasil dekode.
2. Hanya memakai operator SGA murni (tanpa tournament, BLX-alpha, mutasi Gaussian, maupun elitisme):
   - Inisialisasi populasi biner acak dengan ukuran genap tetap (default N = 24).
   - Fitness function non-negatif:
       * "inverse_error" (Slide 31 Sesi 1): f(c) = 1 / (h(c) + fitness_eps), h(c) = error + penalti dimensi.
       * "direct_nonnegative" (Slide 29 Sesi 1): f(c) = max(0.0, M_val(c) - penalti dimensi).
   - Roulette Wheel Selection (P_i = f_i / sum(f), probabilitas kumulatif C_i, N putaran -> N/2 pasangan).
   - One-point crossover (default P_c = 0.85, memilih crossover point acak di {1..L-1} lalu menukar bagian bit setelah titik tersebut).
   - Per-bit binary flip mutation (Skema 1, default P_m = 0.01 per bit).
   - Generational replacement penuh dengan pelacakan best-ever chromosome terpisah.
   - Kriteria berhenti: target fitness tercapai atau mencapai generasi maksimum (default 30).
3. Dilengkapi checkpoint JSON atomik per generasi beserta penyimpanan status RNG Python,
   evaluation cache agar kromosom identik tidak dihitung ulang, recorded SGA trace Generasi-1,
   serta pembanding Matched Binary Random Search pada ruang biner yang sama.

Modul historis `tcg/ga_v2.py` (GA bernilai real v2/v2.1) tetap dilestarikan utuh sebagai arsip pembanding.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any, Callable

import numpy as np

from .common import read_json, write_json
from .features_v2 import GROUP_NAMES, GROUP_SPECS, TOTAL_DIM_V2

SGA_CHECKPOINT_SCHEMA = "cardmatch_sga_checkpoint_v1"
SGA_RANDOM_CONTROL_CHECKPOINT_SCHEMA = "cardmatch_sga_random_control_checkpoint_v1"
VALID_REPRESENTATIONS = ("binary_selection", "binary_weighting")
VALID_FITNESS_MODES = ("inverse_error", "direct_nonnegative")


@dataclass
class SGAConfig:
    """Konfigurasi parameter utama untuk satu sesi optimasi Classroom SGA.

    Mengatur representasi kromosom (12-bit atau 48-bit), ukuran populasi genap N,
    batas generasi maksimum, probabilitas crossover (P_c) dan mutasi per bit (P_m),
    mode fitness function, daftar random seed untuk reproducibility, serta parameter KNN tetap.
    """

    representation: str = "binary_weighting"  # "binary_selection" (12-bit) | "binary_weighting" (48-bit)
    bits_per_group: int = 4                   # 1 bit/grup untuk seleksi biner, 4 bit/grup untuk pembobotan
    population: int = 24                      # Harus genap >= 2 agar dapat dipasangkan menjadi N/2 pasang parent
    generations: int = 30                     # Batas maksimum generasi per seed
    crossover_prob: float = 0.85              # Peluang one-point crossover (P_c)
    mutation_prob: float = 0.01               # Peluang balik bit per posisi gen (P_m, Skema 1 TEL-U)
    fitness_mode: str = "inverse_error"       # "inverse_error" (Slide 31) | "direct_nonnegative" (Slide 29)
    fitness_eps: float = 0.05                 # Konstanta positif kecil agar penyebut 1/(h(c) + eps) tidak nol
    penalty: float = 0.01                     # Penalti proporsi dimensi aktif (lambda) agar subset tetap ringkas
    target_fitness: float | None = None       # Target fitness opsional untuk penghentian dini
    seeds: tuple[int, ...] = (11, 22, 33)     # Tiga random seed independen untuk menguji stabilitas evolusi
    fixed_k: int = 5                          # Nilai K KNN tetap selama pencarian SGA (5 untuk Franchise, 1 untuk Identity)
    fixed_voting: str = "distance"            # Mode voting KNN tetap ("distance")
    record_gen1_trace: bool = True            # Simpan recorded SGA trace Generasi-1 -> Generasi-2 untuk verifikasi manual

    def __post_init__(self) -> None:
        if self.representation not in VALID_REPRESENTATIONS:
            raise ValueError(f"Unsupported representation: {self.representation}")
        if self.representation == "binary_selection":
            self.bits_per_group = 1
        elif self.bits_per_group < 1:
            raise ValueError("bits_per_group must be >= 1")
        if self.population < 2 or self.population % 2 != 0:
            raise ValueError(f"SGA population must be an even integer >= 2, got {self.population}")
        if self.generations < 1:
            raise ValueError("generations must be >= 1")
        if not (0.0 <= self.crossover_prob <= 1.0):
            raise ValueError("crossover_prob must be in [0, 1]")
        if not (0.0 <= self.mutation_prob <= 1.0):
            raise ValueError("mutation_prob must be in [0, 1]")
        if self.fitness_mode not in VALID_FITNESS_MODES:
            raise ValueError(f"Unsupported fitness_mode: {self.fitness_mode}")
        if self.fitness_eps <= 0.0:
            raise ValueError("fitness_eps must be > 0")
        self.seeds = tuple(int(s) for s in self.seeds)

    @property
    def chromosome_length(self) -> int:
        return len(GROUP_SPECS) * int(self.bits_per_group)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        d["chromosome_length"] = self.chromosome_length
        return d


@dataclass(frozen=True)
class DecodedChromosome:
    bits: str
    representation: str
    bits_per_group: int
    raw_integers: tuple[int, ...]
    weights: tuple[float, ...] | None
    is_valid: bool
    active_groups: int
    active_dims: int
    active_feature_fraction: float
    active_group_names: tuple[str, ...]
    weight_cache_key: str


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    write_json(tmp, obj)
    tmp.replace(path)


def decode_chromosome(
    bits: str,
    representation: str = "binary_weighting",
    bits_per_group: int | None = None,
) -> DecodedChromosome:
    """Mendekode binary chromosome menjadi bobot 12 feature group ternormalisasi untuk KNN.

    Input:
      - bits: string biner sepanjang 12 (binary_selection) atau 48 (binary_weighting).
      - representation: "binary_selection" (Kandidat A) atau "binary_weighting" (Kandidat B).
      - bits_per_group: jumlah bit per grup (otomatis 1 pada binary_selection, default 4 pada binary_weighting).

    Output:
      DecodedChromosome berisi bilangan bulat mentah tiap grup, bobot ternormalisasi
      yang berjumlah 1.0 (atau None bila all-zero), status validitas, jumlah dimensi aktif,
      serta kunci cache (`weight_cache_key`) agar kombinasi bobot yang ekuivalen tidak dihitung ulang.

    Alasan matematis & edge case:
      - Pada Kandidat A (12-bit), setiap bit b_g menentukan apakah grup ke-g aktif (1) atau nonaktif (0),
        sehingga bobotnya w_g = b_g / sum(b).
      - Pada Kandidat B (48-bit), tiap potongan 4-bit dikonversi dari biner ke integer q_g dalam [0..15],
        lalu dinormalisasi w_g = q_g / sum(q).
      - Jika seluruh bit bernilai '0' (total == 0), tidak ada fitur yang bisa dipakai KNN.
        Kromosom ditandai is_valid=False sehingga menerima fitness = 0.0 (sesuai Studi Kasus 2 TEL-U).
    """
    if representation not in VALID_REPRESENTATIONS:
        raise ValueError(f"Unsupported representation: {representation}")
    bpg = 1 if representation == "binary_selection" else int(bits_per_group or 4)
    n_groups = len(GROUP_SPECS)
    expected_len = n_groups * bpg
    if not isinstance(bits, str) or len(bits) != expected_len or any(ch not in ("0", "1") for ch in bits):
        raise ValueError(f"Expected {expected_len}-bit binary string of '0'/'1', got len={len(str(bits))}")

    # Ubah tiap segmen biner milik 12 feature group menjadi bilangan bulat non-negatif.
    raw_ints: list[int] = []
    for g in range(n_groups):
        seg = bits[g * bpg : (g + 1) * bpg]
        raw_ints.append(int(seg, 2))

    # Edge case all-zero: seluruh fitur mati, tandai tidak valid agar fitness menjadi 0.0.
    total = sum(raw_ints)
    if total <= 0:
        return DecodedChromosome(
            bits=bits,
            representation=representation,
            bits_per_group=bpg,
            raw_integers=tuple(raw_ints),
            weights=None,
            is_valid=False,
            active_groups=0,
            active_dims=0,
            active_feature_fraction=0.0,
            active_group_names=(),
            weight_cache_key="INVALID_ALL_ZERO",
        )

    # Normalisasi bobot ke simplex (sum(w_g) = 1.0) dan hitung total dimensi fitur aktif.
    weights = tuple(q / float(total) for q in raw_ints)
    active_groups = 0
    active_dims = 0
    active_names: list[str] = []
    for w_g, spec in zip(weights, GROUP_SPECS):
        if w_g > 0.0:
            active_groups += 1
            active_dims += spec.dim
            active_names.append(spec.name)
    frac = active_dims / float(TOTAL_DIM_V2)
    w_key = "w=" + ",".join(f"{w:.6f}" for w in weights)
    return DecodedChromosome(
        bits=bits,
        representation=representation,
        bits_per_group=bpg,
        raw_integers=tuple(raw_ints),
        weights=weights,
        is_valid=True,
        active_groups=active_groups,
        active_dims=active_dims,
        active_feature_fraction=frac,
        active_group_names=tuple(active_names),
        weight_cache_key=w_key,
    )


def compute_sga_fitness(
    primary_metric: float,
    active_feature_fraction: float,
    is_valid: bool,
    fitness_mode: str = "inverse_error",
    penalty: float = 0.01,
    fitness_eps: float = 0.05,
) -> tuple[float, float]:
    """Menghitung nilai fitness non-negatif untuk Roulette Wheel Selection beserta error cost.

    Input:
      - primary_metric: skor performa KNN pada validation set (rentang [0, 1]).
      - active_feature_fraction: rasio dimensi aktif dibagi 922 (memberi dorongan efisiensi fitur).
      - is_valid: False bila kromosom all-zero.
      - fitness_mode: "inverse_error" (dipakai Franchise) atau "direct_nonnegative" (dipakai Identity).
      - penalty: bobot penalti dimensi aktif (default lambda = 0.01).
      - fitness_eps: konstanta kecil positif pada mode inverse_error (default 0.05).

    Output:
      Tuple (fitness, error_cost), dengan fitness dijamin >= 0.0 agar probabilitas Roulette Wheel valid.

    Rumus & kaitan kuliah:
      - Kromosom all-zero -> (0.0, 1.0) sehingga area Roulette Wheel kosong (P_i = 0).
      - "inverse_error" (Slide 31 Sesi 1): h(c) = max(0, (1 - M_val) + lambda * frac_dims),
        lalu f(c) = 1 / (h(c) + eps). Makin kecil error & dimensi, makin tinggi nilai fitness.
      - "direct_nonnegative" (Slide 29 Sesi 1): f(c) = max(0, M_val - lambda * frac_dims).
    """
    if not is_valid or not np.isfinite(primary_metric):
        return 0.0, 1.0
    m = float(primary_metric)
    pen = float(penalty) * float(active_feature_fraction)
    err_cost = max(0.0, (1.0 - m) + pen)
    if fitness_mode == "inverse_error":
        fit = 1.0 / (err_cost + float(fitness_eps))
    elif fitness_mode == "direct_nonnegative":
        fit = max(0.0, m - pen)
    else:
        raise ValueError(f"Unsupported fitness_mode: {fitness_mode}")
    return float(max(0.0, fit)), float(err_cost)


def sga_ranking_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """Kunci pembanding deterministik untuk menentukan kromosom terbaik (nilai tuple terkecil menang).

    Urutan prioritas tie-breaking:
    1. Kromosom valid selalu di atas kromosom all-zero.
    2. Nilai fitness lebih tinggi (dinegasikan agar min() memilih yang terbesar).
    3. Jumlah dimensi fitur aktif lebih sedikit (lebih ringkas & cepat di KNN).
    4. Jumlah feature group aktif lebih sedikit.
    5. Urutan leksikografis string bit agar pemenang selalu deterministik.
    """
    return (
        0 if record.get("is_valid", False) else 1,
        -round(float(record["fitness"]), 8),
        int(record["active_dims"]),
        int(record["active_groups"]),
        str(record["bits"]),
    )


def init_binary_population(population_size: int, chromosome_length: int, rng: Random) -> list[str]:
    """Membangkitkan populasi awal berukuran tetap secara acak murni dalam bentuk string biner '0'/'1'.

    Setiap posisi bit dipilih independen dengan peluang 0.5 menggunakan objek Random bertipe
    terkontrol (`rng`), sehingga hasil inisialisasi selalu identik untuk random seed yang sama.
    """
    return [
        "".join("1" if rng.random() < 0.5 else "0" for _ in range(chromosome_length))
        for _ in range(population_size)
    ]


def roulette_wheel_select(
    population: list[str],
    fitnesses: list[float],
    rng: Random,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Menjalankan Roulette Wheel Selection sesuai materi kuliah TEL-U (Sesi 1 Slide 33-38).

    Cara kerja matematis:
      1. Hitung total fitness populasi: F_total = sum(f_i).
      2. Hitung probabilitas seleksi tiap individu: P_i = f_i / F_total.
         Kromosom dengan fitness lebih besar mendapat porsi area roda lebih lebar.
      3. Bangun probabilitas kumulatif C_i = sum_{j<=i} P_j sebagai garis bilangan [0, 1].
      4. Lakukan Roulette Wheel Selection sebanyak N kali dengan angka acak r dalam [0, 1).
         Individu pertama dengan p_i > 0 dan r <= C_i terpilih sebagai parent, lalu dipasangkan
         berurutan menjadi N/2 pasang parent: (sel[0], sel[1]), (sel[2], sel[3]), dan seterusnya.

    Edge case yang ditangani:
      - Nilai fitness negatif atau NaN dijepit ke 0.0.
      - Kromosom tidak valid (fitness == 0.0) mendapat P_i = 0.0 dan interval None sehingga
        tidak pernah terpilih selama F_total > 0.
      - Jika seluruh populasi kebetulan bernilai 0 (F_total <= 0), fungsi otomatis memakai
        distribusi seragam P_i = 1/N agar terhindar dari pembagian dengan nol.

    Output:
      Tuple (pairs, details), berisi daftar indeks pasangan parent dan tabel lengkap P_i, C_i,
      interval roulette, serta angka seleksi r untuk keperluan audit dan pembelajaran.
    """
    n = len(population)
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Population size must be even >= 2, got {n}")
    clean_f = [max(0.0, float(f)) if np.isfinite(f) else 0.0 for f in fitnesses]
    total_f = float(sum(clean_f))
    zero_fallback = total_f <= 0.0

    # Langkah 1: Hitung probabilitas seleksi P_i (atau 1/N jika seluruh fitness bernilai nol).
    if zero_fallback:
        probs = [1.0 / n for _ in range(n)]
    else:
        probs = [f / total_f for f in clean_f]

    # Langkah 2: Susun garis bilangan probabilitas kumulatif C_i dan interval area tiap kromosom.
    cum_probs: list[float] = []
    intervals: list[list[float] | None] = []
    running = 0.0
    last_pos_idx = n - 1
    for i, p in enumerate(probs):
        start = running
        running += p
        if p > 0.0:
            last_pos_idx = i
        cum_probs.append(min(1.0, running))
        intervals.append([round(start, 6), round(min(1.0, running), 6)] if p > 0.0 else None)
    # Kunci ujung individu positif terakhir tepat di 1.0 agar error pembulatan float tidak meleset.
    if cum_probs:
        cum_probs[last_pos_idx] = 1.0

    # Langkah 3: Putar roda sebanyak N kali dan cari kromosom yang memuat angka acak r.
    spin_rands: list[float] = []
    selected_indices: list[int] = []
    for _ in range(n):
        r = rng.random()
        spin_rands.append(r)
        chosen = last_pos_idx
        for i, (p, c_end) in enumerate(zip(probs, cum_probs)):
            if p > 0.0 and r <= c_end:
                chosen = i
                break
        selected_indices.append(chosen)

    # Pasangkan hasil seleksi secara berurutan menjadi N/2 pasang parent.
    pairs: list[tuple[int, int]] = [
        (selected_indices[i], selected_indices[i + 1]) for i in range(0, n, 2)
    ]
    details = {
        "total_fitness": total_f,
        "zero_total_fitness_fallback": zero_fallback,
        "selection_probabilities": [round(p, 6) for p in probs],
        "cumulative_probabilities": [round(c, 6) for c in cum_probs],
        "wheel_intervals": intervals,
        "spin_random_numbers": [round(r, 6) for r in spin_rands],
        "selected_parent_indices_0based": selected_indices,
        "selected_parent_labels": [f"K{idx + 1}" for idx in selected_indices],
        "parent_pairs_0based": [[a, b] for a, b in pairs],
        "parent_pairs_labels": [[f"K{a + 1}", f"K{b + 1}"] for a, b in pairs],
    }
    return pairs, details


def one_point_crossover(
    parent1: str,
    parent2: str,
    crossover_prob: float,
    rng: Random,
) -> tuple[str, str, dict[str, Any]]:
    """Menjalankan one-point binary crossover untuk sepasang parent (TEL-U Sesi 1 Slide 39-40).

    Cara kerja:
      - Ambil bilangan acak R dalam [0, 1).
      - Jika R < P_c (default 0.85), pilih crossover point acak `cut` di {1..L-1} dari kiri
        (sesuai Studi Kasus 1 Slide 9), lalu tukar bagian bit setelah titik tersebut dari kedua parent:
          child1 = parent1[:cut] + parent2[cut:]
          child2 = parent2[:cut] + parent1[cut:]
      - Jika R >= P_c, tidak terjadi crossover dan kedua parent disalin utuh menjadi offspring.

    Output:
      Tuple (child1, child2, metadata) berisi dua string biner offspring beserta catatan R dan crossover point.
    """
    length = len(parent1)
    if length != len(parent2) or length < 2:
        raise ValueError("Parents must have equal length >= 2")
    r = rng.random()
    # Lakukan persilangan 1 titik hanya jika bilangan acak R lebih kecil dari P_c.
    if r < crossover_prob:
        cut = rng.randint(1, length - 1)
        c1 = parent1[:cut] + parent2[cut:]
        c2 = parent2[:cut] + parent1[cut:]
        return c1, c2, {
            "rand": round(r, 6),
            "did_crossover": True,
            "cut_point_1based": cut,
        }
    return parent1, parent2, {
        "rand": round(r, 6),
        "did_crossover": False,
        "cut_point_1based": None,
    }


def per_bit_mutation(
    chromosome: str,
    mutation_prob: float,
    rng: Random,
) -> tuple[str, list[dict[str, Any]]]:
    """Menjalankan mutasi bit-flip per gen (Skema 1 TEL-U, Slide 41-43).

    Setiap bit memiliki peluang P_m (default 0.01) untuk berubah.
    Jika bilangan random r < P_m, bit dibalik dari '0' ke '1' atau dari '1' ke '0'.
    Mutasi menjaga keragaman populasi agar SGA tidak cepat terjebak di solusi lokal.

    Output:
      Tuple (mutated_chromosome, flips) berisi string biner hasil mutasi dan daftar
      posisi bit (1-based) yang benar-benar berubah.
    """
    bits = list(chromosome)
    flips: list[dict[str, Any]] = []
    # Uji setiap posisi bit satu per satu terhadap peluang mutasi P_m.
    for i, ch in enumerate(bits):
        r = rng.random()
        if r < mutation_prob:
            new_ch = "1" if ch == "0" else "0"
            bits[i] = new_ch
            flips.append({
                "bit_position_1based": i + 1,
                "rand": round(r, 6),
                "before": ch,
                "after": new_ch,
            })
    return "".join(bits), flips


def _breed_sga_generation(
    population: list[str],
    fitnesses: list[float],
    cfg: SGAConfig,
    rng: Random,
) -> tuple[list[str], dict[str, Any]]:
    """Menjalankan satu siklus reproduksi SGA penuh untuk membentuk generasi berikutnya.

    Alur berurutan sesuai flowchart kuliah TEL-U:
      Roulette Wheel Selection -> One-Point Crossover -> Per-Bit Mutation -> Generational Replacement.
    Seluruh N offspring menggantikan N individu generasi sebelumnya tanpa menyuntikkan elite ke populasi.
    """
    pairs, sel_info = roulette_wheel_select(population, fitnesses, rng)
    crossover_records: list[dict[str, Any]] = []
    pre_mut_children: list[str] = []

    for pair_idx, (ia, ib) in enumerate(pairs, start=1):
        pa, pb = population[ia], population[ib]
        c1, c2, cx_meta = one_point_crossover(pa, pb, cfg.crossover_prob, rng)
        pre_mut_children.extend([c1, c2])
        crossover_records.append({
            "pair_index": pair_idx,
            "parent_a_label": f"K{ia + 1}",
            "parent_b_label": f"K{ib + 1}",
            "parent_a_bits": pa,
            "parent_b_bits": pb,
            **cx_meta,
            "child_1_pre_mut": c1,
            "child_2_pre_mut": c2,
        })

    mutated_children: list[str] = []
    mutation_records: list[dict[str, Any]] = []
    total_flips = 0
    for child_idx, child_bits in enumerate(pre_mut_children, start=1):
        m_bits, flips = per_bit_mutation(child_bits, cfg.mutation_prob, rng)
        mutated_children.append(m_bits)
        total_flips += len(flips)
        mutation_records.append({
            "child_index": child_idx,
            "child_label": f"K{child_idx}'",
            "before_bits": child_bits,
            "after_bits": m_bits,
            "num_flips": len(flips),
            "flipped_bits": flips,
        })

    breed_trace = {
        "selection": sel_info,
        "crossover_prob": cfg.crossover_prob,
        "crossover_pairs": crossover_records,
        "mutation_prob": cfg.mutation_prob,
        "total_bit_trials": len(pre_mut_children) * cfg.chromosome_length,
        "total_bit_flips": total_flips,
        "mutations": mutation_records,
    }
    return mutated_children, breed_trace


def _pack_eval_record(
    decoded: DecodedChromosome,
    metrics: dict[str, float],
    primary_metric_key: str,
    cfg: SGAConfig,
) -> dict[str, Any]:
    primary = float(metrics[primary_metric_key]) if decoded.is_valid else 0.0
    fit, err_cost = compute_sga_fitness(
        primary_metric=primary,
        active_feature_fraction=decoded.active_feature_fraction,
        is_valid=decoded.is_valid,
        fitness_mode=cfg.fitness_mode,
        penalty=cfg.penalty,
        fitness_eps=cfg.fitness_eps,
    )
    return {
        "bits": decoded.bits,
        "representation": decoded.representation,
        "bits_per_group": decoded.bits_per_group,
        "is_valid": decoded.is_valid,
        "raw_integers": list(decoded.raw_integers),
        "weights": list(decoded.weights) if decoded.weights is not None else [0.0] * len(GROUP_SPECS),
        "k": int(cfg.fixed_k),
        "voting": str(cfg.fixed_voting),
        "primary_metric": round(primary, 6),
        "error_cost": round(err_cost, 6),
        "fitness": round(fit, 6),
        "metrics": {m: round(float(v), 6) for m, v in metrics.items()} if decoded.is_valid else {},
        "active_groups": decoded.active_groups,
        "active_dims": decoded.active_dims,
        "active_feature_fraction": round(decoded.active_feature_fraction, 5),
        "active_group_names": list(decoded.active_group_names),
        "weight_cache_key": decoded.weight_cache_key,
    }


def run_sga_search(
    eval_fn: Callable[[np.ndarray, int, str], dict[str, float]],
    primary_metric_key: str,
    cfg: SGAConfig,
    checkpoint_path: Path | None = None,
    fingerprint: str = "default",
    dataset_fingerprint: str = "",
    feature_fingerprint: str = "",
    stop_after_gens: int | None = None,
) -> dict[str, Any]:
    """Menjalankan pencarian Classroom SGA multi-seed lengkap dengan checkpoint atomik per generasi.

    Input:
      - eval_fn: fungsi evaluator validasi KNN (menerima weights, k, voting -> dict metrik).
      - primary_metric_key: nama kunci metrik utama di hasil eval_fn yang masuk ke fitness function.
      - cfg: SGAConfig (representasi, N, G_max, P_c, P_m, fitness_mode, seeds).
      - checkpoint_path: lokasi simpan checkpoint JSON (jika sudah ada dan fingerprint cocok,
        pencarian dilanjutkan persis dari generasi & status RNG terakhir).
      - fingerprint / dataset_fingerprint / feature_fingerprint: pengaman kompatibilitas checkpoint.
      - stop_after_gens: batas berhenti opsional untuk uji pause/resume deterministik.

    Output:
      Dictionary berisi pemenang terbaik lintas seed (`winner`), finalis per seed, riwayat per
      generasi (`history`), jejak Generasi-1 terekam (`generation_1_traces`), serta jumlah
      evaluasi bobot unik.

    Catatan desain:
      - Evaluasi bobot yang sudah pernah dihitung disimpan di `weight_eval_cache` sehingga
        kromosom duplikat tidak memicu perhitungan KNN ulang.
      - Pelacakan `best_ever_by_seed` dan `best_ever_overall` dilakukan terpisah dari populasi
        aktif (sesuai Studi Kasus 1 Slide 11 dan Sesi 1 Slide 45).
    """
    t_start = perf_counter()

    if checkpoint_path is not None and checkpoint_path.is_file():
        state = read_json(checkpoint_path)
        if state.get("schema") != SGA_CHECKPOINT_SCHEMA:
            raise ValueError(f"Incompatible SGA checkpoint schema: {state.get('schema')}")
        if state.get("fingerprint") != fingerprint:
            raise ValueError(
                f"SGA checkpoint fingerprint mismatch: got {state.get('fingerprint')}, expected {fingerprint}"
            )
        if dataset_fingerprint and state.get("dataset_fingerprint") not in ("", dataset_fingerprint):
            raise ValueError("SGA checkpoint dataset_fingerprint mismatch.")
        if feature_fingerprint and state.get("feature_fingerprint") not in ("", feature_fingerprint):
            raise ValueError("SGA checkpoint feature_fingerprint mismatch.")
    else:
        state = {
            "schema": SGA_CHECKPOINT_SCHEMA,
            "fingerprint": fingerprint,
            "dataset_fingerprint": dataset_fingerprint,
            "feature_fingerprint": feature_fingerprint,
            "config": cfg.to_dict(),
            "status": "in_progress",
            "seed_index": 0,
            "generation_in_seed": 0,
            "population": None,
            "rng_state": None,
            "last_completed_rng_state": None,
            "seed_final_rng_states": {},
            "rng_state_persisted_every_generation": True,
            "best_ever_by_seed": {},
            "best_ever_overall": None,
            "history": [],
            "weight_eval_cache": {},
            "generation_1_traces": {},
            "pending_gen1_trace": None,
        }

    history: list[dict[str, Any]] = state["history"]
    weight_cache: dict[str, dict[str, float]] = state["weight_eval_cache"]
    best_by_seed: dict[str, dict[str, Any]] = state["best_ever_by_seed"]

    def eval_chromosome(bits: str) -> dict[str, Any]:
        dec = decode_chromosome(bits, cfg.representation, cfg.bits_per_group)
        if not dec.is_valid or dec.weights is None:
            return _pack_eval_record(dec, {}, primary_metric_key, cfg)
        wkey = dec.weight_cache_key
        if wkey not in weight_cache:
            raw_m = eval_fn(np.asarray(dec.weights, dtype=np.float64), int(cfg.fixed_k), str(cfg.fixed_voting))
            weight_cache[wkey] = {k: float(v) for k, v in raw_m.items()}
        return _pack_eval_record(dec, weight_cache[wkey], primary_metric_key, cfg)

    while state["seed_index"] < len(cfg.seeds):
        si = int(state["seed_index"])
        gi = int(state["generation_in_seed"])
        seed = int(cfg.seeds[si])
        seed_key = str(seed)

        rng = Random(seed)
        if gi == 0:
            pop = init_binary_population(cfg.population, cfg.chromosome_length, rng)
            state["pending_gen1_trace"] = None
        else:
            ver, rng_data, gauss_next = state["rng_state"]
            rng.setstate((ver, tuple(rng_data), gauss_next))
            pop = list(state["population"])

        # Langkah 2 (Flowchart TEL-U): Evaluasi fitness setiap kromosom pada populasi generasi aktif.
        gen_records = [eval_chromosome(bits) for bits in pop]
        gen_fitnesses = [float(r["fitness"]) for r in gen_records]
        gen_best = min(gen_records, key=sga_ranking_key)
        mean_fit = float(np.mean(gen_fitnesses))
        valid_count = sum(1 for r in gen_records if r["is_valid"])
        unique_in_pop = len(set(pop))

        # Pelacakan best-ever terpisah (tanpa elitisme): hanya diperbarui bila muncul individu lebih baik.
        prev_best_seed = best_by_seed.get(seed_key)
        if prev_best_seed is None or sga_ranking_key(gen_best) < sga_ranking_key(prev_best_seed):
            best_by_seed[seed_key] = {**gen_best, "found_at_generation": gi + 1, "seed": seed}
        best_seed_now = best_by_seed[seed_key]

        prev_overall = state.get("best_ever_overall")
        if prev_overall is None or sga_ranking_key(best_seed_now) < sga_ranking_key(prev_overall):
            state["best_ever_overall"] = dict(best_seed_now)

        # Lengkapi jejak audit Generasi-1 tepat setelah populasi Generasi-2 selesai dievaluasi.
        if gi == 1 and state.get("pending_gen1_trace") is not None:
            tr = state["pending_gen1_trace"]
            tr["generation_2_population"] = [
                {
                    "label": f"K{i + 1}'",
                    "bits": r["bits"],
                    "raw_integers": r["raw_integers"],
                    "weights": [round(w, 4) for w in r["weights"]],
                    "is_valid": r["is_valid"],
                    "primary_metric": r["primary_metric"],
                    "active_dims": r["active_dims"],
                    "fitness": r["fitness"],
                }
                for i, r in enumerate(gen_records)
            ]
            tr["generation_2_best"] = {
                "bits": gen_best["bits"],
                "fitness": gen_best["fitness"],
                "primary_metric": gen_best["primary_metric"],
                "active_dims": gen_best["active_dims"],
                "active_group_names": gen_best["active_group_names"],
            }
            tr["best_ever_after_gen2"] = {
                "bits": best_seed_now["bits"],
                "fitness": best_seed_now["fitness"],
                "primary_metric": best_seed_now["primary_metric"],
                "active_dims": best_seed_now["active_dims"],
                "found_at_generation": best_seed_now["found_at_generation"],
            }
            state["generation_1_traces"][seed_key] = tr
            state["pending_gen1_trace"] = None

        history.append({
            "seed": seed,
            "generation": gi + 1,
            "gen_best_fitness": gen_best["fitness"],
            "gen_best_primary_metric": gen_best["primary_metric"],
            "gen_mean_fitness": round(mean_fit, 6),
            "gen_valid_count": valid_count,
            "gen_unique_chromosomes": unique_in_pop,
            "best_ever_fitness": best_seed_now["fitness"],
            "best_ever_primary_metric": best_seed_now["primary_metric"],
            "best_ever_active_groups": best_seed_now["active_groups"],
            "best_ever_active_dims": best_seed_now["active_dims"],
            "best_ever_active_feature_fraction": best_seed_now["active_feature_fraction"],
            "best_ever_bits": best_seed_now["bits"],
            "best_ever_metrics": best_seed_now["metrics"],
            "unique_weight_evals_so_far": len(weight_cache),
        })

        # Cek kriteria berhenti: target fitness tercapai ATAU sudah mencapai batas generasi maksimum.
        target_reached = (
            cfg.target_fitness is not None
            and float(best_seed_now["fitness"]) >= float(cfg.target_fitness)
        )
        seed_done = target_reached or (gi + 1 >= cfg.generations)

        if not seed_done:
            # Bentuk populasi generasi berikutnya lewat seleksi, crossover, dan mutasi lalu simpan status RNG.
            next_pop, breed_trace = _breed_sga_generation(pop, gen_fitnesses, cfg, rng)
            if gi == 0 and cfg.record_gen1_trace:
                state["pending_gen1_trace"] = {
                    "seed": seed,
                    "representation": cfg.representation,
                    "bits_per_group": cfg.bits_per_group,
                    "chromosome_length": cfg.chromosome_length,
                    "fitness_mode": cfg.fitness_mode,
                    "fitness_eps": cfg.fitness_eps,
                    "penalty": cfg.penalty,
                    "group_names": list(GROUP_NAMES),
                    "generation_1_population": [
                        {
                            "label": f"K{i + 1}",
                            "bits": r["bits"],
                            "raw_integers": r["raw_integers"],
                            "weights": [round(w, 4) for w in r["weights"]],
                            "is_valid": r["is_valid"],
                            "primary_metric": r["primary_metric"],
                            "active_dims": r["active_dims"],
                            "fitness": r["fitness"],
                        }
                        for i, r in enumerate(gen_records)
                    ],
                    "generation_1_best": {
                        "bits": gen_best["bits"],
                        "fitness": gen_best["fitness"],
                        "primary_metric": gen_best["primary_metric"],
                        "active_dims": gen_best["active_dims"],
                        "active_group_names": gen_best["active_group_names"],
                    },
                    **breed_trace,
                }
            rng_snapshot = rng.getstate()
            state["population"] = next_pop
            state["rng_state"] = rng_snapshot
            state["last_completed_rng_state"] = rng_snapshot
            state["generation_in_seed"] = gi + 1
        else:
            rng_snapshot = rng.getstate()
            state.setdefault("seed_final_rng_states", {})[seed_key] = rng_snapshot
            state["last_completed_rng_state"] = rng_snapshot
            state["seed_index"] = si + 1
            state["generation_in_seed"] = 0
            state["population"] = None
            state["rng_state"] = None
            state["pending_gen1_trace"] = None

        state["rng_state_persisted_every_generation"] = True
        state["last_seed"] = seed
        state["last_generation"] = gi + 1
        state["last_population_fitnesses"] = gen_fitnesses
        state["completed_generations"] = len(history)
        if state["seed_index"] >= len(cfg.seeds):
            state["status"] = "completed"

        if checkpoint_path is not None:
            _atomic_json(checkpoint_path, state)

        if stop_after_gens is not None and len(history) >= stop_after_gens and state["status"] != "completed":
            return {
                "status": "paused",
                "completed_generations": len(history),
                "state": state,
            }

    finalists = [best_by_seed[str(s)] for s in cfg.seeds if str(s) in best_by_seed]
    winner = min(finalists, key=sga_ranking_key)
    elapsed = perf_counter() - t_start

    return {
        "status": "completed",
        "representation": cfg.representation,
        "winner": winner,
        "finalists": finalists,
        "history": history,
        "generation_1_traces": state["generation_1_traces"],
        "unique_weight_evaluations": len(weight_cache),
        "nominal_slots": len(history) * cfg.population,
        "elapsed_seconds": round(elapsed, 3),
        "config": cfg.to_dict(),
    }


def run_binary_random_control(
    eval_fn: Callable[[np.ndarray, int, str], dict[str, float]],
    primary_metric_key: str,
    cfg: SGAConfig,
    budget_per_seed: int,
    checkpoint_path: Path | None = None,
    fingerprint: str = "default",
    dataset_fingerprint: str = "",
    feature_fingerprint: str = "",
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Pembanding non-evolusioner (Matched Binary Random Search) pada ruang biner yang sama persis.

    Menggunakan representasi biner (12-bit atau 48-bit), fungsi dekode, fitness function,
    daftar seed (dengan offset deterministik +20000), dan anggaran evaluasi unik per seed
    yang setara dengan SGA agar kontribusi operator evolusi bisa dinilai secara adil.
    Mendukung checkpoint atomik beserta resume status RNG Python.
    """
    t_start = perf_counter()

    if checkpoint_path is not None and checkpoint_path.is_file():
        state = read_json(checkpoint_path)
        if state.get("schema") != SGA_RANDOM_CONTROL_CHECKPOINT_SCHEMA:
            raise ValueError(f"Incompatible random-control checkpoint schema: {state.get('schema')}")
        if state.get("fingerprint") != fingerprint:
            raise ValueError(
                f"Random-control checkpoint fingerprint mismatch: got {state.get('fingerprint')}, expected {fingerprint}"
            )
        if dataset_fingerprint and state.get("dataset_fingerprint") not in ("", dataset_fingerprint):
            raise ValueError("Random-control checkpoint dataset_fingerprint mismatch.")
        if feature_fingerprint and state.get("feature_fingerprint") not in ("", feature_fingerprint):
            raise ValueError("Random-control checkpoint feature_fingerprint mismatch.")
        if int(state.get("budget_per_seed", -1)) != int(budget_per_seed):
            raise ValueError(
                f"Random-control checkpoint budget mismatch: got {state.get('budget_per_seed')}, expected {budget_per_seed}"
            )
    else:
        state = {
            "schema": SGA_RANDOM_CONTROL_CHECKPOINT_SCHEMA,
            "fingerprint": fingerprint,
            "dataset_fingerprint": dataset_fingerprint,
            "feature_fingerprint": feature_fingerprint,
            "config": cfg.to_dict(),
            "budget_per_seed": int(budget_per_seed),
            "status": "in_progress",
            "seed_index": 0,
            "evals_in_seed": 0,
            "draws_in_seed": 0,
            "rng_state": None,
            "last_completed_rng_state": None,
            "seed_final_rng_states": {},
            "best_ever_by_seed": {},
            "best_ever_overall": None,
            "history": [],
            "weight_eval_cache": {},
        }

    weight_cache: dict[str, dict[str, float]] = state["weight_eval_cache"]
    best_by_seed: dict[str, dict[str, Any]] = state["best_ever_by_seed"]
    history: list[dict[str, Any]] = state["history"]
    step_stride = max(1, int(cfg.population))
    max_draws = max(int(budget_per_seed) * 8, int(cfg.population) * int(cfg.generations))

    while int(state["seed_index"]) < len(cfg.seeds):
        si = int(state["seed_index"])
        seed = int(cfg.seeds[si])
        seed_key = str(seed)
        evals_this_seed = int(state["evals_in_seed"])
        draws = int(state["draws_in_seed"])
        best_seed = best_by_seed.get(seed_key)

        rng = Random(seed + 20000)
        if state.get("rng_state") is not None and (evals_this_seed > 0 or draws > 0):
            ver, rng_data, gauss_next = state["rng_state"]
            rng.setstate((ver, tuple(rng_data), gauss_next))

        while evals_this_seed < budget_per_seed and draws < max_draws:
            draws += 1
            bits = "".join("1" if rng.random() < 0.5 else "0" for _ in range(cfg.chromosome_length))
            dec = decode_chromosome(bits, cfg.representation, cfg.bits_per_group)
            if not dec.is_valid or dec.weights is None:
                rec = _pack_eval_record(dec, {}, primary_metric_key, cfg)
                new_eval = False
            else:
                wkey = dec.weight_cache_key
                new_eval = wkey not in weight_cache
                if new_eval:
                    raw_m = eval_fn(np.asarray(dec.weights, dtype=np.float64), int(cfg.fixed_k), str(cfg.fixed_voting))
                    weight_cache[wkey] = {k: float(v) for k, v in raw_m.items()}
                    evals_this_seed += 1
                rec = _pack_eval_record(dec, weight_cache[wkey], primary_metric_key, cfg)

            if best_seed is None or sga_ranking_key(rec) < sga_ranking_key(best_seed):
                best_seed = {**rec, "seed": seed, "found_at_eval": evals_this_seed}
                best_by_seed[seed_key] = best_seed

            prev_overall = state.get("best_ever_overall")
            if best_seed is not None and (prev_overall is None or sga_ranking_key(best_seed) < sga_ranking_key(prev_overall)):
                state["best_ever_overall"] = dict(best_seed)

            is_step_boundary = (
                evals_this_seed > 0
                and (evals_this_seed % step_stride == 0 or evals_this_seed == budget_per_seed)
                and (not history or history[-1]["seed"] != seed or history[-1]["eval_step"] != evals_this_seed)
            )
            if is_step_boundary:
                assert best_seed is not None
                history.append({
                    "seed": seed,
                    "eval_step": evals_this_seed,
                    "fitness": best_seed["fitness"],
                    "primary_metric": best_seed["primary_metric"],
                    "active_groups": best_seed["active_groups"],
                    "active_dims": best_seed["active_dims"],
                })
                seed_will_finish = (evals_this_seed >= budget_per_seed or draws >= max_draws)
                rng_snap = rng.getstate()
                state["last_completed_rng_state"] = rng_snap
                if not seed_will_finish:
                    state["evals_in_seed"] = evals_this_seed
                    state["draws_in_seed"] = draws
                    state["rng_state"] = rng_snap
                    if checkpoint_path is not None:
                        _atomic_json(checkpoint_path, state)
                    if stop_after_steps is not None and len(history) >= stop_after_steps:
                        return {
                            "status": "paused",
                            "completed_steps": len(history),
                            "state": state,
                        }

        assert best_seed is not None
        rng_snap = rng.getstate()
        state.setdefault("seed_final_rng_states", {})[seed_key] = rng_snap
        state["last_completed_rng_state"] = rng_snap
        state["seed_index"] = si + 1
        state["evals_in_seed"] = 0
        state["draws_in_seed"] = 0
        state["rng_state"] = None
        if int(state["seed_index"]) >= len(cfg.seeds):
            state["status"] = "completed"
        if checkpoint_path is not None:
            _atomic_json(checkpoint_path, state)
        if stop_after_steps is not None and len(history) >= stop_after_steps and state["status"] != "completed":
            return {
                "status": "paused",
                "completed_steps": len(history),
                "state": state,
            }

    finalists = [best_by_seed[str(s)] for s in cfg.seeds if str(s) in best_by_seed]
    winner = min(finalists, key=sga_ranking_key)
    return {
        "status": "completed",
        "representation": cfg.representation,
        "winner": winner,
        "finalists": finalists,
        "history": history,
        "unique_weight_evaluations": len(weight_cache),
        "budget_per_seed": int(budget_per_seed),
        "elapsed_seconds": round(perf_counter() - t_start, 3),
        "config": cfg.to_dict(),
    }


def format_sga_generation_trace_markdown(trace: dict[str, Any], max_rows: int | None = None) -> str:
    """Memformat recorded SGA trace Generasi-1 menjadi ringkasan Markdown yang bisa dicek manual.

    Label judul dan kunci teks di dalamnya dijaga konsisten agar kompatibel dengan
    dokumen audit terekam serta pengujian otomatis (`tests/test_sga.py`).
    """
    lines: list[str] = []
    rep = trace["representation"]
    lines.append(
        f"### Real Recorded SGA Generation-1 Trace (`{rep}`, {trace['chromosome_length']}-bit, seed={trace['seed']})"
    )
    lines.append(
        f"- **Parameters:** `N={len(trace['generation_1_population'])}`, `P_c={trace['crossover_prob']}`, "
        f"`P_m={trace['mutation_prob']}`, `fitness_mode={trace['fitness_mode']}` "
        f"(`eps={trace['fitness_eps']}`, `lambda={trace['penalty']}`)"
    )
    sel = trace["selection"]
    lines.append(f"- **Total Fitness Generation 1:** `{sel['total_fitness']:.6f}`")
    lines.append("")
    lines.append("#### 1. Initial Population, Decoded Weights, Fitness & Roulette Wheel Table (Gen 1)")
    lines.append("| Chrom | Binary Chromosome | Decoded Integers | Active Dims | Primary | Fitness | Prob ($P_i$) | Cum ($C_i$) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    pop1 = trace["generation_1_population"]
    n_show = len(pop1) if max_rows is None else min(len(pop1), max_rows)
    for i in range(n_show):
        row = pop1[i]
        bits_disp = row["bits"] if len(row["bits"]) <= 16 else f"{row['bits'][:16]}...{row['bits'][-8:]}"
        lines.append(
            f"| {row['label']} | `{bits_disp}` | `{row['raw_integers']}` | {row['active_dims']} | "
            f"{row['primary_metric']:.4f} | {row['fitness']:.4f} | {sel['selection_probabilities'][i]:.4f} | "
            f"{sel['cumulative_probabilities'][i]:.4f} |"
        )
    if n_show < len(pop1):
        lines.append(f"| ... | *({len(pop1) - n_show} more rows in full JSON trace)* | | | | | | |")

    lines.append("")
    lines.append("#### 2. Roulette Wheel Spins & Selected Parent Pairs")
    spins = list(zip(sel["spin_random_numbers"], sel["selected_parent_labels"]))
    lines.append("- **Spins (`r -> K_i`):** " + ", ".join(f"`{r:.4f}->{k}`" for r, k in spins[:n_show]))
    lines.append("- **Pairs:** " + ", ".join(f"`{a}-{b}`" for a, b in sel["parent_pairs_labels"][: max(1, n_show // 2)]))

    lines.append("")
    lines.append("#### 3. One-Point Crossover & Per-Bit Mutation Events")
    for p in trace["crossover_pairs"][: max(1, n_show // 2)]:
        status = f"CUT@{p['cut_point_1based']}" if p["did_crossover"] else "NO_CROSS"
        lines.append(
            f"- Pair {p['pair_index']} (`{p['parent_a_label']}-{p['parent_b_label']}`): "
            f"`R={p['rand']:.4f}` vs `P_c={trace['crossover_prob']}` -> **{status}**"
        )
    flips = [m for m in trace["mutations"] if m["num_flips"] > 0]
    lines.append(
        f"- **Mutation Summary:** `{trace['total_bit_flips']}` flipped bits across `{trace['total_bit_trials']}` "
        f"bit trials (`P_m={trace['mutation_prob']}`)."
    )
    for m in flips:
        f_desc = ", ".join(
            f"bit {f['bit_position_1based']} (`r={f['rand']:.5f}`, `{f['before']}->{f['after']}`)"
            for f in m["flipped_bits"]
        )
        lines.append(f"  - `{m['child_label']}`: {f_desc}")

    lines.append("")
    lines.append("#### 4. Generation 2 Fitness & Best-Ever Tracking")
    lines.append(
        f"- **Gen 1 Best:** `fitness={trace['generation_1_best']['fitness']:.4f}` "
        f"(`primary={trace['generation_1_best']['primary_metric']:.4f}`, `{trace['generation_1_best']['active_dims']}d`)"
    )
    lines.append(
        f"- **Gen 2 Best:** `fitness={trace['generation_2_best']['fitness']:.4f}` "
        f"(`primary={trace['generation_2_best']['primary_metric']:.4f}`, `{trace['generation_2_best']['active_dims']}d`)"
    )
    lines.append(
        f"- **Best-Ever After Gen 2:** `fitness={trace['best_ever_after_gen2']['fitness']:.4f}` "
        f"(found at Gen {trace['best_ever_after_gen2']['found_at_generation']}, `{trace['best_ever_after_gen2']['active_dims']}d`)"
    )
    return "\n".join(lines)
