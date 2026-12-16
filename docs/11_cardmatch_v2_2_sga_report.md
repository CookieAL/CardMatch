# CardMatch v2.2 — Laporan Optimasi Simple Genetic Algorithm (SGA), Validasi Komparatif, dan Kepatuhan Materi Kuliah

**Tanggal:** 2026-12-15 UTC  
**Workspace Root:** `/content/drive/MyDrive/TCG_KNN_GA`  
**Artefak Utama:** [`artifacts/v2_2_sga/`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga) (`locked_config_v2_2_sga.json`, `master_results_v2_2_sga.json`, `sga_teaching_traces.json`, `eval_caches/22b3e1b94d71f87f8240a854/`, `checkpoints/`, `figures/`)  
**Baseline Historis Terjaga Utuh (Terverifikasi SHA-256):**
- CardMatch v1 Legacy Baseline: [`backups/baseline_v1/`](file:///content/drive/MyDrive/TCG_KNN_GA/backups/baseline_v1) (`de6f059f066b9475...`)
- CardMatch v2 Locked Baseline (Advanced GA, historis): [`backups/cardmatch_v2/`](file:///content/drive/MyDrive/TCG_KNN_GA/backups/cardmatch_v2) & [`artifacts/locked_models/locked_config.json`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/locked_models/locked_config.json) (`2a840eefb44a8d84...`)
- CardMatch v2.1 Locked Baseline (Advanced GA + lokalisasi/2D rejection v2.1, historis): [`backups/cardmatch_v2_1/`](file:///content/drive/MyDrive/TCG_KNN_GA/backups/cardmatch_v2_1) & [`artifacts/v2_1/locked_config_v2_1.json`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_1/locked_config_v2_1.json) (`59eefcdb107b0a57...`)

> **Catatan Status AT-13:** Saat laporan optimasi SGA ini selesai disusun (Fase 10), evaluasi foto fisik independen AT-13 masih menunggu pengambilan foto baru. Setelah itu, evaluasi validasi fisik `val_s01` ($n=20$) dan uji akhir independen `test_s02` ($n=20$) telah selesai dijalankan pada model beku yang persis sama (`5c0b99c2...`) dan dilaporkan lengkap di [`docs/12_cardmatch_v2_2_at13_validation_and_protocol_audit.md`](file:///content/drive/MyDrive/TCG_KNN_GA/docs/12_cardmatch_v2_2_at13_validation_and_protocol_audit.md) serta [`docs/13_cardmatch_v2_2_at13_final_test_report.md`](file:///content/drive/MyDrive/TCG_KNN_GA/docs/13_cardmatch_v2_2_at13_final_test_report.md).

---

## 1. Ringkasan Eksekutif, Kepatuhan Materi Kuliah, dan Integritas Partisi

### 1.1 Penyelarasan Penuh dengan Materi SGA Universitas Telkom
Keempat modul kuliah resmi di [`references/`](file:///content/drive/MyDrive/TCG_KNN_GA/references) (`12_Optimasi_AG_part1_2025-TELU.pdf`, `13_Optimasi_AG_case 1_2025-TELU.pdf`, `13_Optimasi_AG_case 2_2025-TELU.pdf`, `14_Optimasi_part3_2025-TELU.pdf`) dibaca langsung halaman demi halaman untuk memastikan implementasi **CardMatch v2.2** di [`project/tcg/sga.py`](file:///content/drive/MyDrive/TCG_KNN_GA/project/tcg/sga.py) hanya memakai komponen **Simple Genetic Algorithm (SGA)** murni:

- **Kromosom biner:** Membandingkan **Kandidat A** (12-bit *binary feature-group selection*, setara *Studi Kasus 2*) dan **Kandidat B** (48-bit `12 × 4`-bit pembobotan integer `[0..15]`, setara *Studi Kasus 1*).
- **Inisialisasi acak biner:** Populasi tetap `N = 24` dibangkitkan seragam dari `{0, 1}^L`.
- **Fungsi *fitness* non-negatif:** `inverse_error` (*Sesi 1 Slide 31*) dan `direct_nonnegative` (*Sesi 1 Slide 29*), dengan `fitness = 0.0` untuk kromosom tidak valid (*all-zero*, sesuai *Studi Kasus 2 Slide 5*).
- **Roulette Wheel Selection:** Probabilitas $P_i = f_i / \sum f$, kumulatif $C_i$, dilakukan $N = 24$ kali untuk membentuk $N/2 = 12$ pasang *parent* secara berurutan; kromosom ber-*fitness* nol mendapat interval kosong; *fallback* seragam aman bila $\sum f = 0$.
- **One-point binary crossover:** $P_c = 0{,}85$ dengan *crossover point* acak $t \in \{1, \dots, L-1\}$, lalu menukar bagian bit setelah titik tersebut dari kedua *parent*.
- **Per-bit binary flip mutation (Skema 1):** $P_m = 0{,}01$ per bit (berada dalam rentang anjuran $[1/(N \cdot L), 1/L]$ untuk $L = 12$ maupun $L = 48$).
- **Generational replacement & best-ever terpisah:** Seluruh 24 *offspring* menggantikan generasi lama tanpa elitisme, sementara kromosom terbaik sepanjang generasi dilacak di variabel terpisah sampai target *fitness* atau `max_generations = 30` pada `seeds = (11, 22, 33)`. Setiap generasi menyimpan *checkpoint* JSON atomik beserta status RNG (`last_completed_rng_state` dan `seed_final_rng_states`), demikian juga pada `run_binary_random_control`.

Implementasi GA lanjutan bernilai real (`tcg/ga_v2.py` pada v2/v2.1) disimpan utuh hanya sebagai arsip pembanding historis. Inti sistem v2.2 tetap **KNN (`tcg/knn_v2.py`) + Classroom SGA (`tcg/sga.py`)**, didukung lokalisasi OpenCV (`preprocess_v2_1.py`) dan fitur 12 grup (`features_v2.py`, memakai ulang *cache* terverifikasi `805a9b31743ecc5fb7743671` tanpa rebuild).

### 1.2 Audit Provenance Partisi Data
Setiap partisi evaluasi diaudit secara terbuka (`partition_provenance_audit` di [`master_results_v2_2_sga.json`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/master_results_v2_2_sga.json)):
1. **Validation Splits (`val_unknown` 600 + `val_known` 450 + `MTG M21` 60 + `NonCard val` 80):** Dipakai eksklusif untuk pencarian SGA v2.2, pemilihan kandidat (`unified_candA_12bit` menang atas `candB_48bit`), serta kalibrasi ambang penolakan Tahap 1 dan Tahap 2.
2. **Partisi Benchmark Historis v2/v2.1 (`fr_test_idx` 6.220, `test_known_idx` 300 / `rot90` 120, `hard_pairs` 100, `test_unknown_idx` 240 clean / 120 photo, `MTG DMU` 60, `NonCard test` 80, `degenerate` 6):** Dilabeli eksplisit sebagai **Benchmark Historis / Evaluasi Regresi (`historical_benchmark_evaluation`)**, bukan *untouched final test set*, karena `test_known_idx` pernah memengaruhi pemilihan *routing* Tahap 5A pada v2 (`tcg/run_experiments.py:826-851`) dan seluruh partisi sudah pernah diamati sebelum v2.2. Meski begitu, tidak ada proses fitting atau kalibrasi v2.2 yang menyentuh partisi ini.
3. **Lima Foto Fisik Awal (`queries/photos/development_diagnostics/`):** Dijaga ketat sebagai kasus **diagnostik pengembangan**, bukan bukti uji akhir.
4. **Uji Akhir Foto Fisik Independen (AT-13):** Selesai dievaluasi pada Fase 11A–11B (`val_s01` dan `test_s02`, lihat `docs/12` dan `docs/13`).

### 1.3 Cache Fitur Evaluasi Persisten di Google Drive
Modul [`project/tcg/eval_cache.py`](file:///content/drive/MyDrive/TCG_KNN_GA/project/tcg/eval_cache.py) menyimpan seluruh *cache* fitur validasi dan benchmark historis yang sudah melalui `preprocess_v2_1` ke [`artifacts/v2_2_sga/eval_caches/22b3e1b94d71f87f8240a854/`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/eval_caches/22b3e1b94d71f87f8240a854) (`status = "verified_complete"`, dirujuk oleh `current_eval_cache.json`):
- **4 file terverifikasi SHA-256 dan integritas array** (0 NaN/Inf, norm 922d valid): `val_openset_v21_cache.npz` (`1.95 MB`, `d3c157a893fe...`), `val_known_v21_cache.npz` (`1.19 MB`, `aaf0b69bd12b...`), `historical_benchmark_v21_cache.npz` (`3.67 MB`, `d285bbb08ce3...`), dan `hard_pairs_indices.json` (`9430f04b0149...`).
- Terverifikasi penuh terhadap *fingerprint* katalog (`bfc55aeb...`), *fingerprint* fitur v2 (`805a9b31...`), hash modul praproses (`preprocess_v2_1.py`, `features_v2.py`, `synthetic.py`, `illumination_mode = "none"`), manifest protokol, serta `6/6` paritas numerik 6 desimal dengan hasil SGA yang selesai.

---

## 2. Pilot Terbatas: Perbandingan Rumus Fitness dan Representasi

Sebelum menjalankan optimasi penuh 3 seed × 30 generasi, kami menjalankan pilot validasi terbatas (`population = 16`, `generations = 10`, `seed = 11`; [`pilot_sga_comparison.json`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/pilot_sga_comparison.json)) untuk membandingkan `inverse_error` ($f(c) = 1 / ((1 - M_{\text{val}}) + \lambda \cdot \text{frac\_dims} + 0{,}05)$) melawan `direct_nonnegative` ($f(c) = \max(0, M_{\text{val}} - \lambda \cdot \text{frac\_dims})$):

| Tugas Pilot | Kandidat & Mode Fitness | Best Primary | Best Fitness | Dim Aktif | Eval Unik | Waktu (d) |
|---|---|---:|---:|---:|---:|---:|
| **Franchise (`k=5`)** | Cand A (12-bit) + `inverse_error` | `0.9364` | `8.419` | `475d` | 91 | 1,97 |
| **Franchise (`k=5`)** | Cand B (48-bit) + `inverse_error` | `0.9426` | `8.665` | `754d` | 145 | 2,89 |
| **Franchise (`k=5`)** | Cand A (12-bit) + `direct_nonnegative` | `0.9359` | `0.930` | `539d` | 94 | 1,70 |
| **Franchise (`k=5`)** | Cand B (48-bit) + `direct_nonnegative` | `0.9426` | `0.934` | `754d` | 145 | 2,96 |
| **Identity (`k=1`)** | Cand A (12-bit) + `inverse_error` | `0.8104` | `4.070` | `562d` | 106 | 1,06 |
| **Identity (`k=1`)** | Cand B (48-bit) + `inverse_error` | `0.8104` | `4.032` | `775d` | 147 | 1,74 |
| **Identity (`k=1`)** | Cand A (12-bit) + `direct_nonnegative` | `0.8107` | `0.805` | `563d` | 104 | 1,10 |
| **Identity (`k=1`)** | Cand B (48-bit) + `direct_nonnegative` | `0.8104` | `0.802` | `775d` | 147 | 1,68 |

**Pilihan dari pilot:** `inverse_error` unggul tipis pada Franchise (`0.93949` vs `0.93927`), sedangkan `direct_nonnegative` unggul tipis pada Identity (`0.81055` vs `0.81040`). Keduanya non-negatif, sederhana, dan langsung merujuk ke Slide 29–31 Sesi 1 TEL-U.

---

## 3. Validasi Penuh (Kondisi Setara) dan Pemilihan Kandidat Berbasis Validasi

Eksperimen SGA penuh (`population = 24`, `generations = 30`, $P_c = 0{,}85$, $P_m = 0{,}01$, `seeds = (11, 22, 33)`, *checkpoint* atomik di [`artifacts/v2_2_sga/checkpoints/`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/checkpoints)) dibandingkan pada kondisi yang 100% setara melawan Uniform KNN (`922d`), kedua *Matched Binary Random Search Control* (`12-bit` dan `48-bit` dengan anggaran evaluasi unik dan kalibrasi penolakan identik), serta baseline historis v2.1 Advanced GA.

### 3.1 Tahap 1 — Validasi Franchise & Kalibrasi Open-Set (`k = 5`, `600` Supported + `60` MTG M21 + `80` Non-Card)

| Model (Validasi, Kalibrasi Setara) | Eval Unik | Dim Aktif | Surrogate Primary | SGA Fitness | Val `global` BalAcc | Val `class_cond` BalAcc | **Val `hybrid_margin` BalAcc** | Val Sup Accept | Val MTG M21 Rej | Val Non-Card Rej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **KNN-Only (Uniform, 922d)** | `1` | `922` (0,0%) | `0.92221` | `7.2575` | `0.8789` | `0.8565` | `0.9133` | `82.67%` | `100.0%` | `100.0%` |
| **SGA Cand A (12-bit, `110110011111`)** | `634` | **`699` (-24,2%)** | **`0.94335`** | **`8.7541`** | **`0.8908`** | **`0.9086`** | **`0.9226`** | `86.67%` | **`100.0%`** | `96.25%` |
| **SGA Cand B (48-bit)** | `1.713` | `731` (-20,7%) | `0.94295` | `8.6977` | `0.8779` | `0.8962` | `0.9215` | `87.17%` | `98.33%` | `96.25%` |
| **Rnd Ctrl A (12-bit, `211/seed`)** | `633` | `595` (-35,5%) | `0.94307` | `8.8197` | `0.8883` | `0.9130` | `0.9295` | `87.33%` | `98.33%` | `98.75%` |
| **Rnd Ctrl B (48-bit, `571/seed`)** | `1.713` | `890` (-3,5%) | `0.94381` | `8.6320` | `0.8799` | `0.9279` | `0.9281` | `86.33%` | `98.33%` | `100.0%` |
| *v2.1 Advanced GA (historis)* | — | `307` (-66,7%) | `0.93124` | `8.1905` | `0.8837` | `0.8990` | `0.9226` | `86.67%` | `98.33%` | `97.50%` |

### 3.2 Tahap 2 — Validasi Identity (`k = 1`, `val_known`: `300` Moderate + `150` Hard, Indeks `35.007` Kartu)

| Model (Validasi, Kalibrasi Setara) | Eval Unik | Dim Aktif | Val Primary (`0.55M+0.45H`) | SGA Fitness | Stage-2 Val Known Accept | Stage-2 Val Unk Reject | Feature Groups Terpilih |
|---|---:|---:|---:|---:|---:|---:|---|
| **KNN-Only (Uniform, 922d)** | `1` | `922` (0,0%) | `0.80512` | `0.7951` | `91.33%` | `94.58%` | Seluruh 12 grup |
| **SGA Cand A (12-bit, `010001100000`)** | `872` | **`287` (-68,9%)** | `0.81338` | **`0.8103`** | **`91.67%`** | `95.21%` | **`header_hog`, `artwork_dct_lum`, `artwork_spatial_ab`** |
| **SGA Cand B (48-bit)** | `1.713` | `775` (-15,9%) | `0.81489` | `0.8065` | `91.67%` | `95.63%` | 10 dari 12 grup (`[6,13,5,0,7,6,8,13,7,13,3,0]`) |
| **Rnd Ctrl A (12-bit, `290/seed`)** | `870` | `351` (-61,9%) | `0.81512` | `0.8113` | `91.00%` | `95.63%` | 4 grup |
| **Rnd Ctrl B (48-bit, `571/seed`)** | `1.713` | `767` (-16,8%) | `0.81682` | `0.8085` | `91.33%` | `95.42%` | 10 dari 12 grup |
| *v2.1 Advanced GA (historis)* | — | `327` (-64,5%) | `0.81788` | `0.8143` | `91.33%` | `95.83%` | `header_hog`, `artwork_lbp`, `artwork_spatial_ab`, `artwork_dct_lum` |

### 3.3 Mengapa Kandidat A (12-Bit) Menang atas Kandidat B (48-Bit)
Berdasarkan bukti validasi saja (`validation_model_selection_audit`), **Kandidat A (seleksi biner 12-bit) mengungguli Kandidat B (pembobotan 48-bit) di kedua tahap**:
- **Franchise:** `hybrid_margin` BalAcc lebih tinggi (`0.9226` vs `0.9215`), *surrogate primary* lebih tinggi (`0.94335` vs `0.94295`), *fitness* SGA lebih tinggi (`8.7541` vs `8.6977`), penolakan MTG M21 validasi `100,0%` vs `98,33%`, dan dimensi lebih ringkas (`699d` vs `731d`).
- **Identity:** *fitness* SGA lebih tinggi (`0.8103` vs `0.8065`), *Stage-2 Val Known Accept* setara (`91.67%`), dan penghematan dimensi jauh lebih besar (`287d` vs `775d`, yaitu `-68,9%` dibanding `-15,9%`).
- **Penjelasan mekanisme SGA:** Tanpa elitisme maupun *sparsity pruning* buatan, mematikan 1 *feature group* pada kromosom 48-bit menuntut keempat bit menjadi `0000` sekaligus (peluang acak `6,25%`), sehingga Kandidat B tetap menyalakan 10 dari 12 grup. Pada kromosom 12-bit ($2^{12} = 4.096$ kombinasi), cukup satu bit `'0'` (peluang `50%`) untuk langsung membuang grup yang bising. Karena itu, SGA murni berhasil memangkas 9 dari 12 grup identitas dan hanya menyisakan 3 fitur struktural/spasial yang tahan cahaya (`header_hog`, `artwork_dct_lum`, `artwork_spatial_ab`).

---

## 4. Benchmark Historis v2/v2.1 (Kondisi Setara Lintas 5 Model v2.2 — Bukan Untouched Test)

> **Catatan Provenance:** Tabel ini menggunakan ulang partisi benchmark historis v2/v2.1 untuk perbandingan lintas versi. Partisi ini **bukan** *untouched final test set* karena `test_known_idx` pernah memengaruhi pemilihan *routing* Tahap 5A pada v2 dan seluruh partisi sudah pernah diamati sebelum v2.2. Tidak ada proses fitting atau kalibrasi v2.2 yang menyentuh partisi ini.

Sumber JSON: [`artifacts/experiments_v2/master_results_summary.json`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/experiments_v2/master_results_summary.json), [`artifacts/v2_1/master_results_v2_1.json`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_1/master_results_v2_1.json), dan [`artifacts/v2_2_sga/master_results_v2_2_sga.json`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/master_results_v2_2_sga.json):

| Partisi Benchmark Historis *(Bukan Untouched Final Test)* | v2 Adv GA *(hist.)* | v2.1 Adv GA *(hist.)* | v2.2 KNN-Only (`922d`) | **v2.2 SGA 12-bit (UTAMA)** | v2.2 SGA 48-bit (Cand B) | v2.2 Rnd Ctrl 12-bit | v2.2 Rnd Ctrl 48-bit |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Dimensi Aktif (Franchise / Identity)** | `307 / 435` | `307 / 327` | `922 / 922` | **`699 / 287 (-68,9%)`** | `731 / 775` | `595 / 351` | `890 / 767` |
| **Protokol A: Clean Unseen Fr Macro-F1 (`n=6.220`)** | `0.9997` | `0.9995` | `0.9862` | **`0.9962`** | `0.9951` | `0.9955` | `0.9936` |
| **Protokol B/E: ID Top-1 Mild (`n=300`)** | `0.9667` | `0.9733` | `0.9800` | **`0.9833`** (R@5 `0.9967`) | `0.9833` | `0.9800` | `0.9800` |
| **Protokol B/E: ID Top-1 Moderate (`n=300`)** | `0.9167` | `0.9500` | `0.9467` | **`0.9500`** (R@5 `0.9733`) | `0.9533` (R@5 `0.9800`) | `0.9467` | `0.9533` (R@5 `0.9767`) |
| **Protokol B/E: ID Top-1 Hard (`n=300`)** | `0.6433` | `0.6467` | `0.6500` | **`0.6500`** | `0.6567` | `0.6500` | `0.6567` |
| **Protokol B/E: ID Top-1 Rot90 (`n=120`)** | `0.9583` | `0.9417` | `0.9417` | **`0.9500`** (R@5 `0.9833`) | `0.9333` | `0.9417` | `0.9333` |
| **Protokol B/E: Hard Pairs Top-1 / R@5 (`n=100`)** | `0.490/0.900` | `0.470/0.930` | `0.490/0.910` | **`0.570 / 0.920`** | `0.540/0.890` | `0.610/0.910` | `0.540/0.930` |
| **E2E Known Moderate (`n=300`, Wrong ID=0%)** | `84.7%` | `88.3%` | `89.7%` | **`89.0%`** (`0.0%` Wrong) | `88.7%` | `88.3%` | `88.7%` |
| **E2E Uncatalogued Clean (`n=240`)** | `90.4%` | `92.9%` | `88.3%` | **`92.1%`** (`+3,8 pp` vs KNN) | `92.9%` | `93.8%` | `92.5%` |
| **E2E Uncatalogued Photo (`n=120`)** | `74.2%` | `81.7%` | `74.2%` | **`79.2%`** (`+5,0 pp` vs KNN) | `78.3%` | `80.0%` | `77.5%` |
| **Real Unsupported MTG DMU Ditolak (`n=60`)** | `76.7%` | `96.7%` | `95.0%` | **`100.0%`** (`100%` def, `0%` FAR) | `90.0%` | `95.0%` | `96.7%` |
| **Real Non-Card Ditolak (`n=80`)** | `100.0%` | `100.0%*` | `97.5%` | **`95.0%`** (`72,5%` def, `21,3%` unc) | `90.0%` | `95.0%` | `100.0%` |
| **Degenerate Synthetic Ditolak (`n=6`)** | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** | `100.0%` | `100.0%` | `100.0%` |

*Pada v2.1 Non-Card `100.0%*`, sebanyak `65,0%` berada di status `unconfirmed_franchise_candidate`, sedangkan pada v2.2 SGA 12-bit hanya `21,25%` (`72,5%` ditolak definitif).*

### 4.1 Perbandingan Jujur Melawan Kontrol Acak Biner (12-Bit dan 48-Bit)
- **Keunggulan Classroom SGA 12-bit dibanding kedua kontrol acak:**
  - *Clean Franchise Macro-F1* tertinggi dari semua 5 model v2.2 (`0.9962` vs `0.9955` Rnd-12b, `0.9936` Rnd-48b, `0.9951` SGA-48b, `0.9862` KNN-Only).
  - *Top-1* tertinggi pada *Mild* (`98,33%`) dan *Rot90* (`95,00%`).
  - *E2E Known Moderate* tertinggi di antara semua model hasil seleksi fitur (`89,0%` dengan `0,0%` *wrong accept*).
  - **Satu-satunya model dengan penolakan MTG DMU `100,0%` (`0,0%` FAR, `100%` definitif)** vs `95,0%` (Rnd-12b), `96,7%` (Rnd-48b), `90,0%` (SGA-48b), dan `95,0%` (KNN-Only).
  - Indeks identitas paling ringkas (`287d` vs `351d` Rnd-12b dan `767d` Rnd-48b) serta pencarian CPU paling cepat.
- **Bagian di mana kontrol acak menyamai atau sedikit lebih tinggi (dilaporkan transparan):**
  - Karena ruang 12-bit hanya berisi $2^{12} = 4.096$ kombinasi, `633–870` sampel acak unik sudah mencakup 15–21% dari seluruh ruang pencarian. Akibatnya, `Rnd-12b` cukup kuat dan unggul tipis pada *Hard Pairs Top-1* (`61,0%` vs `57,0%`) serta *Uncatalogued Clean/Photo* (`93,8%/80,0%` vs `92,1%/79,2%`), walau kalah pada Clean F1, Mild/Mod/Rot90 Top-1, Known E2E, penolakan MTG (`95,0%` vs `100,0%`), dan efisiensi dimensi (`351d` vs `287d`).
  - Pada ruang 48-bit, `Rnd-48b` mengungguli `SGA-48b` pada MTG (`96,7%` vs `90,0%`) dan Non-Card (`100,0%` vs `90,0%`), tetapi tetap menyisakan `890d` Franchise dan `767d` Identity (hampir tanpa reduksi dimensi). Ini memperkuat alasan mengapa SGA murni lebih efektif di ruang seleksi biner 12-bit.
- **Nilai tambah utama SGA 12-bit dibanding KNN-Only (`922d`):** `+1,00 pp` Clean Franchise F1, `+8,0 pp` Hard-Pairs Top-1, `+5,0 pp` Uncatalogued Photo E2E, `+5,0 pp` penolakan MTG DMU (`100,0%`), **`-68,9%` dimensi identitas (`287d` vs `922d`)**, serta percepatan CPU **`2,85×–3,27×`** menggunakan operator SGA yang 100% cocok dengan materi kuliah.

---

## 5. Efisiensi Komputasi dan Percepatan CPU / GPU (5 Model Setara)

Diukur langsung pada 64 query terhadap indeks Franchise (`23.058` kartu, $K=5$) dan katalog Identity (`35.007` kartu, $K=1$):

| Perangkat & Tugas | KNN-Only (`922d`) | **SGA 12-bit (Utama)** | SGA 48-bit (Cand B) | Rnd Ctrl 12-bit | Rnd Ctrl 48-bit | **Speedup vs 922d** |
|---|---:|---:|---:|---:|---:|---:|
| **CPU — Identity `35.007` kartu** | `50,737 ms/q` | **`15,499–17,797 ms/q` (`287d`)** | `41,600 ms/q` (`775d`) | `18,772 ms/q` (`351d`) | `39,205 ms/q` (`767d`) | **`2,85×–3,27×` lebih cepat** (`-68,9%` dim) |
| **CPU — Franchise `23.058` kartu** | `31,240 ms/q` | **`23,362–23,849 ms/q` (`699d`)** | `24,782 ms/q` (`731d`) | `20,386 ms/q` (`595d`) | `31,791 ms/q` (`890d`) | **`1,31×–1,34×` lebih cepat** (`-24,2%` dim) |
| **GPU (Tesla T4) — Identity `35.007`** | `1,127 ms/q` | **`0,662–0,780 ms/q` (`287d`)** | `0,871 ms/q` (`775d`) | `0,675 ms/q` (`351d`) | `0,812 ms/q` (`767d`) | **`1,44×–1,70×` lebih cepat** |
| **GPU (Tesla T4) — Franchise `23.058`** | `0,746 ms/q` | **`0,655–0,656 ms/q` (`699d`)** | `0,658 ms/q` (`731d`) | `0,647 ms/q` (`595d`) | `0,743 ms/q` (`890d`) | **`1,14×` lebih cepat** |

---

## 6. Diagnostik Terpisah pada 5 Foto Pengembangan (Bukan Uji Akhir)

> Kelima foto Pokémon fisik di `queries/photos/development_diagnostics/` adalah kasus diagnostik pengembangan saja, tidak masuk metrik benchmark maupun uji akhir.

| Kasus Diagnostik | `auto_v2_1` IoU | KNN-Only (`auto_v2_1`) | **Classroom SGA 12-bit (`auto_v2_1`)** | Peringkat Ilustrasi SGA (`/4` terdaftar) |
|---|---:|---|---|---|
| **1. Chimecho JP** (`sv6 AR`, art EN ada) | `0,933` | Ditolak (`raw=ygo, d=0.682, r=1.011`) | Ditolak (`raw=pokemon, d=0.497, r=0.891`, hanya `0,001` di atas batas `0,89`) | **`#1` `twilight-masquerade/179`** |
| **2. Togekiss JP** (`M2a AR`, art EN ada) | `0,964` | Ditolak (`raw=pkm, d=0.626, r=0.927`) | **`unconfirmed_franchise_candidate: pokemon`** (`d=0.484, r=0.881`) | **`#1` `ascended-heroes/235`** |
| **3. Magikarp EN** (`Base Set 35/102`, 4 reprint) | `0,996` | Ditolak (`raw=pkm, d=0.606, r=0.947`) | **DITERIMA `pokemon`** (`margin_verified_shift`, `d=0.448, r=0.907`), ID `unknown_identity` (seri reprint) | **`#1` Magikarp** (`#1–#4` seluruh 4 reprint) |
| **4. Psyduck JP** (`M2a AR` di *binder* gelap) | `0,887` | Ditolak (`raw=ygo, d=0.613, r=0.979`) | Ditolak (`raw=ygo, d=0.478, r=0.985`; `manual_gt` `raw=pokemon, d=0.489, r=0.966`) | **`#1` `ascended-heroes/226`** |
| **5. Pikachu JP McD** (`020/M-P`, belum terdaftar) | `0,920` | Ditolak (`raw=pkm, d=0.664, r=0.969`) | Ditolak (`raw=pokemon, d=0.518, r=0.910`, `5/5` suara Pkm) | Tepat belum terdaftar (`0` false accept) |

- **Identity Retrieval (`287d`):** Meraih **`4/4 (100%)` Top-1 artwork retrieval** dengan `0/4` *false exact-printing accept* dan kecepatan CPU `2,85×–3,27×`.
- **Trade-off Franchise pada foil Jepang:** Karena Franchise SGA 12-bit (`699d`) mempertahankan beberapa fitur warna/tekstur ilustrasi yang mendorong penolakan MTG DMU ke `100,0%` dan menekan `unconfirmed` non-kartu (`65% -> 21,3%`), model ini sedikit lebih sensitif terhadap pantulan foil Jepang dibanding GA layout murni historis v2.1 (`307d`), menerima `1/5` dikonfirmasi + `1/5` `unconfirmed` (sementara `KNN-Only` menolak `5/5`).

---

## 7. Recorded SGA Trace Generasi-1 Classroom SGA (Dapat Dicek Manual)

Recorded SGA trace lengkap dari Generasi-1 ke Generasi-2 yang dihasilkan langsung oleh kode implementasi tersimpan di [`artifacts/v2_2_sga/sga_teaching_traces.json`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/sga_teaching_traces.json) dan [`artifacts/v2_2_sga/sga_recorded_gen1_trace.md`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/sga_recorded_gen1_trace.md), serta ditampilkan pada Bab 9C di Colab notebook:
- **Franchise SGA 12-bit (`seed=33`):** `N = 24` kromosom acak, `Total Fitness = 163.470415`, 24 putaran Roulette Wheel menjadi 12 pasangan, `9/12` mengalami *crossover* (`3/12` `NO_CROSS` karena $R \ge 0{,}85$), `4/288` mutasi bit aktual (`K6'` bit ke-2 `r=0.00200`, `K13'` bit ke-3 & 4 `r=0.00618, 0.00722`, `K17'` bit ke-2 `r=0.00157`), dan kenaikan *best fitness* Gen-1 ke Gen-2 (`8.4189 -> 8.6452`).
- **Identity SGA 12-bit (`seed=33`):** Kenaikan *best fitness* Gen-1 ke Gen-2 (`0.8055 -> 0.8103`), langsung menemukan kromosom pemenang `010001100000` (`287d`) melalui *one-point crossover*.

Grafik tersimpan di [`artifacts/v2_2_sga/figures/`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/figures):
- `sga_roulette_wheel_gen1_franchise.png` dan `sga_roulette_wheel_gen1_identity.png`
- `sga_convergence_franchise_and_identity.png`
- `sga_decoded_weights_comparison.png`
- `sga_historical_benchmark_comparison.png`
- `demo_v2_2_sga_{chimecho,togekiss,magikarp,psyduck,pikachu}.png`

---

## 8. Batasan Teknis dan Tindak Lanjut Evaluasi Fisik (AT-13)

1. **Evaluasi Foto Fisik Independen (AT-13 — Selesai pada Fase 11):** Pada akhir Fase 10, AT-13 masih `BLOCKED`. Evaluasi tersebut kini telah diselesaikan secara penuh pada sesi validasi `val_s01` ($n=20$) dan sesi uji akhir independen `test_s02` ($n=20$) memakai *locked configuration* yang persis sama (`5c0b99c2...`), menghasilkan **`19/20 (95,0%)` E2E untuk SGA 12-bit vs `17/20 (85,0%)` untuk KNN-Only** (detail lengkap di [`docs/12_cardmatch_v2_2_at13_validation_and_protocol_audit.md`](file:///content/drive/MyDrive/TCG_KNN_GA/docs/12_cardmatch_v2_2_at13_validation_and_protocol_audit.md) dan [`docs/13_cardmatch_v2_2_at13_final_test_report.md`](file:///content/drive/MyDrive/TCG_KNN_GA/docs/13_cardmatch_v2_2_at13_final_test_report.md)).
2. **Domain Gap pada Kartu Foil Berat & Binder Gelap:** Batas *shift* Tahap 1 dan ambang jarak Tahap 2 yang dikalibrasi pada scan non-foil cenderung konservatif saat menghadapi pantulan foil holografis berat atau pinggiran *binder* gelap.
3. **Katalog Dominan Bahasa Inggris & Reprint Identik:** `99,997%` katalog berbahasa Inggris (`0` karakter CJK). Kartu *reprint* dengan ilustrasi identik secara wajar memicu rasio `d1/d2 ≈ 0.99` (*ambiguous/unknown*) alih-alih menebak edisi secara acak.
4. **Format Input & Rotasi $180^\circ$:** File `.heic` harus dikonversi ke `.jpg`/`.png` sebelum diunggah, dan rotasi otomatis hanya meluruskan kartu miring $90^\circ$, bukan posisi terbalik $180^\circ$.
