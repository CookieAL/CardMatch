# CardMatch (v2.2)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CookieAL/CardMatch/blob/main/TCG_KNN_GA_Colab.ipynb)

**Identifikasi Kartu Pokémon TCG dan Yu-Gi-Oh! TCG dari Foto Menggunakan Group-Weighted KNN dan Seleksi Fitur Binary Simple Genetic Algorithm (12-Bit)**

CardMatch adalah sistem *computer vision* dan *machine learning* dua tahap untuk mengenali *franchise* dan identitas kartu koleksi fisik maupun digital dari citra kamera. Sistem menggunakan **K-Nearest Neighbors (KNN)** pada fitur visual klasik OpenCV, sementara **Simple Genetic Algorithm (SGA) biner 12-bit** dijalankan secara *offline* untuk memilih kombinasi grup fitur pada data validasi.

---

## Ringkasan Proyek & Franchise yang Didukung

- **Franchise didukung:** **Pokémon TCG** (`21.340` referensi katalog) dan **Yu-Gi-Oh! TCG** (`14.147` referensi katalog).
- **Penanganan *open-set*:**
  - Kartu dari *franchise* lain (misalnya *Magic: The Gathering*, *Digimon*, *CookieRun: Braverse*) serta foto non-kartu ditolak pada Tahap 1 (*Franchise Rejection Gate*).
  - Kartu Pokémon atau Yu-Gi-Oh! yang belum terdaftar di indeks (`35.007` kartu terindeks; `480` kartu dikeluarkan untuk pengujian *open-set*) dipertahankan label *franchise*-nya dan ditandai `unknown_identity` pada Tahap 2.
  - Kartu *reprint* dengan beberapa edisi berilustrasi identik ditandai `ambiguous_identity` alih-alih menebak edisi secara acak.
- **Ruang lingkup teknis:** *pipeline* utama tidak menggunakan CNN, *neural network*, *transformer*, OCR, maupun SIFT/ORB; seluruh lokalisasi kartu dan ekstraksi fitur menggunakan OpenCV klasik.

---

## Arsitektur Sistem

```mermaid
flowchart TD
    A[Foto Input: JPG / PNG / WebP] --> B[Stage 0: Quality Check & OpenCV Card Localization]
    B --> C[Planar Homography -> Citra Kanonik 160x224]
    C --> D[Ekstraksi 12 Grup Fitur Visual: 922 Dimensi]
    D --> E["Stage 1: Franchise KNN (K=5, 699d, 2D hybrid_margin)"]
    E -->|Diterima: Pokemon / Yu-Gi-Oh!| F["Stage 2: Identity KNN (K=1 & Top-K, 287d, 35.007 kartu)"]
    E -->|Ditolak / Unconfirmed| G[rejected_unsupported_or_noncard / unconfirmed_franchise_candidate]
    F --> H[known_match / unknown_identity / ambiguous_identity]
    I[Validation Splits] --> J["Offline Binary SGA (12-bit, pop=24, max 30 gen)"]
    J -. "Mask 110110011111 (699d)" .-> E
    J -. "Mask 010001100000 (287d)" .-> F
```

---

## Algoritma Utama

### 1. Group-Weighted Euclidean KNN (`tcg/knn_v2.py`)
- Setiap dari 12 grup fitur dinormalisasi L2 ($\|\hat{\mathbf{f}}_g\|_2 = 1$), lalu dikalikan $\sqrt{w_g}$ sesuai bobot dekode kromosom SGA; grup dengan bobot `0` dibuang langsung dari indeks sehingga mempercepat perhitungan jarak Euclidean eksak.
- **Tahap 1 (*Franchise Classification*, $K = 5$):** *distance-weighted class-balanced voting* dengan gerbang *open-set* 2D (`hybrid_margin`) berdasarkan jarak rata-rata tetangga pemenang dan *competing ratio* (`tcg/rejection_v2_1.py`).
- **Tahap 2 (*Identity Retrieval*, $K = 1$ & *Top-K*):** pencarian rute per *franchise* (`franchise_first`) terhadap `35.007` kartu dengan gerbang jarak $d_1$ dan rasio pesaing $d_1 / d_2$ (`tcg/rejection.py`).

### 2. Offline Binary Simple Genetic Algorithm (`tcg/sga.py`)
- **Representasi:** kromosom biner 12-bit (`1` bit per grup fitur; bobot seragam $1/k$ pada $k$ grup aktif; kromosom `000000000000` tidak valid dengan `fitness = 0`).
- **Operator:** inisialisasi populasi $N = 24$, maksimum `30` generasi per seed (`11, 22, 33`), *Roulette Wheel Selection*, *one-point crossover* ($P_c = 0{,}85$), *per-bit flip mutation* ($P_m = 0{,}01$), *generational replacement*, dan pelacakan *best-ever* terpisah tanpa elitisme.
- Konfigurasi hasil optimasi dikunci permanen di `artifacts/v2_2_sga/locked_config_v2_2_sga.json` (SHA-256 `5c0b99c2...`).

---

## Ekstraksi & Seleksi Fitur (922 -> 699 / 287 Dimensi)

| # | Nama Grup Fitur | Zona Kartu | Jenis Deskriptor | Dimensi | Franchise SGA (`110110011111`) | Identity SGA (`010001100000`) |
|---:|---|---|---|---:|:---:|:---:|
| 1 | `border_color_lab` | Border | Root-norm Lab histogram | 64 | Aktif (`1`) | Nonaktif (`0`) |
| 2 | `header_hog` | Header | L2-Hys HOG | 96 | Aktif (`1`) | **Aktif (`1`)** |
| 3 | `header_color_lab` | Header | Root-norm Lab histogram | 32 | Nonaktif (`0`) | Nonaktif (`0`) |
| 4 | `artwork_color_lab` | Artwork | Root-norm Lab histogram | 64 | Aktif (`1`) | Nonaktif (`0`) |
| 5 | `artwork_color_hsv` | Artwork | Root-norm HSV histogram | 64 | Aktif (`1`) | Nonaktif (`0`) |
| 6 | `artwork_dct_lum` | Artwork | Zero-DC 2D DCT | 63 | Nonaktif (`0`) | **Aktif (`1`)** |
| 7 | `artwork_spatial_ab` | Artwork | Zero-centered Lab $a^*b^*$ | 128 | Nonaktif (`0`) | **Aktif (`1`)** |
| 8 | `artwork_hog` | Artwork | L2-Hys HOG | 128 | Aktif (`1`) | Nonaktif (`0`) |
| 9 | `artwork_lbp` | Artwork | Uniform LBP | 40 | Aktif (`1`) | Nonaktif (`0`) |
| 10 | `text_hog` | Text box | L2-Hys HOG | 96 | Aktif (`1`) | Nonaktif (`0`) |
| 11 | `text_color_lab` | Text box | Root-norm Lab histogram | 64 | Aktif (`1`) | Nonaktif (`0`) |
| 12 | `full_layout_edge_dct` | Full | Edge density + Zero-DC DCT | 83 | Aktif (`1`) | Nonaktif (`0`) |
| | **Total** | | **12 grup (`illumination_mode="none"`)** | **922** | **699d (`-24,2%`)** | **287d (`-68,9%`)** |

Pengurangan dimensi identitas dari `922` menjadi `287` (`-68,9%`) mempercepat pencarian identitas CPU pada `35.007` kartu sebesar **`2,85×–3,27×`** (`50,74 ms/q -> 15,50–17,80 ms/q`), dengan latensi *end-to-end* tetap didominasi I/O dan lokalisasi OpenCV (~179 ms median pada `test_s02`).

---

## Ketersediaan Kode vs File Runtime (Penting)

Untuk menghindari kebingungan, bedakan empat komponen berikut:

| Komponen | Lokasi | Ukuran | Keterangan |
|---|---|---:|---|
| **1. Kode sumber & bukti hasil** | Repositori GitHub ini (`CookieAL/CardMatch`) | ~4 MiB | Berisi 46 modul `tcg/`, notebook Colab, *unit test* terisolasi, *locked config*, grafik, dan dokumentasi. **Clone GitHub saja belum cukup untuk inferensi katalog penuh.** |
| **2. Paket Runtime Bersih (`CardMatch_v2_2_Runtime`)** | [Google Drive Runtime Folder](https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing) (*Viewer / read-only*) | ~549 MiB | Berisi snapshot katalog terverifikasi (`35.487` kartu + `thumbnails.zip`), *cache* fitur `922d` (`features_v2.npz`, 92 MiB), `protocol_manifest.csv`, *locked config*, dan ringkasan *read-only*. **Cukup untuk menjalankan demo interaktif `DEMO_ONLY` tanpa dataset Kaggle mentah.** |
| **3. Inferensi Interaktif (`DEMO_ONLY`)** | Google Colab + `CardMatch_v2_2_Runtime` | ~10–15 dtk muat | Jalankan Bagian 1 (`tcg-03`) lalu Bagian 10 (`tcg-21`), unggah foto kartu, dan lihat hasil `KNN-Only` vs `SGA-KNN`. Aman *read-only*. |
| **4. Reproduksi Eksperimen Penuh** | Dataset Kaggle mentah (`raw_cache/`) + `REBUILD=True` | ~5,75 GiB | Hanya dibutuhkan bila ingin membangun ulang katalog, mengekstrak ulang fitur `922d`, atau menjalankan ulang optimasi SGA dari nol. |

---

## Struktur Repositori

```text
CardMatch/
├── TCG_KNN_GA_Colab.ipynb              # Notebook utama Google Colab (mode default: DEMO_ONLY)
├── README.md                           # Dokumentasi utama proyek
├── RELEASE_NOTES.md                    # Catatan rilis & daftar SHA-256 bukti terkunci
├── requirements.txt                    # Daftar dependensi Python
├── tcg/                                # 46 modul Python kanonik (preprocessing, fitur, KNN, SGA, demo)
├── tests/                              # Unit test terisolasi (CPU, tanpa dataset besar)
├── results/
│   └── physical_evaluation.csv         # Rekap agregat evaluasi foto fisik (val_s01 & test_s02)
├── artifacts/v2_2_sga/                 # Konfigurasi terkunci, master results, trace Gen-1 & grafik
│   ├── locked_config_v2_2_sga.json
│   ├── master_results_v2_2_sga.json
│   ├── sga_teaching_traces.json
│   ├── sga_recorded_gen1_trace.md
│   ├── figures/                        # Grafik konvergensi, Roulette Wheel, bobot & benchmark
│   └── user_photos/figures/            # Grafik evaluasi foto fisik AT-13 (val_s01 & test_s02)
└── docs/
    ├── USER_GUIDE_ID.md                # Panduan singkat pengguna eksternal (Bahasa Indonesia)
    ├── 02_dataset_audit.md             # Audit katalog & kualitas dataset
    ├── 03_academic_methodology_and_math.md
    ├── 11_cardmatch_v2_2_sga_report.md
    ├── 12_cardmatch_v2_2_at13_validation_and_protocol_audit.md
    ├── 13_cardmatch_v2_2_at13_final_test_report.md
    └── 14_annotated_walkthrough_protected_modules.md
```

---

## Persyaratan Runtime

- **Platform utama:** Google Colab (disarankan **GPU T4**, tetapi **CPU** tetap didukung dengan paritas numerik terhadap SciPy `cdist`).
- **Python & paket inti:** Python `>=3.10` (terverifikasi pada `3.13.18`), `numpy>=2.0`, `scipy>=1.13`, `scikit-learn>=1.5`, `scikit-image>=0.24`, `opencv-python-headless==4.14.0.*`, `Pillow>=10.4`, `torch>=2.4`, `matplotlib>=3.9`, `pandas>=2.2`.
  - **Catatan kompatibilitas OpenCV:** *cache* fitur v2 terverifikasi (`805a9b31743ecc5fb7743671`) mencatat tanda tangan `opencv == 4.14.0`. Sel `tcg-03` otomatis memeriksa versi OpenCV di Colab dan memberi peringatan jika runtime Colab bergeser di masa mendatang.
- **Paket runtime eksternal:** `CardMatch_v2_2_Runtime` (~549 MiB). Dataset Kaggle mentah (`raw_cache/`, 5,75 GiB) **tidak** diperlukan untuk inferensi interaktif.

---

## Cara Menjalankan di Google Colab (Pengguna Eksternal)

Panduan rinci berbahasa Indonesia tersedia pada [docs/USER_GUIDE_ID.md](docs/USER_GUIDE_ID.md).

### Metode Utama (Disarankan — Shared Google Drive Shortcut, 0 MB Kuota Drive)

1. **Buka folder paket runtime `CardMatch_v2_2_Runtime` (~549 MiB)** di Google Drive *(hak akses Viewer / read-only)*:  
   `https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing`
2. Di Google Drive, klik nama folder **`CardMatch_v2_2_Runtime`** di bagian atas (atau klik kanan folder) -> **Organize -> Add shortcut** (*Tambahkan pintasan*) -> **All locations -> My Drive -> Add** (atau klik ikon **Add shortcut to Drive** di kanan atas; pertahankan nama folder). Pintasan ini **tidak memakai kuota penyimpanan Drive Anda**.
3. Buka notebook melalui tombol berikut:  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CookieAL/CardMatch/blob/main/TCG_KNN_GA_Colab.ipynb)
4. *(Opsional)* Aktifkan GPU: **Runtime -> Change runtime type -> T4 GPU**.
5. Jalankan **Bagian 1 (`tcg-03`)** dengan `MODE = "DEMO_ONLY"` (*default*). Izinkan akses Google Drive saat diminta; notebook akan **mendeteksi `CardMatch_v2_2_Runtime` secara otomatis** dalam mode *read-only* dan memvalidasi seluruh file wajib serta paritas KNN.
6. Untuk langsung mengenali foto kartu Anda, jalankan **Bagian 10 (`tcg-21`)** (`RUN_INTERACTIVE_UPLOAD = True`), klik **Choose Files**, lalu unggah foto `.jpg`, `.png`, atau `.webp`.
   - Untuk melihat seluruh tabel, grafik, dan *recorded SGA trace* sebelum demo, Anda juga dapat menjalankan **Runtime -> Run all** dengan aman (Bagian 9 otomatis *read-only*, `RUN_FORMAL_EVALUATION = False`).

### Metode Alternatif (Fallback)

- **Fallback A (Salinan Drive Pribadi):** jika akun Google Workspace membatasi *shortcut* folder bersama, salin/unggah folder `CardMatch_v2_2_Runtime` ke `My Drive` Anda (~549 MiB) lalu jalankan `tcg-03` (atau atur `WORKSPACE_DIR = "/content/drive/MyDrive/..."`).
- **Fallback B (Arsip Langsung Tanpa Drive):** atur `USE_GOOGLE_DRIVE = False` dan isi `RUNTIME_ARCHIVE_URL` pada sel `tcg-03` (atau unggah `CardMatch_v2_2_Runtime.zip` ke `/content/`) agar notebook mengekstrak paket runtime langsung ke `/content/tcg-runtime`.
- **Fallback C (Bangun Ulang Mandiri dari Kaggle):** apabila paket runtime bersama tidak tersedia atau redistribusi *thumbnail* tidak memungkinkan, lihat bagian *Reproduksi Eksperimen* di bawah untuk membangun katalog langsung dari Kaggle dengan kredensial Anda sendiri.

---

## Contoh Output & Interpretasi Pengenalan

Demo interaktif pada Bagian 10 (`tcg-21`) menampilkan empat panel sekaligus: **(1)** foto asli + kotak kandidat lokalisasi, **(2)** citra kanonik `160 × 224` + kualitas *blur/glare*, **(3)** hasil `KNN-Only (922d)`, dan **(4)** hasil `SGA-KNN (699d / 287d)`, disertai daftar *Top-5* kandidat katalog dan *thumbnail* referensi:

| Status Keluaran | Arti Teknis |
|---|---|
| `ACCEPTED` + `known_match` | *Franchise* diterima pada Tahap 1 dan kartu cocok yakin pada katalog `35.007` kartu (`d1` dan rasio `d1/d2` melewati gerbang Tahap 2). |
| `ACCEPTED` + `ambiguous_identity` | *Franchise* diterima dan kandidat terdekat dekat secara visual, tetapi kandidat `#2` terlalu mirip (umum pada *reprint* berilustrasi identik). |
| `ACCEPTED` + `unknown_identity` | *Franchise* diterima (Pokémon atau Yu-Gi-Oh!), tetapi kartu belum terdaftar di katalog atau terganggu pantulan foil berat. |
| `unconfirmed_franchise_candidate` | Berada di zona ambang tipis Tahap 1 (`accepted = False`); kandidat ditampilkan hanya dengan label `[DIAGNOSTIC ONLY]`. |
| `rejected_unsupported_or_noncard` | Ditolak pada Tahap 1 sebagai kartu *franchise* tidak didukung atau objek non-kartu. |

> **Catatan penting:** jarak Euclidean ($d_1$, $d_{\text{win}}$), rasio pesaing ($d_1/d_2$, *competing ratio*), dan fraksi suara $K = 5$ (`vote_frac`) **bukan probabilitas terkalibrasi**.

---

## Hasil Eksperimen Utama (CardMatch v2.2 Terkunci)

Seluruh hasil di bawah berasal dari konfigurasi terkunci `locked_config_v2_2_sga.json` (SHA-256 `5c0b99c2...`). **Evaluasi validasi (`val_s01`), uji akhir fisik independen (`test_s02`), dan *historical benchmark* dilaporkan secara terpisah.**

### 1. Evaluasi Foto Fisik Independen AT-13 (`test_s02`, $n = 20$) & Validasi (`val_s01`, $n = 20$)

| Skenario Pengujian Foto Fisik | `val_s01` (`n=20`) KNN-Only | `val_s01` (`n=20`) SGA-KNN | `test_s02` (`n=20`) KNN-Only | `test_s02` (`n=20`) SGA-KNN |
|---|---:|---:|---:|---:|
| Known Indexed (Level 2 Artwork / Passcode) | 5/10 (50,0%) *(Raw Top-1 10/10)* | 5/10 (50,0%) *(Raw Top-1 10/10)* | 6/7 (85,7%) | 6/7 (85,7%) |
| Uncatalogued Yu-Gi-Oh! (Franchise Retained + Unknown ID) | N/A (`n=0`) | N/A (`n=0`) | 2/3 (66,7%) | **3/3 (100,0%)** |
| Unsupported TCG Rejected (`0%` FAR pada SGA) | 5/5 (100,0%) | 5/5 (100,0%) | 4/5 (80,0%) | **5/5 (100,0%)** |
| Real Non-Card Photos Rejected (`0%` FAR) | 5/5 (100,0%) | 5/5 (100,0%) | 5/5 (100,0%) | 5/5 (100,0%) |
| **Overall End-to-End Correctness (`N = 20`)** | **15/20 (75,0%)** | **15/20 (75,0%)** | **17/20 (85,0%)** | **19/20 (95,0%)** |
| Level 3 — Exact-Printing Identification | N/A | N/A | N/A | N/A |
| Rata-rata Rasio `d1/d2` Known *(lebih kecil lebih tajam)* | 0,7890 | **0,6547** | 0,7559 | **0,6006** |

> **Klarifikasi metrik:** angka **`19/20 (95,0%)`** pada `test_s02` adalah **kebenaran *end-to-end* gabungan** (mencakup kartu dikenal, kartu belum terdaftar, kartu *unsupported*, dan objek non-kartu), **bukan** akurasi identifikasi kartu tepat (*known-card identification* = **`6/7` atau `85,7%`** untuk KNN-Only maupun SGA-KNN; satu kegagalan bersama `[06]` berasal dari lokalisasi sub-kotak internal yang aman ditolak di Tahap 1).

![Perbandingan Evaluasi Foto Fisik val_s01 vs test_s02](artifacts/v2_2_sga/user_photos/figures/at13_val_vs_test_comparison.png)

![Diagnostik Uji Akhir Independen test_s02](artifacts/v2_2_sga/user_photos/figures/at13_test_s02_diagnostics.png)

### 2. Perbandingan *Historical Benchmark* & Random Search (Bukan *Untouched Final Test*)

Pada partisi *benchmark* historis v2/v2.1 (evaluasi regresi dengan kondisi setara), SGA 12-bit (`699d / 287d`) dibandingkan terhadap `KNN-Only (922d)`, `SGA 48-bit (731d / 775d)`, serta kontrol acak setara (`Random Control 12-bit` & `48-bit`):
- SGA 12-bit unggul pada reduksi dimensi identitas terbesar (`287d`, `-68,9%`), *Clean Franchise Macro-F1* (`0,9962`), *Mild/Rot90 Top-1* (`98,3%` / `95,0%`), dan penolakan *MTG DMU* (`100,0%`, `0%` FAR).
- *Random Control 12-bit* (`595d / 351d`) mencatat skor sedikit lebih tinggi pada *Hard Pairs Top-1* (`61,0%` vs `57,0%`) dan *Uncatalogued Clean/Photo* (`93,8% / 80,0%` vs `92,1% / 79,2%`), karena pada ruang pencarian 12-bit ($2^{12} = 4.096$) anggaran evaluasi acak sudah mencakup ~15–21% ruang pencarian.

![Historical benchmark comparison](artifacts/v2_2_sga/figures/sga_historical_benchmark_comparison.png)

---

## Batasan yang Diketahui

1. **Cakupan bahasa katalog:** `99,997%` katalog referensi berbahasa Inggris (`0` karakter CJK). Kartu fisik berbahasa Indonesia atau Jepang hanya dinilai pada *Level 2* (padanan ilustrasi / *passcode*), sementara *Level 3* (*exact printing*) berstatus `N/A`.
2. **Ukuran sampel fisik terbatas:** `val_s01` dan `test_s02` masing-masing berjumlah `n = 20`; seluruh 5 kartu Pokémon di `test_s02` adalah kartu non-foil tipe Air tanpa *reprint*, dan tidak ada sampel Pokémon belum terdaftar pada `test_s02`.
3. **Pantulan foil berat & *reprint* identik:** kilau holografis/pelangi berat (seperti di `val_s01`) dapat mendorong jarak fitur melewati ambang penerimaan meskipun *Raw Top-1* benar, sementara kartu *reprint* dengan ilustrasi sama memicu status `ambiguous_identity`.
4. **Orientasi & format gambar:** koreksi rotasi otomatis mendukung kemiringan $90^\circ$ (belum $180^\circ$ terbalik); foto `.heic` dari iPhone perlu dikonversi ke `.jpg` atau `.png` terlebih dahulu.
5. **Kegagalan lokalisasi pada foto terpotong sangat rapat:** garis tepi tipis dapat membuat foto lolos dari `already_cropped` dan mengunci sub-kotak internal (solusi di demo: aktifkan `COMPARE_LOCALIZATION_MODES = True` atau `LOCALIZATION_MODE = "full_image"` / `MANUAL_CORNERS`).

---

## Reproduksi & Pengujian

### 1. Menjalankan *Unit Test* Terisolasi (Lokal CPU, Tanpa Dataset)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q tests/
```

### 2. Reproduksi Penuh dari Dataset Kaggle Mentah

Jika Anda ingin membangun ulang katalog, *cache* fitur `922d`, atau menjalankan ulang eksperimen dari nol:
1. Dataset sumber:
   - [Pokémon TCG All Image Cards](https://www.kaggle.com/datasets/ellimaaac/pokemon-tcg-all-image-cards) (`v9`, `21.340` kartu layak)
   - [All Yu-Gi-Oh! Cards](https://www.kaggle.com/datasets/faresbbch/all-yu-gi-oh-cards) (`v2`, `14.147` kartu layak dari `14.198` rekam; `51` dikeluarkan)
   - *Magic: The Gathering* (Scryfall API) dan foto non-kartu alami untuk pengujian *open-set*.
2. Di Colab, siapkan `KAGGLE_API_TOKEN` melalui Colab Secrets (`USE_KAGGLE_SECRET = True`), gunakan *workspace* Google Drive pribadi yang dapat ditulis, atur `REBUILD = True` pada Bagian 1/2 untuk membangun snapshot katalog & `features_v2.npz`, dan gunakan `MODE = "FULL_EXPERIMENT"` hanya bila sengaja menjalankan ulang eksperimen (jangan menimpa artefak evaluasi AT-13 terkunci).

---

## Dokumentasi Lengkap

- [Panduan Penggunaan Singkat (Bahasa Indonesia)](docs/USER_GUIDE_ID.md)
- [Audit Dataset & Katalog](docs/02_dataset_audit.md)
- [Metodologi Algoritma & Penurunan Matematis](docs/03_academic_methodology_and_math.md)
- [Laporan Optimasi SGA & Benchmark 5 Model](docs/11_cardmatch_v2_2_sga_report.md)
- [Audit Validasi Foto Fisik (`val_s01`)](docs/12_cardmatch_v2_2_at13_validation_and_protocol_audit.md)
- [Laporan Uji Akhir Independen (`test_s02`)](docs/13_cardmatch_v2_2_at13_final_test_report.md)
- [Panduan Kode Modul Terproteksi Checksum](docs/14_annotated_walkthrough_protected_modules.md)
- [Rekap Evaluasi Fisik (CSV)](results/physical_evaluation.csv)
- [Recorded SGA Trace Generasi-1](artifacts/v2_2_sga/sga_recorded_gen1_trace.md)
- [Release Notes & SHA-256 Hashes](RELEASE_NOTES.md)

---

## Atribusi, Lisensi & Catatan

- **Dataset pihak ketiga:** katalog dibangun dari dataset komunitas Kaggle (`ellimaaac/pokemon-tcg-all-image-cards` v9 dan `faresbbch/all-yu-gi-oh-cards` v2, ditandai `CC0: Public Domain` oleh pengunggah Kaggle) serta citra uji *Magic: The Gathering* dari Scryfall API.
- **Hak kekayaan intelektual:** seluruh ilustrasi kartu, nama karakter, dan merek dagang Pokémon, Yu-Gi-Oh!, Magic: The Gathering, Digimon, dan lainnya tetap merupakan hak milik pemegang hak masing-masing (The Pokémon Company / Nintendo / Creatures / GAME FREAK; Konami Digital Entertainment / Studio Dice / Shueisha / TV Tokyo; Wizards of the Coast; dll.). Repositori ini tidak mendistribusikan file gambar dataset mentah maupun memberikan lisensi atas materi pihak ketiga; paket runtime berisi *thumbnail* referensi (`thumbnails.zip`) hanya ditujukan untuk evaluasi dan demonstrasi non-komersial.
- **Bantuan AI:** sebagian rekayasa perangkat lunak dan penyusunan dokumentasi dilakukan dengan bantuan alat berbasis AI.
