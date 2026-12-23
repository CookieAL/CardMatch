# CardMatch (v2.2)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CookieAL/CardMatch/blob/main/TCG_KNN_GA_Colab.ipynb)

**Identifikasi Kartu Pokémon TCG dan Yu-Gi-Oh! TCG Menggunakan Group-Weighted KNN dengan Seleksi Fitur Binary Simple Genetic Algorithm (12-bit)**

CardMatch merupakan proyek pengenalan kartu Pokémon TCG dan Yu-Gi-Oh! TCG berbasis *computer vision* dan *machine learning*. Sistem bekerja dalam dua tahap, yaitu klasifikasi *franchise* dan identifikasi kartu berdasarkan fitur visual. Metode **K-Nearest Neighbors (KNN)** digunakan untuk membandingkan fitur yang diekstraksi menggunakan OpenCV. Sementara itu, **Binary Simple Genetic Algorithm (SGA) 12-bit** digunakan secara *offline* untuk menentukan kombinasi grup fitur berdasarkan data validasi.

---

## Project Overview

- **Franchise yang didukung:** **Pokémon TCG** (`21.340` referensi katalog) dan **Yu-Gi-Oh! TCG** (`14.147` referensi katalog).
- **Penanganan data *open-set*:**
  - Kartu dari *franchise* lain (misalnya *Magic: The Gathering*, *Digimon*, *CookieRun: Braverse*) serta foto non-kartu ditolak pada Tahap 1 (*Franchise Rejection Gate*).
  - Kartu Pokémon atau Yu-Gi-Oh! yang tidak dapat dicocokkan secara yakin dengan indeks (`35.007` kartu terindeks, dengan `480` kartu dikeluarkan untuk pengujian *open-set*) tetap dikenali berdasarkan *franchise* dan diberi status `unknown_identity` pada Tahap 2.
  - Kartu *reprint* dengan beberapa edisi berilustrasi identik ditandai `ambiguous_identity` karena sistem belum dapat membedakan edisi kartu secara pasti.
- **Ruang lingkup sistem:** *pipeline* utama tidak menggunakan CNN, *neural network*, *transformer*, OCR, maupun SIFT/ORB. Seluruh lokalisasi kartu dan ekstraksi fitur menggunakan OpenCV klasik.

---

## System Architecture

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

## Core Algorithms

### 1. Group-Weighted Euclidean KNN (`tcg/knn_v2.py`)
- Masing-masing dari 12 grup fitur dinormalisasi menggunakan L2 ($\|\hat{\mathbf{f}}_g\|_2 = 1$), lalu dikalikan $\sqrt{w_g}$ sesuai bobot hasil decoding kromosom SGA. Grup dengan bobot `0` tidak disertakan dalam indeks sehingga perhitungan jarak Euclidean dapat dilakukan dengan lebih cepat.
- **Tahap 1 (*Franchise Classification*, $K = 5$):** *distance-weighted class-balanced voting* dengan mekanisme penolakan *open-set* 2D (`hybrid_margin`) berdasarkan jarak rata-rata tetangga pemenang dan *competing ratio* (`tcg/rejection_v2_1.py`).
- **Tahap 2 (*Identity Retrieval*, $K = 1$ & *Top-K*):** pencarian identitas berdasarkan *franchise* (`franchise_first`) terhadap `35.007` kartu dengan ambang jarak $d_1$ dan rasio pesaing $d_1 / d_2$ (`tcg/rejection.py`).

### 2. Offline Binary Simple Genetic Algorithm (`tcg/sga.py`)
- **Representasi:** kromosom biner 12-bit (`1` bit per grup fitur, bobot seragam $1/k$ pada $k$ grup aktif. Kromosom `000000000000` dianggap tidak valid dan memiliki `fitness = 0`).
- **Operator:** inisialisasi populasi $N = 24$, maksimum `30` generasi untuk setiap *seed* (`11, 22, 33`), *Roulette Wheel Selection*, *one-point crossover* ($P_c = 0{,}85$), *per-bit flip mutation* ($P_m = 0{,}01$), *generational replacement*, dan pelacakan *best-ever* terpisah tanpa elitisme.
- Konfigurasi hasil optimasi disimpan sebagai konfigurasi tetap pada `artifacts/v2_2_sga/locked_config_v2_2_sga.json` (SHA-256 `5c0b99c2...`).

---

## Feature Extraction and Selection (922 → 699 / 287 Dimensions)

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

Pengurangan jumlah dimensi fitur pada tahap identifikasi dari `922` menjadi `287` (`-68,9%`) mempercepat proses pencarian identitas menggunakan CPU pada `35.007` kartu sebesar **`2,85×–3,27×`** (`50,74 ms/q -> 15,50–17,80 ms/q`). Namun, sebagian besar waktu pemrosesan *end-to-end* masih digunakan untuk I/O dan lokalisasi kartu menggunakan OpenCV (~179 ms median pada `test_s02`).

---

## Source Code and Runtime Package

Proyek ini terdiri dari empat komponen dengan kebutuhan file dan tujuan penggunaan yang berbeda.

| Komponen | Lokasi | Ukuran | Keterangan |
|---|---|---:|---|
| **1. Kode sumber dan hasil eksperimen** | Repositori GitHub ini (`CookieAL/CardMatch`) | ~4 MiB | Berisi 46 modul `tcg/`, notebook Colab, *unit test* terisolasi, *locked config*, grafik, dan dokumentasi. **Repositori GitHub saja belum cukup untuk menjalankan inferensi terhadap seluruh katalog.** |
| **2. Paket Runtime (`CardMatch_v2_2_Runtime`)** | [Google Drive Runtime Folder](https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing) (*Viewer / read-only*) | ~549 MiB | Berisi *snapshot* katalog yang telah diverifikasi (`35.487` kartu + `thumbnails.zip`), *cache* fitur `922d` (`features_v2.npz`, 92 MiB), `protocol_manifest.csv`, *locked config*, dan ringkasan hasil dalam mode *read-only*. **Paket ini dapat digunakan untuk menjalankan demo interaktif `DEMO_ONLY` tanpa dataset Kaggle mentah.** |
| **3. Inferensi Interaktif (`DEMO_ONLY`)** | Google Colab + `CardMatch_v2_2_Runtime` | ~10–15 dtk muat | Jalankan Bagian 1 (`tcg-03`) lalu Bagian 10 (`tcg-21`), unggah foto kartu, dan lihat hasil `KNN-Only` vs `SGA-KNN`. File runtime hanya dibaca tanpa diubah. |
| **4. Reproduksi Eksperimen Penuh** | Dataset Kaggle mentah (`raw_cache/`) + `REBUILD=True` | ~5,75 GiB | Diperlukan jika ingin membangun ulang katalog, mengekstrak ulang fitur `922d`, atau menjalankan ulang optimasi SGA dari nol. |

---

## Repository Structure

```text
CardMatch/
├── TCG_KNN_GA_Colab.ipynb              # Notebook utama Google Colab (mode default: DEMO_ONLY)
├── README.md                           # Dokumentasi utama proyek
├── RELEASE_NOTES.md                    # Catatan rilis dan SHA-256 artefak tetap
├── requirements.txt                    # Daftar dependensi Python
├── tcg/                                # 46 modul Python utama (preprocessing, fitur, KNN, SGA, demo)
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

## Runtime Requirements

- **Platform utama:** Google Colab (disarankan **GPU T4**, tetapi **CPU** tetap didukung dengan paritas numerik terhadap SciPy `cdist`).
- **Python dan paket utama:** Python `>=3.10` (terverifikasi pada `3.13.18`), `numpy>=2.0`, `scipy>=1.13`, `scikit-learn>=1.5`, `scikit-image>=0.24`, `opencv-python-headless==4.14.0.*`, `Pillow>=10.4`, `torch>=2.4`, `matplotlib>=3.9`, `pandas>=2.2`.
  - **Catatan kompatibilitas OpenCV:** *cache* fitur v2 terverifikasi (`805a9b31743ecc5fb7743671`) menyimpan informasi versi `opencv == 4.14.0`. Sel `tcg-03` otomatis memeriksa versi OpenCV di Colab dan memberi peringatan jika versi OpenCV pada runtime Colab berubah.
- **Paket runtime eksternal:** `CardMatch_v2_2_Runtime` (~549 MiB). Dataset Kaggle mentah (`raw_cache/`, 5,75 GiB) **tidak** diperlukan untuk inferensi interaktif.

---

## Getting Started with Google Colab

Panduan rinci berbahasa Indonesia tersedia pada [docs/USER_GUIDE_ID.md](docs/USER_GUIDE_ID.md).

### Recommended Setup: Google Drive Shortcut

1. **Buka folder paket runtime `CardMatch_v2_2_Runtime` (~549 MiB)** di Google Drive *(hak akses Viewer / read-only)*:  
   `https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing`
2. Di Google Drive, klik nama folder **`CardMatch_v2_2_Runtime`** di bagian atas (atau klik kanan folder) -> **Organize -> Add shortcut** (*Tambahkan shortcut*) -> **All locations -> My Drive -> Add** (atau klik ikon **Add shortcut to Drive** di kanan atas, dan pertahankan nama folder). Shortcut ini **tidak memakai kuota penyimpanan Drive Anda**.
3. Buka notebook melalui tombol berikut:  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CookieAL/CardMatch/blob/main/TCG_KNN_GA_Colab.ipynb)
4. *(Opsional)* Aktifkan GPU: **Runtime -> Change runtime type -> T4 GPU**.
5. Jalankan **Bagian 1 (`tcg-03`)** dengan `MODE = "DEMO_ONLY"` (*default*). Izinkan akses Google Drive saat diminta. Notebook akan **mendeteksi `CardMatch_v2_2_Runtime` secara otomatis** dalam mode *read-only* dan memeriksa kelengkapan file dan kesesuaian hasil perhitungan KNN.
6. Untuk langsung mengenali foto kartu Anda, jalankan **Bagian 10 (`tcg-21`)** (`RUN_INTERACTIVE_UPLOAD = True`), klik **Choose Files**, lalu unggah foto `.jpg`, `.png`, atau `.webp`.
   - Untuk melihat seluruh tabel, grafik, dan *recorded SGA trace* sebelum demo, Anda juga dapat menjalankan **Runtime -> Run all** dengan aman (Bagian 9 otomatis *read-only*, `RUN_FORMAL_EVALUATION = False`).

### Alternative Setup

- **Fallback A (Salinan Google Drive Pribadi):** jika akun Google Workspace membatasi *shortcut* folder bersama, salin/unggah folder `CardMatch_v2_2_Runtime` ke `My Drive` Anda (~549 MiB) lalu jalankan `tcg-03` (atau atur `WORKSPACE_DIR = "/content/drive/MyDrive/..."`).
- **Fallback B (File ZIP Tanpa Google Drive):** atur `USE_GOOGLE_DRIVE = False` dan isi `RUNTIME_ARCHIVE_URL` pada sel `tcg-03` (atau unggah `CardMatch_v2_2_Runtime.zip` ke `/content/`) agar notebook mengekstrak paket runtime langsung ke `/content/tcg-runtime`.
- **Fallback C (Pembuatan Ulang Runtime dari Kaggle):** apabila paket runtime bersama tidak tersedia atau redistribusi *thumbnail* tidak memungkinkan, lihat bagian *Reproduksi Eksperimen* di bawah untuk membangun katalog langsung dari Kaggle dengan kredensial Anda sendiri.

---

## Recognition Output and Interpretation

Demo interaktif pada Bagian 10 (`tcg-21`) menampilkan empat panel sekaligus: **(1)** foto asli beserta kotak kandidat lokalisasi, **(2)** citra kanonik `160 × 224` beserta hasil pemeriksaan *blur* dan *glare*, **(3)** hasil `KNN-Only (v2.2)` (`922d`), dan **(4)** hasil `SGA-KNN (v2.2)` (`699d / 287d`), disertai daftar *Top-5* kandidat katalog dan *thumbnail* referensi:

| Status Output | Arti Teknis |
|---|---|
| `ACCEPTED` + `known_match` | *Franchise* diterima pada Tahap 1 dan identitas kartu memenuhi kriteria penerimaan pada katalog `35.007` kartu (`d1` dan rasio `d1/d2` memenuhi ambang penerimaan Tahap 2). |
| `ACCEPTED` + `ambiguous_identity` | *Franchise* diterima dan kandidat terdekat memiliki kemiripan visual yang tinggi, tetapi kandidat `#2` terlalu mirip (umum pada *reprint* berilustrasi identik). |
| `ACCEPTED` + `unknown_identity` | *Franchise* diterima (Pokémon atau Yu-Gi-Oh!), tetapi sistem belum dapat menerima identitas katalog secara yakin. Status ini tidak selalu berarti kartu absen dari katalog karena juga dapat dipicu pantulan foil kuat, lokalisasi kurang tepat, atau kartu *alternative artwork* yang tidak memiliki ilustrasi padanan di indeks. |
| `unconfirmed_franchise_candidate` | Hasil klasifikasi berada di sekitar ambang penerimaan Tahap 1 (`accepted = False`). Kandidat ditampilkan hanya dengan label `[DIAGNOSTIC ONLY]`. |
| `rejected_unsupported_or_noncard` | Ditolak pada Tahap 1 sebagai kartu *franchise* tidak didukung atau objek non-kartu. |

> **Catatan penting:** jarak Euclidean ($d_1$, $d_{\text{win}}$), rasio pesaing ($d_1/d_2$, *competing ratio*), dan fraksi suara $K = 5$ (`vote_frac`) **bukan probabilitas terkalibrasi**.

---

## Experimental Results (CardMatch v2.2)

Seluruh hasil berikut menggunakan konfigurasi tetap `locked_config_v2_2_sga.json` (SHA-256 `5c0b99c2...`). **Evaluasi validasi (`val_s01`), uji akhir fisik independen (`test_s02`), dan *historical benchmark* dilaporkan secara terpisah.**

### 1. Physical Card Photo Evaluation: Validation and Independent Test (AT-13)

| Skenario Pengujian Foto Fisik | `val_s01` (`n=20`) KNN-Only | `val_s01` (`n=20`) SGA-KNN | `test_s02` (`n=20`) KNN-Only | `test_s02` (`n=20`) SGA-KNN |
|---|---:|---:|---:|---:|
| Known Indexed (Level 2 Artwork / Passcode) | 5/10 (50,0%) *(Raw Top-1 10/10)* | 5/10 (50,0%) *(Raw Top-1 10/10)* | 6/7 (85,7%) | 6/7 (85,7%) |
| Uncatalogued Yu-Gi-Oh! (Franchise Retained + Unknown ID) | N/A (`n=0`) | N/A (`n=0`) | 2/3 (66,7%) | **3/3 (100,0%)** |
| Unsupported TCG Rejected (`0%` FAR pada SGA) | 5/5 (100,0%) | 5/5 (100,0%) | 4/5 (80,0%) | **5/5 (100,0%)** |
| Real Non-Card Photos Rejected (`0%` FAR) | 5/5 (100,0%) | 5/5 (100,0%) | 5/5 (100,0%) | 5/5 (100,0%) |
| **Overall End-to-End Correctness (`N = 20`)** | **15/20 (75,0%)** | **15/20 (75,0%)** | **17/20 (85,0%)** | **19/20 (95,0%)** |
| Level 3 — Exact-Printing Identification | N/A | N/A | N/A | N/A |
| Rata-rata Rasio `d1/d2` Known *(nilai lebih kecil menunjukkan pemisahan kandidat yang lebih baik)* | 0,7890 | **0,6547** | 0,7559 | **0,6006** |

> **Klarifikasi metrik:** angka **`19/20 (95,0%)`** pada `test_s02` adalah **tingkat keberhasilan sistem secara keseluruhan (*end-to-end correctness*)** (mencakup kartu dikenal, kartu belum terdaftar, kartu *unsupported*, dan objek non-kartu), **bukan** akurasi identifikasi kartu yang terdaftar (*known-card identification* = **`6/7` atau `85,7%`** untuk KNN-Only maupun SGA-KNN). Kedua metode gagal pada sampel `[06]` karena lokalisasi mendeteksi bagian internal kartu sehingga sampel ditolak pada Tahap 1.

![Perbandingan Evaluasi Foto Fisik val_s01 vs test_s02](artifacts/v2_2_sga/user_photos/figures/at13_val_vs_test_comparison.png)

![Diagnostik Uji Akhir Independen test_s02](artifacts/v2_2_sga/user_photos/figures/at13_test_s02_diagnostics.png)

### 2. Historical Benchmark and Random Search Comparison (Not an Untouched Final Test)

Pada partisi *benchmark* historis v2/v2.1 (evaluasi regresi dengan kondisi setara), SGA 12-bit (`699d / 287d`) dibandingkan terhadap `KNN-Only (922d)`, `SGA 48-bit (731d / 775d)`, serta kontrol acak setara (`Random Control 12-bit` & `48-bit`):
- SGA 12-bit menghasilkan reduksi dimensi identitas terbesar (`287d`, `-68,9%`), *Clean Franchise Macro-F1* (`0,9962`), *Mild/Rot90 Top-1* (`98,3%` / `95,0%`), dan penolakan *MTG DMU* (`100,0%`, `0%` FAR).
- *Random Control 12-bit* (`595d / 351d`) mencatat skor sedikit lebih tinggi pada *Hard Pairs Top-1* (`61,0%` vs `57,0%`) dan *Uncatalogued Clean/Photo* (`93,8% / 80,0%` vs `92,1% / 79,2%`), karena pada ruang pencarian 12-bit ($2^{12} = 4.096$) anggaran evaluasi acak sudah mencakup ~15–21% ruang pencarian.

![Historical benchmark comparison](artifacts/v2_2_sga/figures/sga_historical_benchmark_comparison.png)

---

## System Limitations

1. **Cakupan bahasa katalog:** `99,997%` katalog referensi berbahasa Inggris (`0` karakter CJK). Kartu fisik berbahasa Indonesia atau Jepang hanya dinilai pada *Level 2* (padanan ilustrasi / *passcode*), sedangkan *Level 3* (*exact printing*) berstatus `N/A`.
2. **Ukuran sampel fisik terbatas:** `val_s01` dan `test_s02` masing-masing terdiri dari `20` sampel. Seluruh 5 kartu Pokémon di `test_s02` adalah kartu non-foil tipe Air tanpa *reprint*, dan tidak ada sampel Pokémon belum terdaftar pada `test_s02`.
3. **Pantulan foil dan *reprint* identik:** pantulan holografis yang kuat (seperti di `val_s01`) dapat menyebabkan jarak fitur melebihi ambang penerimaan meskipun *Raw Top-1* benar, sementara kartu *reprint* dengan ilustrasi sama memicu status `ambiguous_identity`.
4. **Orientasi dan format gambar:** koreksi rotasi otomatis mendukung rotasi $90^\circ$, tetapi belum mendukung rotasi terbalik $180^\circ$. Format gambar statis yang didukung secara resmi adalah `.jpg`, `.png`, dan `.webp`. Foto `.heic` dari iPhone perlu dikonversi terlebih dahulu, dan dukungan umum untuk *animated GIF* tidak diklaim meskipun Pillow kadang dapat mendekode satu *frame*.
5. **Kegagalan lokalisasi pada foto terpotong sangat rapat:** garis tepi tipis dapat membuat foto lolos dari `already_cropped` dan mendeteksi bagian internal kartu sebagai batas kartu (solusi di demo: aktifkan `COMPARE_LOCALIZATION_MODES = True` atau `LOCALIZATION_MODE = "full_image"` / `MANUAL_CORNERS`).
6. **Alternative artwork pada passcode Yu-Gi-Oh! yang sama:** setiap *passcode* pada katalog Yu-Gi-Oh! (`14.147` kartu) hanya memiliki `1` gambar referensi (`identity_level = "card"`, misalnya `Blue-Eyes White Dragon` pada `yugioh::89631139`). Cetakan dengan *alternative artwork* pada *passcode* yang sama dapat ditolak pada Tahap 2 sebagai `unknown_identity` sambil tetap mempertahankan *franchise* Yu-Gi-Oh! tanpa menerima identitas yang keliru.

---

## Reproducibility and Testing

### 1. Local Unit Testing (CPU, No Dataset Required)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q tests/
```

### 2. Full Reproduction from Raw Kaggle Datasets

Jika Anda ingin membangun ulang katalog, *cache* fitur `922d`, atau menjalankan ulang eksperimen dari nol:
1. Dataset sumber:
   - [Pokémon TCG All Image Cards](https://www.kaggle.com/datasets/ellimaaac/pokemon-tcg-all-image-cards) (`v9`, `21.340` kartu layak)
   - [All Yu-Gi-Oh! Cards](https://www.kaggle.com/datasets/faresbbch/all-yu-gi-oh-cards) (`v2`, `14.147` kartu layak dari `14.198` data awal dengan `51` data dikeluarkan)
   - *Magic: The Gathering* (Scryfall API) dan foto non-kartu alami untuk pengujian *open-set*.
2. Di Colab, siapkan `KAGGLE_API_TOKEN` melalui Colab Secrets (`USE_KAGGLE_SECRET = True`), gunakan *workspace* Google Drive pribadi yang dapat ditulis, atur `REBUILD = True` pada Bagian 1/2 untuk membangun *snapshot* katalog dan `features_v2.npz`, dan gunakan `MODE = "FULL_EXPERIMENT"` hanya bila sengaja menjalankan ulang eksperimen (jangan menimpa artefak evaluasi AT-13 terkunci).

---

## Documentation

- [Panduan Penggunaan Singkat (Bahasa Indonesia)](docs/USER_GUIDE_ID.md)
- [Audit Dataset dan Katalog](docs/02_dataset_audit.md)
- [Metodologi Algoritma dan Penurunan Matematis](docs/03_academic_methodology_and_math.md)
- [Laporan Optimasi SGA dan Benchmark 5 Model](docs/11_cardmatch_v2_2_sga_report.md)
- [Audit Validasi Foto Fisik (`val_s01`)](docs/12_cardmatch_v2_2_at13_validation_and_protocol_audit.md)
- [Laporan Uji Akhir Independen (`test_s02`)](docs/13_cardmatch_v2_2_at13_final_test_report.md)
- [Panduan Kode Modul Terproteksi Checksum](docs/14_annotated_walkthrough_protected_modules.md)
- [Rekap Evaluasi Fisik (CSV)](results/physical_evaluation.csv)
- [Recorded SGA Trace Generasi-1](artifacts/v2_2_sga/sga_recorded_gen1_trace.md)
- [Release Notes dan SHA-256 Hashes](RELEASE_NOTES.md)

---

## Attribution and Licensing

- **Dataset pihak ketiga:** katalog dibangun dari dataset komunitas Kaggle (`ellimaaac/pokemon-tcg-all-image-cards` v9 dan `faresbbch/all-yu-gi-oh-cards` v2, diberi label `CC0: Public Domain` oleh pengunggah Kaggle) serta citra uji *Magic: The Gathering* dari Scryfall API.
- **Hak kekayaan intelektual:** seluruh ilustrasi kartu, nama karakter, dan merek dagang Pokémon, Yu-Gi-Oh!, Magic: The Gathering, Digimon, dan lainnya tetap merupakan hak milik pemegang hak masing-masing (The Pokémon Company, Nintendo, Creatures, GAME FREAK, Konami Digital Entertainment, Studio Dice, Shueisha, TV Tokyo, Wizards of the Coast, dan pemegang hak terkait lainnya). Repositori ini tidak mendistribusikan file gambar dataset mentah maupun memberikan lisensi atas materi pihak ketiga. Paket runtime berisi *thumbnail* referensi (`thumbnails.zip`) ditujukan untuk evaluasi dan demonstrasi non-komersial. Label lisensi dataset dari pengunggah tidak serta-merta memberikan izin redistribusi ilustrasi kartu yang dimiliki pihak ketiga.
- **Bantuan AI:** AI digunakan sebagai alat bantu dalam sebagian proses pengembangan perangkat lunak dan penyusunan dokumentasi.
