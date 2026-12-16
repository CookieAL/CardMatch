# CardMatch

**Identifikasi Kartu Pokémon dan Yu-Gi-Oh! dari Foto Menggunakan KNN dengan Optimasi Algoritma Genetika**

Tugas Besar Kecerdasan Buatan · S1 Teknik Komputer, Universitas Telkom · 2026/2027

CardMatch menggunakan K-Nearest Neighbors (KNN) untuk mengenali kartu dari foto. Simple Genetic Algorithm (SGA) digunakan untuk memilih feature group yang dipakai KNN. Optimasi dilakukan sebelum inference, bukan setiap kali foto baru dimasukkan.

## Cara kerja

```mermaid
flowchart TD
 A[Foto input] --> B[Card localization dan preprocessing]
 B --> C[Feature extraction: 12 groups, 922 dimensions]
 C --> D[Stage 1: Franchise KNN, k=5]
 D --> E{Franchise diterima?}
 E -->|Ya| F[Stage 2: Identity KNN, k=1]
 E -->|Tidak| G[Rejected atau unconfirmed]
 F --> H[Catalog match, unknown, atau ambiguous]
 I[Validation data] --> J[Offline binary SGA]
 J -. Feature mask .-> D
 J -. Feature mask .-> F
```

SGA memakai binary chromosome 12-bit, population 24, maksimum 30 generasi per seed, Roulette Wheel Selection, one-point crossover (Pc=0.85), dan per-bit mutation (Pm=0.01). Best-ever chromosome disimpan terpisah tanpa elitism injection. Seed: 11, 22, 33.

| Konfigurasi | KNN-only | SGA-KNN |
|---|---:|---:|
| Franchise dimensions | 922 | 699 |
| Identity dimensions | 922 | 287 |
| Franchise chromosome | Semua fitur | `110110011111` |
| Identity chromosome | Semua fitur | `010001100000` |

## Dataset

- [Pokémon TCG All Image Cards](https://www.kaggle.com/datasets/ellimaaac/pokemon-tcg-all-image-cards), snapshot v9.
- [All Yu-Gi-Oh! Cards](https://www.kaggle.com/datasets/faresbbch/all-yu-gi-oh-cards), snapshot v2.

Katalog berisi 35.487 gambar. Sebanyak 35.007 referensi digunakan untuk identity retrieval, sedangkan 480 dikeluarkan untuk open-set evaluation. Data gambar, feature cache, dan foto fisik tidak disertakan di repository. Gunakan dataset sesuai ketentuan masing-masing sumber.

## Hasil pengujian

Final physical-camera test AT-13 (`test_s02`), 20 sampel, menggunakan konfigurasi yang sudah dikunci:

| Skenario | KNN-only | SGA-KNN |
|---|---:|---:|
| Known indexed | 6/7 | 6/7 |
| Uncatalogued Yu-Gi-Oh! | 2/3 | 3/3 |
| Unsupported TCG | 4/5 | 5/5 |
| Non-card | 5/5 | 5/5 |
| **Overall correctness** | **17/20 (85%)** | **19/20 (95%)** |

SGA mengurangi dimensi identity search sebesar 68,9%. Hasil 95% merupakan overall correctness, bukan akurasi exact printing. Pada known indexed, kedua model mendapat 6/7. Sampel fisik terbatas, exact printing belum dievaluasi, dan hasil random search pada beberapa historical benchmark lebih baik daripada SGA. Historical benchmark bukan independent final test.

![Historical benchmark comparison](artifacts/v2_2_sga/figures/sga_historical_benchmark_comparison.png)

## Setup dan penggunaan

Repository ini berisi source code dan bukti eksperimen yang dapat dipelajari. Notebook asli menggunakan Google Drive sebagai penyimpanan dataset dan artifact. Repository ini **bukan deployment standalone** dengan seluruh reference index. Clone saja belum cukup untuk inference penuh.

Untuk membaca kode dan menjalankan isolated SGA tests (CPU, tanpa dataset):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/test_sga.py
```

Untuk demo dengan workspace asli yang sudah memiliki snapshot katalog, feature cache dan artifact yang kompatibel:

1. Buka `TCG_KNN_GA_Colab.ipynb` di Google Colab.
2. Pastikan Google Drive memuat workspace `MyDrive/TCG_KNN_GA/` beserta `project/tcg/` atau `tcg_colab_source.zip`, `raw_cache/`, `artifacts/`, dan file pendukung dari workspace final.
3. Jalankan Bab 1 dengan `MODE = "DEMO_ONLY"` dan `REBUILD = False`. Bab 2 memuat katalog.
4. Pada Bab 10 gunakan `MODEL_VERSION = "v2.2_sga"` dan `RUN_INTERACTIVE_UPLOAD = True` untuk demo foto baru.
5. Bab 9 bersifat read-only secara default (`RUN_FORMAL_EVALUATION = False`). Hasil fisik yang ditampilkan di bab tersebut memerlukan file summary asli di Drive. Jangan menjalankan ulang final test AT-13 atau mengganti locked configuration.

Dependency list ini merupakan daftar kebutuhan, bukan environment lock. Pengujian utama dilakukan di Colab Tesla T4. Folder `tests/` berisi enam isolated SGA tests dari snapshot pengujian sebelumnya yang diperiksa terhadap source final, bukan seluruh 39 unit tests yang tersedia di workspace asli.

## Dokumentasi

- [Metodologi dan perhitungan](docs/03_academic_methodology_and_math.md)
- [Hasil optimasi SGA](docs/11_cardmatch_v2_2_sga_report.md)
- [Validasi foto fisik](docs/12_cardmatch_v2_2_at13_validation_and_protocol_audit.md)
- [Final test AT-13](docs/13_cardmatch_v2_2_at13_final_test_report.md)
- [Penjelasan protected modules](docs/14_annotated_walkthrough_protected_modules.md)
- [Ringkasan pengujian fisik (CSV)](results/physical_evaluation.csv)
- [Recorded SGA trace](artifacts/v2_2_sga/sga_recorded_gen1_trace.md)

## Materi kuliah dan batasan

Metode utama SGA mengacu pada B. Irawan, *Algoritma Genetika Part 1*, Universitas Telkom, 38 slide: alur SGA (15), binary representation (16–17), fitness (18–22), Roulette Wheel (23–27), crossover (28–30), mutation (31–34), dan termination (36). KNN mengacu pada materi Pengenalan Pola berbasis Pembelajaran Mesin. Feature extraction dan OpenCV merupakan teknik pendukung. PDF materi kuliah tidak didistribusikan di sini.

Source v2.2 Phase 12B dipertahankan tanpa perubahan logika. Notebook publik merupakan salinan dengan output eksekusi dan NIM dihapus; arsip asli tetap berada di workspace. Lihat `RELEASE_NOTES.md` untuk batasan reproducibility dan hash bukti.

Pengembangan menggunakan bantuan AI (ChatGPT dan Antigravity). Implementasi dan hasil perlu dipahami serta diverifikasi oleh tim sesuai aturan mata kuliah. Hak atas gambar kartu tetap pada pemiliknya. Repository ini tidak memberikan lisensi atas dataset atau materi pihak ketiga.
