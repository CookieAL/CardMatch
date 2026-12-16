# CardMatch v2.2 — Laporan Uji Akhir Kamera Fisik Independen (AT-13, `test_s02`)

**Tanggal:** 2026-12-15  
**Protokol Evaluasi:** Uji Akhir Satu Kali Jalan pada Model Beku (`eval_split = "test"`, Bab 9 `tcg-19`)  
**Locked Configuration (Tidak Diubah):** `artifacts/v2_2_sga/locked_config_v2_2_sga.json`  
- **SHA-256 File Konfigurasi:** `5c0b99c238a20493833a1bfb618b8cacf12981b3ff155181192d75cd77c14daf` (`frozen_config_verified = True`)
- **Runtime Pipeline Fingerprint:** `a1066121e47deefbade63612cda75b8023ed6eb8a0e3965906dba07339d5b896`
- **Test Run ID:** `20261215T133645Z_test_5b84a5eb_5c0b99c2` (`manifests_fingerprint = 5b84a5eb...`, `n_errors = 0`, `n_warnings = 0`)
- **Dua Model Beku yang Dibandingkan (Kondisi Setara: `illumination_mode = "none"`, `preprocess_v2_1`, indeks `35.007` kartu dengan `480` kartu *holdout* Protokol D dikeluarkan):**
  1. **Locked KNN-Only:** Franchise $K = 5$ (`922d`, bobot seragam, 2D `hybrid_margin`) + Identity $K = 1$ (`922d`, bobot seragam).
  2. **Locked Classroom 12-bit SGA-KNN (`unified_candA_12bit`):** Franchise $K = 5$ (`699d`, `9/12` grup, bit `110110011111`, 2D `hybrid_margin`) + Identity $K = 1$ (`287d`, `3/12` grup, bit `010001100000`, reduksi `-68,9%` dimensi identitas).

---

## 1. Ringkasan Eksekutif dan Penetapan Status AT-13

Seluruh `20` foto dari sesi pemotretan terpisah **`test_s02`** (`capture_group = "test-s02-user-phone-20261215"`) dievaluasi satu kali menggunakan *locked configuration* CardMatch v2.2 (`5c0b99c2`). Tidak ada algoritma, kromosom, ambang penolakan, konfigurasi model, maupun label *ground truth* yang diubah sebelum atau sesudah eksekusi, dan seluruh arsip validasi `val_s01` tetap utuh byte-demi-byte.

### Hasil Utama pada `test_s02` (`N = 20`)
- **Akurasi End-to-End Keseluruhan:** **Classroom 12-bit SGA-KNN meraih `19 / 20 (95,0%)`** dengan **`0 / 20 (0,0%)` *false acceptance*** di Tahap 1 maupun Tahap 2, mengungguli **Locked KNN-Only pada `17 / 20 (85,0%)`** (`1` *Stage-1 false accept* pada kartu Digimon, `1` *Stage-1 false reject* pada kartu Yu-Gi-Oh! belum terdaftar, dan `1` kegagalan lokalisasi bersama pada kartu Yu-Gi-Oh! `[06]`).
- **Kartu Terdaftar di Indeks (`n = 7`):** Kedua model mencatat **`6 / 7 (85,7%)`** pada *Raw Franchise*, *Accepted Franchise*, *Raw Identity Top-1 / Recall@3 / Recall@5 / MRR (`0.8571`)*, *Post-Stage-1 Routed Top-1*, dan *Accepted End-to-End Identification* (`100,0%` presisi di antara yang diterima, `0,0%` *incorrect accept*). Satu-satunya kegagalan pada kedua model (`[06] VARefar, the Judge of Ball`) bersumber dari *upstream card localization* OpenCV yang mengunci sub-kotak internal berluas `11,56%` dan memutarnya $90^\circ$, lalu keduanya dengan aman menolak input rusak itu di Tahap 1 (`0%` salah terima). Pada `6` kartu yang terlokalisasi dengan benar (`5` Pokémon Indonesia non-foil + `1` Yu-Gi-Oh! Jepang *shattered prism foil*), keduanya meraih `6 / 6 (100%)` *end-to-end*, sementara **SGA-KNN (`287d`) mempertajam rata-rata rasio kecocokan `d1/d2` dari `0,7559` menjadi `0,6006` (`0,5084` vs `0,7069` pada Pokémon) dan menurunkan latensi pencarian Tahap 2 sebesar `23,5%` (`2,44 ms` vs `3,19 ms`)**.
- **Open-Set dan Penolakan Negatif (`n = 13`):** Classroom SGA-KNN meraih **`3 / 3 (100,0%)`** pada kartu Yu-Gi-Oh! belum terdaftar (mempertahankan *franchise* + menolak identitas sebagai *unknown*, vs `2 / 3` untuk KNN-Only), **`5 / 5 (100,0%)`** pada kartu game tidak didukung (vs `4 / 5` untuk KNN-Only), serta **`5 / 5 (100,0%)`** pada foto objek non-kartu (seri `5 / 5`).

### Penetapan Jujur Status AT-13 (Eksekusi vs Performa Pengenalan)

| Dimensi AT-13 | Status | Bukti dan Batasan Ruang Lingkup |
|---|---|---|
| **Kelengkapan Protokol & Eksekusi** | **COMPLETED / PASS** | Sesi pengganti `test_s02` (`n = 20`) diverifikasi *ground truth* secara visual sebelum inferensi; `eval_split = "audit"` lulus (`0` error, `0` warning); `eval_split = "test"` berjalan satu kali pada *locked configuration* (`5c0b99c2`, `frozen_config_verified = True`); `val_s01` utuh byte-demi-byte; `5` foto diagnostik 14 Des dan `15` foto provisional `test_s01` dikeluarkan sepenuhnya. |
| **Performa Pengenalan — Level 1 (Franchise & Open-Set Rejection)** | **PASS WITH SCOPE CAVEATS** | SGA-KNN: `9/10 (90,0%)` *Raw & Accepted Franchise* pada kartu didukung (1 meleset karena sub-kotak lokalisasi `[06]`), `10/10 (100,0%)` penolakan negatif (`0%` Stage-1 FAR pada `5` unsupported + `5` non-kartu), melampaui KNN-Only (`8/10` diterima, `9/10` penolakan negatif). Catatan ruang lingkup: `n = 20` kecil, latar ruangan/rak non-kartu masih sama dengan `val_s01`. |
| **Performa Pengenalan — Level 2 (Catalog Artwork / Card Identity)** | **PASS WITH SCOPE CAVEATS** | SGA-KNN: `6/7 (85,7%)` *Known Indexed E2E* (`5/5` Pokémon Indonesia non-foil tipe Air sebagai padanan ilustrasi Level 2, `1/2` passcode Yu-Gi-Oh!; `0%` salah terima) + `3/3 (100,0%)` Yu-Gi-Oh! belum terdaftar. Catatan ruang lingkup: sampel kecil (`n = 7` known, `n = 3` unknown), seluruh Pokémon di `test_s02` adalah non-foil tipe Air tanpa *reprint* (berbeda dari foil berat & *reprint* di `val_s01` yang `0/5` E2E walau `5/5` raw Top-1), dan tidak ada sampel Pokémon belum terdaftar (`n = 0`). |
| **Performa Pengenalan — Level 3 (Exact-Printing Identification)** | **NOT APPLICABLE / NOT EVALUATED (`N/A`)** | `0` kartu memenuhi syarat di `val_s01` maupun `test_s02`. Semua `10` kartu Pokémon fisik adalah cetakan Indonesia/Jepang yang dicocokkan ke padanan ilustrasi Inggris (Level 2), sedangkan katalog Yu-Gi-Oh! diindeks pada level passcode/kartu (`identity_level = "card"`). |

---

## 2. Verifikasi Integritas Artefak dan Pemisahan Split

| Artefak | Split / Peran | Prefiks SHA-256 Terverifikasi | Catatan Integritas |
|---|---|---|---|
| `artifacts/v2_2_sga/locked_config_v2_2_sga.json` | Konfigurasi Model Beku | `5c0b99c238a20493` | Utuh byte-demi-byte selama Fase 11A & 11B. |
| `artifacts/v2_2_sga/user_photos/user_photo_summary_val.json` | Ringkasan `val_s01` Terjaga | `48a33cad480d6762` | Utuh byte-demi-byte (`run_id = 20261215T124942Z_val_8521af1b_5c0b99c2`). |
| `artifacts/v2_2_sga/user_photos/user_photo_predictions_val.csv` | Prediksi `val_s01` Terjaga | `20c90f6e4bb015a0` | Utuh byte-demi-byte (`20` baris khusus `split = "val"`). |
| `artifacts/v2_2_sga/user_photos/user_photo_summary_test.json` | Ringkasan Final `test_s02` | `2a410a8f0a3743f0` | Eksekusi test satu kali (`run_id = 20261215T133645Z_test_5b84a5eb_5c0b99c2`). |
| `artifacts/v2_2_sga/user_photos/user_photo_predictions_test.csv` | Prediksi Final `test_s02` | `c99118c4aa0057db` | Prediksi test satu kali (`20` baris khusus `split = "test"`). |

*Catatan teknis pada `preserved_split_artifacts.val.matches_current_manifests = false`:* Ketika baris `test_s01` diganti menjadi `test_s02`, hash gabungan 4 CSV (`manifests_fingerprint`) berubah dari `8521af1b...` ke `5b84a5eb...`. Pelacak audit menandai bahwa arsip `val` dibuat sebelum pembaruan baris `test`. Seluruh `20` baris `val_s01` sendiri tidak berubah dan sengaja tidak dijalankan ulang agar arsip validasi tetap utuh byte-demi-byte.

---

## 3. Ringkasan Enam Tingkat Performa Pengenalan pada `test_s02` (`N = 20`)

| Tingkat Pengenalan | Pembagi (`test_s02`) | Locked KNN-Only (`922d/922d`) | **Locked Classroom SGA-KNN (`699d/287d`)** | Interpretasi |
|---|---:|---:|---:|---|
| **1. Raw Franchise Classification** *(pra-rejection)* | `10` supported (`7` known + `3` unk) | `90,0%` (`9/10`) | **`90,0%` (`9/10`)** | `5/5` PKM, `4/5` YGO (1 meleset karena sub-kotak lokalisasi `[06]`). Pada known (`n=7`): `85,7%` (`6/7`, Macro-F1 `0,7879`). |
| **2. Accepted Franchise Classification** *(open-set Tahap 1)* | `10` supported / `10` negatif | `80,0%` (`8/10`) supp. / `90,0%` (`9/10`) neg. ditolak | **`90,0%` (`9/10`) supp. / `100,0%` (`10/10`) neg. ditolak** | SGA menghindari *false reject* KNN-Only pada `[10]` (`IMPH-JP019`) sekaligus *false accept* KNN-Only pada `[14]` (`Digimon Thundermon`). |
| **3. Unrejected Raw Catalog Artwork / Card Identity Retrieval** | `7` known terindeks (`5` PKM, `2` YGO) | Top-1 `85,7%` (`6/7`), R@3 `85,7%`, R@5 `85,7%`, MRR `0,8571` *(rata-rata `d1/d2 = 0,7559`)* | **Top-1 `85,7%` (`6/7`), R@3 `85,7%`, R@5 `85,7%`, MRR `0,8571` *(rata-rata `d1/d2 = 0,6006`)*** | Akurasi peringkat identik `6/7` dengan pengurangan `-68,9%` dimensi identitas; SGA mempertajam rasio jarak pesaing sebesar `-0,1553`. |
| **4. Post-Stage-1 Routed Retrieval** *(bukan raw; S1 ditolak dilewati)* | `7` known terindeks | Top-1 `85,7%` (`6/7`), R@5 `85,7%` (`6/7`), S2 jalan `85,7%` | **Top-1 `85,7%` (`6/7`), R@5 `85,7%` (`6/7`), S2 jalan `85,7%`** | Semua kartu known yang lolos Tahap 1 (`6/6`) tepat berada di Peringkat `#1` pada Tahap 2. |
| **5. Accepted End-to-End Identification** | `7` known / `3` unk / `10` neg (`N = 20`) | Known `85,7%` (`6/7`) · Unk `66,7%` (`2/3`) · Neg `90,0%` (`9/10`) · **Total `85,0%` (`17/20`)** | **Known `85,7%` (`6/7`) · Unk `100,0%` (`3/3`) · Neg `100,0%` (`10/10`) · Total `95,0%` (`19/20`)** | **`0,0%` *incorrect acceptance*** pada seluruh `20` foto untuk SGA (`100,0%` presisi di antara yang diterima). |
| **6. Exact-Printing Identification** | `0` layak | **`N/A`** | **`N/A`** | Kartu Pokémon Indonesia hanya padanan ilustrasi Level 2; katalog Yu-Gi-Oh! berbasis passcode (`identity_level = "card"`). |

---

## 4. Hasil per Franchise, per Skenario, dan Processing Latency (`test_s02`)

### 4.1 Kartu Terindeks (`n = 7`) dan Kartu Didukung Belum Terdaftar (`n = 3`)

| Subkelompok (`test_s02`) | `n` | Model | Raw Fr | Acc Fr | Raw T1 / R@3 / R@5 / MRR | Post-S1 T1 | E2E Benar | Wrong Acc (S1 / S2) | False Rej | Unk ID Rej | Rata-rata `d1/d2` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Known Pokémon** *(Level 2 artwork)* | `5` | KNN-Only | `100%` (`5/5`) | `100%` (`5/5`) | `100% / 100% / 100% / 1,000` | `100%` (`5/5`) | `100,0%` (`5/5`) | `0% / 0%` | `0,0%` | — | `0,7069` |
| **Known Pokémon** *(Level 2 artwork)* | `5` | **SGA-12bit** | **`100%` (`5/5`)** | **`100%` (`5/5`)** | **`100% / 100% / 100% / 1,000`** | **`100%` (`5/5`)** | **`100,0%` (`5/5`)** | **`0% / 0%`** | **`0,0%`** | — | **`0,5084`** |
| **Known Yu-Gi-Oh!** *(Level 2 passcode)* | `2` | KNN-Only | `50%` (`1/2`) | `50%` (`1/2`) | `50% / 50% / 50% / 0,500` | `50%` (`1/2`) | `50,0%` (`1/2`) | `0% / 0%` | `50,0%` (`1/2`) | — | `0,8785` |
| **Known Yu-Gi-Oh!** *(Level 2 passcode)* | `2` | **SGA-12bit** | **`50%` (`1/2`)** | **`50%` (`1/2`)** | **`50% / 50% / 50% / 0,500`** | **`50%` (`1/2`)** | **`50,0%` (`1/2`)** | **`0% / 0%`** | **`50,0%` (`1/2`)** | — | **`0,8310`** |
| **Seluruh Known Indexed** | `7` | KNN-Only | `85,7%` (`6/7`) | `85,7%` (`6/7`) | `85,7% / 85,7% / 85,7% / 0,857` | `85,7%` (`6/7`) | `85,7%` (`6/7`) | `0% / 0%` | `14,3%` (`1/7`) | — | `0,7559` |
| **Seluruh Known Indexed** | `7` | **SGA-12bit** | **`85,7%` (`6/7`)** | **`85,7%` (`6/7`)** | **`85,7% / 85,7% / 85,7% / 0,857`** | **`85,7%` (`6/7`)** | **`85,7%` (`6/7`)** | **`0% / 0%`** | **`14,3%` (`1/7`)** | — | **`0,6006`** |
| **Uncatalogued Yu-Gi-Oh!** | `3` | KNN-Only | `100%` (`3/3`) | `66,7%` (`2/3`) | — | — | `66,7%` (`2/3`) | `0% / 0%` | `33,3%` (`1/3`) | `100%` (`3/3`) | `0,9867` |
| **Uncatalogued Yu-Gi-Oh!** | `3` | **SGA-12bit** | **`100%` (`3/3`)** | **`100%` (`3/3`)** | — | — | **`100,0%` (`3/3`)** | **`0% / 0%`** | **`0,0%`** | **`100%` (`3/3`)** | **`0,9796`** |
| **Gabungan Kartu Didukung** | `10` | KNN-Only | `90,0%` (`9/10`) | `80,0%` (`8/10`) | — | — | `80,0%` (`8/10`) | `0% / 0%` | `20,0%` (`2/10`) | — | — |
| **Gabungan Kartu Didukung** | `10` | **SGA-12bit** | **`90,0%` (`9/10`)** | **`90,0%` (`9/10`)** | — | — | **`90,0%` (`9/10`)** | **`0% / 0%`** | **`10,0%` (`1/10`)** | — | — |

*(Catatan: Tidak ada kartu Pokémon belum terdaftar pada `test_s02`; seluruh `3` kartu belum terdaftar adalah kartu Yu-Gi-Oh! JP OCG yang absen dari snapshot katalog `35.487`.)*

### 4.2 Negatif Open-Set (`n = 10`), Status Lokalisasi, dan Latensi Aktual (`test_s02`)

| Skenario (`test_s02`) | `n` | Model | S1 Rej Rate | S1 FAR | S2 FAR | E2E Benar | Lokalisasi (`cropped / homography / fallback`, `rot`) | Mean / Median Latensi Total | Latensi S2 ID (Saat Jalan) |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| **Known Indexed** | `7` | KNN-Only | — | — | `0,0%` | `85,7%` (`6/7`) | `5 / 2 / 0` (`rot = 1`) | `180,0 / 180,3 ms` | `2,97 ms` *(semua `7`)* / `3,47 ms` *(6 jalan)* |
| **Known Indexed** | `7` | **SGA-12bit** | — | — | **`0,0%`** | **`85,7%` (`6/7`)** | `5 / 2 / 0` (`rot = 1`) | `181,6 / 180,9 ms` | **`2,13 ms` *(semua `7`)* / `2,49 ms` *(6 jalan)*** |
| **Uncatalogued Yu-Gi-Oh!** | `3` | KNN-Only | — | — | `0,0%` | `66,7%` (`2/3`) | `2 / 1 / 0` (`rot = 0`) | `173,4 / 176,5 ms` | `2,39 ms` *(2 jalan)* |
| **Uncatalogued Yu-Gi-Oh!** | `3` | **SGA-12bit** | — | — | **`0,0%`** | **`100,0%` (`3/3`)** | `2 / 1 / 0` (`rot = 0`) | `173,3 / 169,2 ms` | **`2,34 ms` *(3 jalan)*** |
| **Unsupported Card Games** | `5` | KNN-Only | `80,0%` (`4/5`) | `20,0%` (`1/5`) | `0,0%` | `80,0%` (`4/5`) | `3 / 2 / 0` (`rot = 0`) | `217,8 / 191,4 ms` | `3,15 ms` *(1 lolos keliru)* |
| **Unsupported Card Games** | `5` | **SGA-12bit** | **`100,0%` (`5/5`)** | **`0,0%`** | **`0,0%`** | **`100,0%` (`5/5`)** | `3 / 2 / 0` (`rot = 0`) | `315,3* / 196,7 ms` | **`0,00 ms` *(0 jalan)*** |
| **Real Non-Card Photos** | `5` | KNN-Only | `100,0%` (`5/5`) | `0,0%` | `0,0%` | `100,0%` (`5/5`) | `0 / 2 / 3` (`rot = 1`) | `169,5 / 174,9 ms` | `0,00 ms` *(0 jalan)* |
| **Real Non-Card Photos** | `5` | **SGA-12bit** | **`100,0%` (`5/5`)** | **`0,0%`** | **`0,0%`** | **`100,0%` (`5/5`)** | `0 / 2 / 3` (`rot = 1`) | `167,0 / 175,4 ms` | **`0,00 ms` *(0 jalan)*** |
| **SELURUH FOTO `test_s02`** | **`20`** | **KNN-Only** | — | **`1/20`** | **`0/20`** | **`85,0%` (`17/20`)** | **`10 / 7 / 3` (`rot = 2`)** | **`185,8 / 178,4 ms`** | **`3,19 ms`** *(n = 9 jalan)* |
| **SELURUH FOTO `test_s02`** | **`20`** | **SGA-12bit** | — | **`0/20`** | **`0/20`** | **`95,0%` (`19/20`)** | **`10 / 7 / 3` (`rot = 2`)** | **`210,1* / 179,6 ms`** | **`2,44 ms`** *(n = 9 jalan, `-23,5%`)* |

*\*Catatan latensi:* Kedua model menjalankan `preprocess_v2_1` yang sama persis. Nilai `mean` SGA yang lebih tinggi (`315,3 ms` pada *unsupported*, `210,1 ms` total) berasal dari satu lonjakan I/O Google Drive FUSE pada foto `[14]` (`ga_preprocess_ms = 640,95 ms` vs `knn_preprocess_ms = 147,18 ms`; KNN juga sempat terkena lonjakan `347,42 ms` pada `[13]`). Median latensi total kedua model hampir sama persis (`179,6 ms` SGA vs `178,4 ms` KNN), di mana sekitar `90%` waktu habis di I/O gambar + lokalisasi OpenCV dan `< 10 ms` pada pencarian KNN (`2,44 ms` vs `3,19 ms` untuk identitas Tahap 2).

---

## 5. Grafik Komparatif dan Kontras Terpisah `val_s01` vs `test_s02`

> **Kebijakan Pemisahan Split:** Skor `val_s01` (`n = 20`) dan `test_s02` (`n = 20`) selalu dilaporkan terpisah dan tidak pernah digabungkan menjadi satu persentase total.

![Perbandingan Terpisah Evaluasi Kamera Fisik CardMatch v2.2: val_s01 vs test_s02](../artifacts/v2_2_sga/user_photos/figures/at13_val_vs_test_comparison.png)

![Uji Akhir Independen CardMatch v2.2 (test_s02): Penajaman Margin Tahap 2 & Rincian Galat](../artifacts/v2_2_sga/user_photos/figures/at13_test_s02_diagnostics.png)

### Perbandingan Karakteristik `val_s01` vs `test_s02` (Konfigurasi Sama `5c0b99c2`)

| Aspek | `val_s01` (`n = 20`, Validasi Terjaga) | `test_s02` (`n = 20`, Uji Akhir Independen) | Penyebab Utama Perbedaan |
|---|---|---|---|
| **Komposisi Pokémon Known** | `5` kartu: `3` foil pelangi/metalik/tanpa bingkai berat + `2` *reprint* multi-set berilustrasi identik (ID/JP) | `5` kartu: seluruhnya non-foil tipe Air tanpa *reprint* di katalog (ID) | Pantulan foil berat & ambiguitas *reprint* (`val_s01`) vs permukaan matte non-foil berilustrasi tunggal (`test_s02`). |
| **Pokémon Known (L2A Raw Top-1 ke L2C E2E)** | KNN `5/5 -> 0/5` · SGA `5/5 -> 0/5` | KNN `5/5 -> 5/5` · **SGA `5/5 -> 5/5`** | Membuktikan pencocokan ilustrasi mentah berhasil di kedua split (`10/10`), sementara penerimaan *open-set* mulus pada kartu non-foil (`5/5`) dan bersikap konservatif pada foil berat / *reprint* ganda (`0/5`). |
| **Yu-Gi-Oh! Known (L2A Raw Top-1 ke L2C E2E)** | KNN `5/5 -> 5/5` · SGA `5/5 -> 5/5` | KNN `1/2 -> 1/2` · **SGA `1/2 -> 1/2`** | `test_s02` berisi `1` kartu foil prism yang berhasil (`Mikanko Purification Dance`, `area = 92%`) dan `1` kegagalan lokalisasi sub-kotak (`VARefar`, `area = 11,6%`). |
| **Uncatalogued Supported (E2E)** | `N/A` (`n = 0`) | KNN `2/3 (66,7%)` · **SGA `3/3 (100,0%)`** | Pengujian fisik pertama untuk kartu belum terdaftar; ruang fitur `699d` SGA mempertahankan *franchise* pada `[10]` saat `922d` KNN-Only keliru menolak. |
| **Penolakan Unsupported TCG (`n = 5`)** | KNN `5/5 (100%)` · SGA `5/5 (100%)` | KNN `4/5 (80,0%)` · **SGA `5/5 (100,0%)`** | SGA menolak Digimon `Thundermon` (`[14]`) di Tahap 1, sedangkan `922d` KNN-Only meloloskannya tipis (`ratio 0,913 <= 0,920`). |
| **Penolakan Real Non-Card (`n = 5`)** | KNN `5/5 (100%)` · SGA `5/5 (100%)` | KNN `5/5 (100%)` · **SGA `5/5 (100%)`** | Konsisten `100%` di kedua split (`0%` FAR). |
| **Total E2E Benar (`n = 20`)** | KNN `15/20 (75,0%)` · SGA `15/20 (75,0%)` | KNN `17/20 (85,0%)` · **SGA `19/20 (95,0%)`** | SGA menyamai KNN di `val_s01` (`+10 pp` S1 franchise recall) dan unggul `+10 pp` (`+2` kartu) di `test_s02` dengan `0%` *false accept* serta `-68,9%` dimensi identitas. |

---

## 6. Prediksi Lengkap per Gambar dan Analisis Kegagalan (`test_s02`, `N = 20`)

| # | Gambar (`photos/test_s02/...`) | Kartu / Objek Fisik & Level | Ground Truth | Lokalisasi (`status`, `area`, `rot`) | KNN-Only (`922d/922d`) S1 / S2 (`d1/d2`) | **SGA-12bit (`699d/287d`) S1 / S2 (`d1/d2`)** | Hasil & Analisis Akar Masalah |
|---:|---|---|---|---|---|---|---|
| 01 | `pokemon/8.08.52 PM.jpeg` | Oshawott (`sv11s I 037/172`, ID, non-foil) — **L2 artwork** | `pokemon::white-flare/021` | `cropped`, `1,00`, `0` | `pokemon` / **#1 Match** (`0,687`) | `pokemon` / **#1 Match** (`0,484`) | **Keduanya Benar E2E** *(rasio SGA `-0,203` lebih tajam)*. |
| 02 | `pokemon/8.08.52 PM (1).jpeg` | Piplup (`MA2 I 027/103`, ID, non-foil) — **L2 artwork** | `pokemon::phantasmal-flames/027` | `cropped`, `1,00`, `0` | `pokemon` / **#1 Match** (`0,694`) | `pokemon` / **#1 Match** (`0,343`) | **Keduanya Benar E2E** *(rasio SGA `-0,351` lebih tajam)*. |
| 03 | `pokemon/8.08.52 PM (2).jpeg` | Totodile (`MA4 I 038/123`, ID, non-foil) — **L2 artwork** | `pokemon::ascended-heroes/041` | `cropped`, `1,00`, `0` | `pokemon` / **#1 Match** (`0,783`) | `pokemon` / **#1 Match** (`0,682`) | **Keduanya Benar E2E**. |
| 04 | `pokemon/8.08.52 PM (3).jpeg` | Misty's Psyduck (`sv10s I 031/138`, ID, non-foil) — **L2 artwork** | `pokemon::destined-rivals/045` | `cropped`, `1,00`, `0` | `pokemon` / **#1 Match** (`0,596`) | `pokemon` / **#1 Match** (`0,393`) | **Keduanya Benar E2E**. |
| 05 | `pokemon/8.09.22 PM.jpeg` | Feebas (`sv8s I 039/182`, ID, non-foil) — **L2 artwork** | `pokemon::surging-sparks/041` | `cropped`, `1,00`, `0` | `pokemon` / **#1 Match** (`0,774`) | `pokemon` / **#1 Match** (`0,640`) | **Keduanya Benar E2E**. |
| 06 | `yugioh/8.15.55 PM.jpeg` | VARefar, the Judge of Ball (JP OCG) — **L2 passcode** | `yugioh::19743887` | **`homography`, `0,116`, `rot=1`** | **S1 Rej** (`raw=pkm`, `mkd=0,683`, `0,990`) | **S1 Rej** (`raw=pkm`, `mkd=0,535`, `0,985`) | **Keduanya Gagal (Sub-Kotak Lokalisasi):** Foto terpotong rapat tetapi menyisakan garis tipis di tepi kanan sehingga lolos dari `already_cropped`. Detektor mengunci kotak teks internal (`11,6%` area) dan memutarnya $90^\circ$ sehingga fitur rusak. Keduanya menolak dengan aman di S1 (`0` salah terima). |
| 07 | `yugioh/8.15.55 PM (1).jpeg` | Mikanko Purification Dance (`DBAD-JP031`, JP, foil prism) — **L2 passcode** | `yugioh::16433136` | `homography`, `0,920`, `0` | `yugioh` / **#1 Match** (`0,768`) | `yugioh` / **#1 Match** (`0,677`) | **Keduanya Benar E2E** *(berhasil walau foil prism karena lokalisasi akurat `92,0%` area)*. |
| 08 | `yugioh/8.15.54 PM (2).jpeg` | `IMPH-JP014` Salamangreat (`05266584`, JP, belum terdaftar) | `yugioh` / Unknown | `cropped`, `1,00`, `0` | `yugioh` / **Unk ID** (`d1=0,514>0,479`) | `yugioh` / **Unk ID** (`d1=0,773>0,629`) | **Keduanya Benar E2E** *(franchise dipertahankan, identitas absen ditolak)*. |
| 09 | `yugioh/8.15.54 PM (3).jpeg` | `IMPH-JP063` Chaos Barian's Change (`18016631`, JP, belum terdaftar) | `yugioh` / Unknown | `cropped`, `1,00`, `0` | `yugioh` / **Unk ID** (`d1=0,537>0,479`) | `yugioh` / **Unk ID** (`d1=0,684>0,629`) | **Keduanya Benar E2E** *(franchise dipertahankan, identitas absen ditolak)*. |
| 10 | `yugioh/8.15.55 PM (2).jpeg` | `IMPH-JP019` Atlantis Sea Serpent (`77823650`, JP, belum terdaftar) | `yugioh` / Unknown | `homography`, `0,918`, `0` | **S1 False Rej** (`mkd=0,611>0,605`, `rat=0,879`) | **`yugioh` / Unk ID** (`mkd=0,392`, `d1=0,911>0,629`) | **SGA Benar / KNN Gagal (Batas Shift S1):** Jarak KNN `922d` melewati batas shift Yu-Gi-Oh! sebesar `+0,006`; SGA `699d` menjaga margin lega (`0,392 <= 0,587`, `ratio 0,783 <= 0,890`) dan menolak ID di Tahap 2. |
| 11 | `unsupported/8.15.53 PM (2).jpeg` | Digimon TCG (`EX13-052` Gladimon) — **L1 neg** | Unsupported | `cropped`, `1,00`, `0` | **S1 Ditolak** (`mkd=0,668`, `rat=0,995`) | **S1 Ditolak** (`mkd=0,470`, `rat=0,992`) | **Keduanya Benar E2E**. |
| 12 | `unsupported/8.15.53 PM (3).jpeg` | Digimon TCG (`EX13-055` Raptordramon) — **L1 neg** | Unsupported | `homography`, `0,852`, `0` | **S1 Ditolak** (`mkd=0,651`, `rat=0,976`) | **S1 Ditolak** (`mkd=0,466`, `rat=0,981`) | **Keduanya Benar E2E**. |
| 13 | `unsupported/8.15.53 PM (4).jpeg` | CookieRun: Braverse (`BS5-098 U` Centipede Cookie) — **L1 neg** | Unsupported | `cropped`, `1,00`, `0` | **S1 Ditolak** (`mkd=0,578`, `rat=0,906`) | **S1 Ditolak** (`mkd=0,460`, `rat=0,963`) | **Keduanya Benar E2E**. |
| 14 | `unsupported/8.15.54 PM.jpeg` | Digimon TCG (`EX13-053` Thundermon) — **L1 neg** | Unsupported | `homography`, `0,823`, `0` | **S1 False Accept (`pokemon`)** (`mkd=0,627<=0,660`, `rat=0,913<=0,920`) ke S2 Unk (`d1=0,589`) | **S1 Ditolak** (`mkd=0,485>0,472`, `rat=0,950>0,930`) | **SGA Benar / KNN Gagal (S1 False Accept):** Bingkai abu terang + karakter biru + angka `4000` di kanan atas mirip kartu Pokémon era SV di ruang `922d` (masih tertahan di S2, sehingga S2 FAR = `0%`); SGA `699d` menolaknya tuntas di Tahap 1. |
| 15 | `unsupported/8.15.54 PM (1).jpeg` | Digimon TCG (`BT20-025` Wingdramon) — **L1 neg** | Unsupported | `cropped`, `1,00`, `0` | **S1 Ditolak** (`mkd=0,626`, `rat=0,927`) | **S1 Ditolak** (`mkd=0,490`, `rat=0,905`) | **Keduanya Benar E2E**. |
| 16 | `noncard/8.15.52 PM.jpeg` | Gelas kopi Frieren / Tomoro bertumpuk — **L1 neg** | Non-Card | `homography`, `0,222`, `rot=1` | **S1 Ditolak** (`mkd=0,662`) | **S1 Ditolak** (`mkd=0,563`) | **Keduanya Benar E2E**. |
| 17 | `noncard/8.15.52 PM (1).jpeg` | Model kit plastik mecha Armored Core — **L1 neg** | Non-Card | `fallback_full`, `1,00`, `0` | **S1 Ditolak** (`mkd=0,701`) | **S1 Ditolak** (`mkd=0,575`) | **Keduanya Benar E2E**. |
| 18 | `noncard/8.15.52 PM (2).jpeg` | Figurin chibi Hollow Knight — **L1 neg** | Non-Card | `homography`, `0,079`, `0` | **S1 Ditolak** (`unconfirmed`, `mkd=0,717`) | **S1 Ditolak** (`unconfirmed`, `mkd=0,648`) | **Keduanya Benar E2E** *(tier borderline non-terima)*. |
| 19 | `noncard/8.15.53 PM.jpeg` | Figurin tokek hijau cetak 3D — **L1 neg** | Non-Card | `fallback_full`, `1,00`, `0` | **S1 Ditolak** (`mkd=0,714`) | **S1 Ditolak** (`unconfirmed`, `mkd=0,535`) | **Keduanya Benar E2E** *(tier borderline non-terima)*. |
| 20 | `noncard/8.15.53 PM (1).jpeg` | Model mini-brick anjing corgi — **L1 neg** | Non-Card | `fallback_full`, `1,00`, `0` | **S1 Ditolak** (`mkd=0,677`) | **S1 Ditolak** (`mkd=0,523`) | **Keduanya Benar E2E**. |

---

## 7. Batasan Ruang Lingkup dan Ancaman Validitas (*Threats to Validity*)

Agar kesimpulan akademik tetap proporsional dengan apa yang benar-benar diukur, tujuh batasan berikut wajib menyertai setiap kutipan hasil AT-13:

1. **Ukuran sampel kecil (`n = 20` validasi, `n = 20` test):** Satu foto mewakili `5,0 pp` dari total split, `14,3 pp` dari kartu known (`n = 7`), `33,3 pp` dari Yu-Gi-Oh! belum terdaftar (`n = 3`), dan `50,0 pp` dari Yu-Gi-Oh! known (`n = 2`). Angka persentase ini merupakan bukti uji generalisasi kamera fisik skala kecil, bukan estimasi populasi berpresisi tinggi.
2. **Komposisi Pokémon non-foil tipe Air di `test_s02`:** Seluruh `5` kartu Pokémon di `test_s02` adalah kartu non-foil tipe Air dengan ilustrasi tunggal di katalog (`Oshawott`, `Piplup`, `Totodile`, `Misty's Psyduck`, `Feebas`). Hasil `5/5 (100%)` di sini berbeda jauh dari `val_s01` (`0/5` E2E meski `5/5` raw Top-1) karena `val_s01` menguji foil pelangi/metalik berat dan *reprint* multi-set. Hasil `test_s02` **tidak** mengklaim masalah foil holografis berat atau pemisahan *reprint* identik sudah terpecahkan.
3. **Tidak ada sampel Pokémon belum terdaftar (`n = 0`):** Ketiga kartu belum terdaftar di `test_s02` semuanya adalah Yu-Gi-Oh! JP OCG (`IMPH-JP014`, `IMPH-JP063`, `IMPH-JP019`), sehingga penolakan *unknown identity* Tahap 2 belum diuji langsung pada kartu Pokémon fisik yang belum terdaftar.
4. **Tidak ada sampel *uncatalogued* pada validasi fisik (`n = 0` di `val_s01`):** Ketiadaan sampel ini membuat penyetelan ulang ambang Tahap 2 pada kamera fisik tidak dapat divalidasi secara aman, sehingga ambang beku `5c0b99c2` dipertahankan apa adanya.
5. **Granularitas Level 2 vs Level 3 (`Level 3 = N/A`):** Seluruh `10` kartu Pokémon fisik lintas `val_s01` dan `test_s02` adalah cetakan Indonesia/Jepang yang dicocokkan ke padanan ilustrasi Inggris (Level 2), dan Yu-Gi-Oh! diindeks pada level passcode (`identity_level = "card"`). Identifikasi *exact printing* (bahasa, stempel set, edisi, nomor kolektor) belum dievaluasi.
6. **Kemiripan lingkungan untuk foto non-kartu:** Walaupun kartu di `test_s02` difoto dalam sesi terpisah (~50–56 menit setelah `val_s01`) di atas alas datar terang yang berbeda, seluruh foto `test_s02/noncard` masih diambil di ruangan/rak yang sama dengan ponsel yang sama. Generalisasi lintas perangkat kamera, luar ruangan, sudut miring ekstrem, dan meja ramai belum diuji.
7. **Celah lokalisasi pada foto terpotong sangat rapat (`[06]`):** Meskipun `100%` kartu didukung terhindar dari `fallback_full`, kasus `[06]` (`VARefar`) memperlihatkan celah pada `preprocess_v2_1`: garis tipis di tepi foto membuat gambar lolos dari `already_cropped` lalu mengunci kotak teks internal (`11,6%` area, `rot = 1`). Penambahan *area ratio check* pada kondisi foto rapat dapat menjadi perbaikan di luar rilis terkunci v2.2.
