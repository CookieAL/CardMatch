# CardMatch v2.2 — Hasil Validasi Kamera Fisik (`val_s01`) dan Audit Protokol AT-13 (Fase 11A)

**Tanggal:** 2026-12-15  
**Locked Configuration yang Dievaluasi (Tidak Diubah):** `artifacts/v2_2_sga/locked_config_v2_2_sga.json`  
- **SHA-256 File Konfigurasi:** `5c0b99c238a20493833a1bfb618b8cacf12981b3ff155181192d75cd77c14daf`  
- **Runtime Pipeline Fingerprint:** `a1066121e47deefbade63612cda75b8023ed6eb8a0e3965906dba07339d5b896`  
- **Metodologi Aktif:** CardMatch v2.2 Classroom SGA 12-bit (`unified_candA_12bit`: Franchise $K = 5$, `699/922d`, 2D `hybrid_margin`; Identity $K = 1$, `287/922d` atau `-68,9%`; `illumination_mode = "none"`; `preprocess_v2_1`; `35.007` kartu terindeks dengan `480` kartu *holdout* Protokol D dikeluarkan).  
- **Kebijakan Fase 11A:** Tidak ada ambang penolakan yang dikalibrasi ulang, tidak ada kromosom yang diubah, tidak ada eksekusi ulang SGA, dan pada fase ini **belum ada inferensi pada `split = "test"`** (`test_s02` hanya diaudit integritasnya; `test_s01` diarsipkan tanpa inferensi sebagai provisional).

---

## 1. Kerangka Tiga Tingkat Granularitas Pengenalan

Agar pencocokan lintas bahasa atau kartu *reprint* tidak pernah diklaim berlebihan sebagai kecocokan cetakan persis (*exact printing*), seluruh evaluasi kamera fisik dipisahkan ke dalam tiga tingkat pengenalan:

| Tingkat | Tugas Pengenalan | Penerapan pada CardMatch v2.2 & Foto Fisik |
|---|---|---|
| **Level 1 — Franchise Recognition** | Mengklasifikasikan *franchise* didukung (`pokemon` vs `yugioh`) serta menolak kartu game lain (*unsupported TCG*) dan foto non-kartu. | Dievaluasi langsung pada **seluruh 20 foto `val_s01`** (`5` Pokémon, `5` Yu-Gi-Oh!, `5` unsupported TCG, `5` non-kartu) dan **seluruh 20 foto `test_s02`**. |
| **Level 2 — Catalog Artwork / Card Identity Recognition** | Menemukan padanan ilustrasi kanonik atau identitas kartu Konami (`yugioh::<passcode>` atau padanan ilustrasi Pokémon bahasa Inggris) di indeks digital `35.007` kartu, terlepas dari perbedaan bahasa cetak (ID / JP / AE) atau *reprint* berilustrasi identik. | Dievaluasi pada `10` kartu terindeks di `val_s01` (`5` padanan ilustrasi Pokémon lintas bahasa + `5` passcode Yu-Gi-Oh!) dan `7` kartu terindeks di `test_s02` (`5` padanan ilustrasi Pokémon + `2` passcode Yu-Gi-Oh!). Dilaporkan terpisah sebagai **(a) Unrejected Raw Retrieval** dan **(b) End-to-End Accepted Recognition**. |
| **Level 3 — Exact-Printing Identification** | Mencocokkan atribut cetakan persis (bahasa, kode set, nomor kolektor, stempel, dan edisi yang sama) ke satu entri cetakan tunggal di katalog. | **`N/A` (`0` kartu memenuhi syarat pada `val_s01` maupun `test_s02`).** Seluruh `10` kartu Pokémon fisik pada `val_s01` dan `test_s02` adalah cetakan Indonesia atau Jepang sementara katalog Kaggle berisi scan bahasa Inggris; Yu-Gi-Oh! di `catalog.csv` memang diindeks pada level passcode/kartu (`identity_level = "card"`), bukan level kode set cetakan. Padanan ilustrasi lintas bahasa **tidak pernah** disebut sebagai *exact-printing match*. |

---

## 2. Hasil Validasi Terjaga (`val_s01`, `n = 20`, Locked Configuration `5c0b99c2`)

**Artefak Validasi (Terverifikasi Utuh Byte-demi-Byte):**
- `artifacts/v2_2_sga/user_photos/user_photo_summary_val.json` (`run_id = 20261215T124942Z_val_8521af1b_5c0b99c2`, SHA-256 `48a33cad480d6762...`)
- `artifacts/v2_2_sga/user_photos/user_photo_predictions_val.csv` (SHA-256 `20c90f6e4bb015a0...`, `20` baris khusus `split = "val"`)

### 2.1 Ringkasan per Tingkat Pengenalan (Validasi Saja — Sampel Kecil `n = 20`)

| Tingkat & Metrik Pengenalan (`val_s01`) | Sampel (`n`) | Locked KNN-Only (`922d/922d`) | **Locked SGA-KNN (`699d/287d`)** |
|---|---:|---:|---:|
| **Level 1 — Franchise Recognition (Raw Pra-Rejection)** | `10` (`5` PKM, `5` YGO) | `100,0%` (10/10) | **`100,0%`** (10/10) |
| **Level 1 — Stage-1 Supported Franchise Diterima** | `10` (`5` PKM, `5` YGO) | `80,0%` (8/10) | **`90,0%`** (9/10: 4/5 PKM, 5/5 YGO) |
| **Level 1 — Unsupported TCG Ditolak (`0%` FAR)** | `5` | `100,0%` (5/5) | **`100,0%`** (5/5) |
| **Level 1 — Real Non-Card Ditolak (`0%` FAR)** | `5` | `100,0%` (5/5) | **`100,0%`** (5/5) |
| **Level 2A — Unrejected Raw Artwork / Card Identity Top-1** | `10` | `100,0%` (10/10) | **`100,0%`** (10/10, `-68,9%` dim) |
| **Level 2A — Unrejected Raw Recall@5 / MRR** | `10` | `100,0% / 1,000` | **`100,0% / 1,000`** |
| **Level 2A — Rata-rata Raw Ratio `d1/d2`** *(lebih kecil = lebih tajam)* | `10` | `0,7890` | **`0,6547`** |
| **Level 2B — Post-Stage-1 Routed Top-1** *(bukan raw)* | `10` | `80,0%` (8/10) | **`90,0%`** (9/10) |
| **Level 2C — End-to-End Accepted Recognition (Semua Terindeks)** | `10` | `50,0%` (5/10) | **`50,0%`** (5/10) |
| ↳ *Yu-Gi-Oh! Card/Passcode Identity Diterima E2E* | `5` | `100,0%` (5/5) | **`100,0%`** (5/5) |
| ↳ *Pokémon Cross-Language Artwork Counterpart Diterima E2E* | `5` | `0,0%` (0/5) | **`0,0%`** (0/5: 2 ambiguitas reprint, 2 jarak foil, 1 S1 foil tanpa bingkai) |
| **Level 2C — Incorrect Accept Rate / Precision Among Accepted** | `10` | `0,0% / 100,0%` | **`0,0% / 100,0%`** |
| **Level 3 — Exact-Printing Identification** | `0` layak | `N/A` *(tidak ada kartu Pokémon exact-printing EN)* | **`N/A`** |
| **Preprocessing — Localization Non-Fallback (Kartu Known)** | `10` | `100,0%` (9 cropped, 1 homography) | **`100,0%`** (9 cropped, 1 homography) |

### 2.2 Jejak Detail Kegagalan per Kartu (`val_s01` Known Cards, Locked SGA-KNN `287d`)

| # | Kartu Fisik (Bahasa / Cetakan) | Padanan Katalog (Level 2) | S1 (`d_win`, `c_rat`, Status) | Raw ID Top-1 (`d1`, `d1/d2`) | Hasil E2E & Penyebab Utama |
|---:|---|---|---|---|---|
| 1 | Gengar ex RR (`MA6 I 092/130`, ID, foil pelangi berat) | `pokemon::30th-celebration/90` | `0,4500`, `0,919` — **Diterima** *(KNN menolak)* | **#1** (`0,6631`, `0,713`) | Ditolak di S2 (`d1 > 0,629`): pergeseran pantulan foil pelangi berat |
| 2 | N's Reshiram (`MA3 I 128/193`, ID, bingkai holo) | `pokemon::ascended-heroes/154` *(reprint `journey-together/116`)* | `0,4688`, `0,870` — **Diterima** | **#1** (`0,3597`, `0,990`) | Ditolak gerbang rasio S2: katalog punya 2 set *reprint* berilustrasi identik (`#2` di `0,3633`, `#3` jauh di `0,6525`) |
| 3 | Greavard (`sv1V 046/078 C`, JP, non-foil) | `pokemon::scarlet-violet/104` *(reprint `paldean-fates/042`)* | `0,4077`, `0,767` — **Diterima** | **#1** (`0,2169`, `0,975`) | Ditolak gerbang rasio S2: katalog punya 2 set *reprint* berilustrasi identik (`#2` di `0,2224`, `#3` jauh di `0,6659`) |
| 4 | Mega Audino ex RR (`MA4 I 099/123`, ID, foil metalik) | `pokemon::ascended-heroes/172` | `0,4554`, `0,899` — **Diterima** | **#1** (`0,7838`, `0,840`) | Ditolak di S2 (`d1 > 0,629`): pantulan foil metalik + silau pelangi penuh |
| 5 | Snorunt AR (`M2a 200/193 AR`, JP, foil tanpa bingkai) | `pokemon::ascended-heroes/227` | `0,4741`, `0,909` — **Ditolak** (`> 0,4723`) | **#1** (`0,6165`, `0,775`) | Ditolak tipis di batas S1 (`+0,0018` melewati `0,4723`, tepat di sekitar kartu *unsupported* Battle Spirits di `0,4731`) |
| 6 | Dinovatus Docus (`LEDE-JP030`, JP OCG) | `yugioh::84631951` | `0,3508`, `0,758` — **Diterima** | **#1** (`0,2940`, `0,362`) | **Benar E2E** |
| 7 | Battlewasp Wind (`ROTA-AE052`, AE) | `yugioh::67441879` | `0,3496`, `0,787` — **Diterima** | **#1** (`0,2636`, `0,466`) | **Benar E2E** |
| 8 | NT8000 - SIRIUS (`ALIN-JP030`, JP OCG) | `yugioh::45488703` | `0,3270`, `0,708` — **Diterima** | **#1** (`0,3188`, `0,437`) | **Benar E2E** |
| 9 | Scrypton (`DBCB-AE054`, AE) | `yugioh::56161953` | `0,3439`, `0,754` — **Diterima** | **#1** (`0,3598`, `0,599`) | **Benar E2E** |
| 10 | Nightwinged Cleric (`BPRO-JP038`, JP OCG) | `yugioh::79519259` | `0,3983`, `0,873` — **Diterima** | **#1** (`0,2827`, `0,356`) | **Benar E2E** |

### 2.3 Batasan Validasi yang Dilaporkan Secara Jujur

1. **Ukuran sampel kecil:** `val_s01` hanya berisi `n = 20` foto (`n = 5` per subkategori), sehingga perubahan 1 gambar sudah menggeser persentase sebesar `10–20 pp`.
2. **Tidak ada kartu *uncatalogued* di validasi (`n = 0`):** Ketiadaan kartu Pokémon/Yu-Gi-Oh! belum terdaftar pada `val_s01` menghalangi pengujian *false acceptance* Tahap 2 secara langsung di kamera fisik. Ini menjadi alasan ilmiah utama mengapa ambang beku `5c0b99c2` **tidak** disetel ulang.
3. **Granularitas lintas bahasa:** Seluruh 5 kartu Pokémon di `val_s01` adalah cetakan Indonesia/Jepang yang dicocokkan ke padanan ilustrasi Inggris (Level 2), bukan *exact printing* (Level 3).
4. **Efek foil berat dan *reprint* identik:** Kilau foil metalik/pelangi (`Gengar ex`, `Mega Audino ex`, `Snorunt AR`) menggeser jarak fitur di atas ambang yang dikalibrasi pada scan non-foil; *reprint* identik (`N's Reshiram`, `Greavard`) secara wajar memicu gerbang ambiguitas rasio (`d1/d2 = 0,975–0,990`).
5. **Selisih Raw Retrieval vs End-to-End Acceptance:** Peringkat mentah mencapai `100,0%` (`10/10`) di kedua model, sementara gerbang *open-set* konservatif menerima `50,0%` (`5/10`) secara *end-to-end* (`100%` presisi di antara yang diterima, `0%` *incorrect accept*, `100%` penolakan negatif). Kedua angka harus selalu dilaporkan berdampingan.

---

## 3. Audit Independensi Sesi, Pengarsipan `test_s01`, dan Kesiapan `test_s02`

1. **Mengapa `test_s01` Diturunkan Menjadi Provisional Tanpa Evaluasi:**
   - Inspeksi visual menunjukkan `val_s01` dan `test_s01` diambil dalam satu batch fisik yang sama (misalnya `test_s01/unsupported/7.19.09 PM (2).jpeg` memperlihatkan kartu `val_s01/unsupported/7.19.09 PM.jpeg` tertumpuk di bawahnya, dan `test_s01/noncard/7.19.07 PM (1).jpeg` memperlihatkan kotak objek `val_s01/noncard/7.19.07 PM.jpeg` di sebelahnya pada rak yang sama). Perbedaan nama string `capture_group` di CSV tidak cukup membuktikan independensi sesi bila pengambilan fotonya masih satu batch.
   - Seluruh `15` foto `test_s01` dibiarkan utuh di `queries/photos/test_s01/` dan diarsipkan tanpa inferensi di `queries/provisional_test_s01_unevaluated_manifest.csv`.
2. **Isolasi 5 Foto Diagnostik Awal (`2026-12-14`):**
   - Dipindahkan ke `queries/photos/development_diagnostics/` dan dicatat di `queries/dev_diagnostic_5_reference.csv`, terpisah dari seluruh manifest `val` dan `test`.
3. **Sesi Pengganti `queries/photos/test_s02/` (`n = 20`, Terverifikasi Ground-Truth & Audit):**
   - **Pemisahan waktu dan alas:** Difoto sekitar 50–56 menit setelah `val_s01` (`8:08–8:15 PM` vs `7:19 PM`) di atas permukaan terang datar yang berbeda (Pokémon Indonesia non-foil + Yu-Gi-Oh! JP OCG + Digimon/CookieRun *unsupported*). *(Catatan transparan: objek `test_s02/noncard` masih diambil dari lingkungan kamar/rak yang sama dengan `val_s01`/`test_s01`, dan seluruh 5 kartu Pokémon di `test_s02` adalah kartu non-foil bertipe Air yang merupakan padanan ilustrasi Level 2, bukan exact printing Inggris Level 3.)*
   - **Komposisi terverifikasi (`n = 20`):**
     - **Known Indexed (`7` di `query_manifest_v2.csv`, seluruhnya `in_identity_catalog = 1`):**
       - `5` Pokémon (Level 2 *artwork counterpart*): `pokemon::white-flare/021` (Oshawott, ID), `pokemon::phantasmal-flames/027` (Piplup, ID), `pokemon::ascended-heroes/041` (Totodile, ID), `pokemon::destined-rivals/045` (Misty's Psyduck, ID), `pokemon::surging-sparks/041` (Feebas, ID).
       - `2` Yu-Gi-Oh! (Level 2 passcode/card): `yugioh::19743887` (VARefar, the Judge of Ball, JP OCG), `yugioh::16433136` (Mikanko Purification Dance, JP OCG, *shattered prism foil*).
     - **Uncatalogued Supported (`3` di `unknown_manifest.csv`, terverifikasi tidak ada di katalog 35.487):** `IMPH-JP014` (`05266584`), `IMPH-JP063` (`18016631`), `IMPH-JP019` (`77823650`).
     - **Unsupported Card Games (`5` di `unsupported_manifest.csv`):** Digimon (`EX13-052`, `EX13-055`, `EX13-053`, `BT20-025`) + CookieRun: Braverse (`BS5-098 U`).
     - **Real Non-Cards (`5` di `noncard_manifest.csv`):** gelas kopi Frieren/Tomoro, model kit mecha Armored Core, figurin Hollow Knight, figurin tokek cetak 3D, dan model mini-brick corgi.
   - **Hasil Audit Tanpa Inferensi (`eval_split = "audit"`, `20261215T132532Z_audit_5b84a5eb_5c0b99c2`):** **PASS** (`passed = True`, `split_integrity_passed = True`, `n_errors = 0`, `n_warnings = 0`, `frozen_config_verified = True` terhadap `5c0b99c2...`, `inference_executed = False`, dan arsip `val_s01` tetap utuh byte-demi-byte).
