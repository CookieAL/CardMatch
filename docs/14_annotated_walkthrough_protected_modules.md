# CardMatch v2.2 — Panduan Kode Beranotasi untuk Modul Terproteksi Checksum

Dokumen ini menjadi pendamping belajar untuk modul Python aktif di CardMatch v2.2 yang **tidak boleh diubah in-place** karena *checksum* SHA-256-nya dikunci oleh baseline historis v2 (`backups/cardmatch_v2/source_manifest_v2.json`), *cache* fitur katalog (`catalog_v2.py`), atau *eval cache* v2.2 (`eval_cache.py`).

Dengan adanya panduan ini, seluruh *checksum* historis dan *cache* tetap 100% valid, sementara pembaca dan pengembang tetap bisa membaca serta memahami cara kerja setiap operasi penting pada kode aslinya.

---

## Daftar 12 Modul yang Dilindungi Checksum (Utuh Byte-demi-Byte)

1. **10 modul historis v2:** `catalog.py`, `sources.py`, `features.py`, `features_v2.py`, `preprocess.py`, `catalog_v2.py`, `rejection.py`, `pipeline.py`, `model_loader.py`, `ga_v2.py`.
2. **2 modul terverifikasi hash oleh `eval_cache.py`:** `preprocess_v2_1.py`, `synthetic.py`.

Di bawah ini adalah penjelasan fungsi demi fungsi untuk tiga modul terproteksi yang langsung berjalan di *pipeline* aktif CardMatch v2.2: `preprocess_v2_1.py`, `features_v2.py`, dan `rejection.py`.

---

## 1. Card Localization & Homography (`project/tcg/preprocess_v2_1.py`)

Modul ini menangani tahap **image preprocessing** dan **card localization** sebelum gambar masuk ke ekstraksi fitur.

### 1.1 Pengurutan Sudut yang Aman (`order_corners_robust`, baris 82–119)
- **Tujuan:** Mengurutkan 4 titik sudut kontur kartu menjadi urutan tetap searah jarum jam `[TL, TR, BR, BL]` (*top-left*, *top-right*, *bottom-right*, *bottom-left*) agar transformasi perspektif tidak membalik atau memelintir kartu.
- **Mengapa tidak pakai penjumlahan/selisih biasa?** Pada kartu yang miring mendekati $45^\circ$, metode klasik `argmin(x+y)` dan `argmin(x-y)` bisa memilih titik yang sama dua kali.
- **Cara kerjanya:**
  1. Cek keempat titik terpisah minimal 2 piksel (menolak poligon runtuh).
  2. Hitung titik tengah (*centroid*), lalu urutkan berdasarkan sudut `atan2(y - cy, x - cx)` yang di koordinat gambar (`+x` ke kanan, `+y` ke bawah) otomatis berurutan searah jarum jam.
  3. Verifikasi **strict convexity** memakai tanda *cross product* di keempat sudut (semua tanda harus seragam agar segiempat cekung seperti bentuk panah ditolak).
  4. Putar urutan siklik sehingga sudut dengan nilai `x + y` terkecil berada di indeks 0 (`TL`).

### 1.2 Transformasi Perspektif & Koreksi Orientasi (`warp_card_v2_1`, baris 140–158)
- **Tujuan:** Meluruskan foto kartu miring ke ukuran kanonik `160 × 224` piksel tegak.
- **Koreksi orientasi $90^\circ$:** Fungsi menghitung perkiraan lebar (`est_w`) dan tinggi (`est_h`) dari panjang sisi-sisi berlawanan. Jika `est_w > est_h * 1.08`, kartu terdeteksi dalam orientasi *landscape*, sehingga urutan sudut digeser `[TR, BR, BL, TL]` dan `rotated = True` agar otomatis berdiri tegak (*portrait*).
- **Homografi planar:** `cv2.getPerspectiveTransform(rect, dst)` menghitung matriks $3 \times 3$ yang memetakan 4 sudut asal ke empat sudut persegi `160 × 224`, lalu `cv2.warpPerspective` meratakan gambarnya.

### 1.3 Segmentasi Latar & Kartu Menempel Tepi (`_padded_majority_bg_masks`, baris 257–335)
- **Masalah yang dipecahkan:** Jika kartu difoto di dalam *binder* hitam dan satu sisinya menempel tepi foto (kasus Psyduck), detektor tepi biasa gagal membentuk kontur tertutup.
- **Cara kerjanya:**
  1. Ambil strip tepi selebar `3.5%` di sisi atas, bawah, kiri, dan kanan gambar pada ruang warna CIE Lab, lalu cari kelompok sisi terbanyak yang warnanya saling mirip (jarak Lab $\le 30$).
  2. Buat dua *foreground mask*: `lab_fg_padded` (jarak Lab dari warna latar mayoritas + Otsu threshold) dan `dark_bg_fg` (khusus latar gelap dengan luminansi $< 85$ seperti *binder* hitam, menggabungkan kecerahan $L^*$ dan saturasi warna $a^*b^*$).
  3. Tambahkan **padding nol 14 piksel** (`cv2.copyMakeBorder`) di sekeliling mask agar kontur yang menempel pinggir foto tetap tertutup sempurna saat dibaca `cv2.findContours`, lalu koordinatnya dikurangi kembali sebesar `pad`.

### 1.4 Penolakan Sub-Kotak Landscape Internal (`_is_interior_landscape_subbox`, baris 453–558)
- **Masalah yang dipecahkan:** Di dalam kartu Pokémon atau Yu-Gi-Oh! yang difoto tegak, kotak ilustrasi di paruh atas atau kotak teks serangan di paruh bawah sering berbentuk persegi panjang *landscape* dengan rasio hampir sama dengan kartu yang diputar $90^\circ$.
- **Cara membedakan kotak internal vs kartu dalam orientasi *landscape* asli:**
  1. Cek apakah gambar aslinya berbentuk *portrait* (`0.52 <= img_ar <= 0.88`), kandidat berbentuk *landscape*, lebarnya hampir penuh (`x_span >= 0.64`), dan posisinya berada di paruh atas atau paruh bawah.
  2. Periksa sisi berlawanan di luar kotak (di bawah kotak atas, atau di atas kotak bawah). Pada kartu dalam orientasi *landscape* yang diletakkan di atas meja, area luar tersebut cenderung polos. Sebaliknya, pada foto kartu tegak, area luar masih berisi teks, tepi, dan warna kartu lanjutan (`ext_edge_density >= 0.025` atau `ext_grad_high >= 0.16`, dengan `ext_std >= 16.0`).
  3. Jika terdeteksi konten kartu berlanjut di luar kotak, kandidat ditandai `rejected_interior_landscape` sehingga tidak keliru dipotong dan diputar $90^\circ$.

### 1.5 Penilaian Kandidat, Outer Containment, dan Tight-Scan Guard (`_evaluate_candidate`, `_find_card_candidates_v2_1`, `localize_card_v2_1`, baris 616–1031)
- **Skor kandidat (`_evaluate_candidate`):** Menggabungkan 4 metrik terkalibrasi:
  - `0.34 * aspect_score` (seberapa dekat rasio sisi ke `0.701`, standar kartu TCG)
  - `0.28 * rectangularity` (perbandingan luas poligon terhadap luas kontur asli)
  - `0.22 * area_score` (proporsi luas terhadap bingkai foto)
  - `0.16 * edge_support` (persentase sampel sepanjang 4 sisi yang didukung gradien Lab+Gray nyata)
- **Fallback garis dominan (`_dominant_line_quad_proposals`):** Hanya aktif jika kandidat kontur Tier-1 terbaik skornya `< 0.62` dan gambar bukan *tight scan*. Menggunakan `cv2.HoughLinesP` untuk menemukan perpotongan 4 garis tepi terluar (membantu jika satu sudut sedikit tertutup jari).
- **Supresi kontur dalam (baris 810–831):** Jika kandidat luar yang berkualitas tinggi (`rectangularity >= 0.80`, dukungan tepi kuat) melingkupi $\ge 78\%$ area kandidat yang lebih kecil di dalamnya, kandidat dalam ditandai `suppressed_interior`.
- **Tight-Scan Guards (baris 924–964):** Jika foto sudah berasio kartu rapat (`0.64 <= w/h <= 0.742`) dan kandidat hanya berupa bingkai cetak bagian dalam atau sejajar sumbu (`tilt <= 3.5°`), sistem langsung mempertahankan seluruh gambar sebagai `already_cropped` agar bingkai luar kartu tidak ikut terpotong.
- **Fallback jujur:** Jika tidak ada kandidat lolos skor `>= 0.56`, gambar dirapikan ke `160 × 224` dan diberi status `already_cropped` (jika rasionya cocok kartu rapat) atau `fallback_full` (confidence `0.25`).

---

## 2. Ekstraksi 12 Feature Groups & Normalisasi L2 (`project/tcg/features_v2.py`)

Modul ini mengubah gambar kartu kanonik `160 × 224` RGB menjadi **feature vector 922 dimensi** (`float32`) yang tersusun atas **12 feature group** ber-norm L2 sama dengan 1.

### 2.1 Normalisasi L2 & Transformasi Akar Kuadrat Hellinger (`_l2_normalize`, `_root_hist_3ch`, baris 55–85)
- `_root_hist_3ch`: Menghitung histogram probabilitas tiap kanal warna lalu mengambil akar kuadratnya ($\sqrt{p_b}$). Dengan begitu, jarak Euclidean biasa pada vektor hasil transformasi ini menjadi setara dengan **jarak Hellinger**, yang jauh lebih stabil terhadap perubahan cahaya daripada `StandardScaler` pada histogram mentah.
- `_l2_normalize`: Membagi vektor grup dengan panjang Euclidean-nya ($\|\mathbf{v}\|_2$) sehingga $\|\hat{\mathbf{f}}_g\|_2 = 1$ (jika vektor nol, dikembalikan vektor nol dengan aman). Hasilnya, kuadrat jarak Euclidean tiap grup selalu berada di rentang seragam $[0, 4]$.

### 2.2 Deskriptor Struktur, Tekstur, Frekuensi, dan Warna Spasial (baris 88–160)
- **HOG (`_hog_from_precomputed`, baris 88–102):** Gradien Sobel ($G_x, G_y$) dihitung **satu kali saja** untuk seluruh kartu, menghasilkan magnitudo $M = \sqrt{G_x^2 + G_y^2}$ dan orientasi tak bertanda $\theta \in [0, \pi)$ ke dalam 8 bin. Tiap sel grid dinormalisasi L2 lalu dipotong di `0.45` (*L2-Hys clipping*) supaya satu garis tepi yang sangat terang tidak mendominasi seluruh sel.
- **Uniform LBP (`_ulbp_grid`, baris 115–136):** Membandingkan setiap piksel dengan 8 tetangga melingkarnya untuk membentuk kode 8-bit, lalu memetakan 256 pola lewat *lookup table* `_ULBP_LUT` menjadi 10 bin (*9 pola uniform + 1 non-uniform*). Karena hanya memakai perbandingan `>=`, tekstur tetap stabil saat kecerahan berubah monoton.
- **Zero-DC 2D DCT (`_dct_lowfreq`, baris 139–144):** Gambar abu-abu diperkecil ke `32 × 32`, ditransformasikan dengan `cv2.dct`, lalu diambil blok frekuensi rendah $8 \times 8$ (atau $6 \times 6$) **tanpa elemen `[0, 0]` (komponen DC)**. Membuang DC membuat fitur invarian terhadap penambahan kecerahan seragam.
- **Zero-Centered Spatial Lab Chromaticity (`_spatial_chroma_grid`, baris 147–152):** Kanal warna $a^*$ (hijau-merah) dan $b^*$ (biru-kuning) diringkas ke grid $8 \times 8$ lalu dikurangi nilai rata-ratanya masing-masing. Ini mempertahankan posisi relatif warna di ilustrasi sambil mengurangi pergeseran warna lampu ruangan (*white balance cast*).

### 2.3 Pembagian 5 Zona Kartu (`extract_v2_groups`, baris 193–266)
Pada kartu berukuran `160 × 224`:
1. **Border (`border_color_lab`, 64d):** 4 strip tepi setebal 18 piksel (atas/bawah) dan 13 piksel (kiri/kanan), menangkap warna bingkai luar.
2. **Header (`header_hog` 96d, `header_color_lab` 32d):** Baris `y = 0..48` (area nama kartu, HP, atribut, dan bintang level).
3. **Artwork (`artwork_color_lab` 64d, `artwork_color_hsv` 64d, `artwork_dct_lum` 63d, `artwork_spatial_ab` 128d, `artwork_hog` 128d, `artwork_lbp` 40d):** Area ilustrasi `y = 28..132, x = 12..148`.
4. **Text Box (`text_hog` 96d, `text_color_lab` 64d):** Paruh bawah `y = 128..224, x = 8..152`.
5. **Full Layout (`full_layout_edge_dct`, 83d):** Gabungan peta kerapatan tepi $8 \times 6$ (48d) dan DCT penuh $6 \times 6$ tanpa DC (35d).

### 2.4 Konversi Bobot Grup ke Skala Kolom (`group_weights_to_col_scale`, baris 269–284)
- **Alasan matematis:** Mengubah vektor bobot 12 grup $\mathbf{w}$ menjadi faktor skala per kolom $\sqrt{w_g}$ sepanjang 922 dimensi. Saat fitur dikalikan faktor ini ($\tilde{\mathbf{x}} = \mathbf{x} \odot \text{col\_scale}$), perhitungan jarak Euclidean standar otomatis menghasilkan jarak berbobot grup:
  $$\|\tilde{\mathbf{q}} - \tilde{\mathbf{r}}\|_2^2 = \sum_{g=1}^{12} w_g \|\hat{\mathbf{f}}_g(q) - \hat{\mathbf{f}}_g(r)\|_2^2$$
- Untuk grup yang dimatikan SGA ($w_g = 0$), skalanya menjadi `0.0` dan kolom tersebut langsung dilewati oleh `WeightedKNNIndex`.

---

## 3. Stage-2 Identity Distance & Ratio Rejection (`project/tcg/rejection.py`)

Modul ini menyimpan dua fungsi aktif yang masih dipakai pada CardMatch v2.2 untuk **Stage 2 (Identity Rejection)** (sementara Stage 1 sudah digantikan oleh `rejection_v2_1.py`):

### 3.1 Kalibrasi Ambang Identitas (`calibrate_identity_rejection`, baris 124–191)
- **Input:** Hasil jarak validasi untuk kartu yang ada di katalog (`known_diags`, `known_correct`) dan kartu Pokémon/Yu-Gi-Oh! yang sengaja dikeluarkan dari katalog (`unknown_diags`).
- **Cara kerja:** Melakukan *grid search* 2D atas pasangan kandidat `(max_d1, max_ratio_confident)` untuk memaksimalkan keseimbangan antara penerimaan kartu dikenal yang benar (`known_correct_accept`) dan penolakan kartu belum terdaftar (`unk_reject_rate`), dengan penalti bila cakupan penerimaan turun di bawah `target_known_coverage = 0.85`. Ambang ambiguitas diset `max_ratio_ambiguous = min(0.995, best_ratio + 0.05)`.

### 3.2 Keputusan Identitas Tahap 2 (`decide_identity`, baris 243–293)
Memakai jarak terdekat $d_1$ dan rasio terhadap identitas pesaing berbeda terdekat $\rho = d_1 / (d_2 + \varepsilon)$:
1. Jika $d_1 > \text{max\_d1}$: kartu terlalu jauh dari seluruh katalog $\rightarrow$ **`unknown_identity`** (prediksi *franchise* dari Tahap 1 tetap dipertahankan).
2. Jika $d_1 \le \text{max\_d1}$ dan $\rho \le \text{max\_ratio\_confident}$: kandidat pertama jauh lebih dekat daripada pesaingnya $\rightarrow$ **`known_match`**.
3. Jika $\text{max\_ratio\_confident} < \rho \le \text{max\_ratio\_ambiguous}$: ada dua atau lebih kartu yang sangat mirip (misalnya *reprint* identik) $\rightarrow$ **`ambiguous_identity`**.
4. Jika $\rho > \text{max\_ratio\_ambiguous}$: lingkungan tetangga tidak bisa dibedakan dengan aman $\rightarrow$ **`unknown_identity`**.
