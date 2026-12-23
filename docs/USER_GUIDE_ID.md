# Panduan Penggunaan CardMatch v2.2 (Pengguna Baru)

Panduan singkat ini menjelaskan langkah-langkah menjalankan **CardMatch v2.2** di Google Colab dari awal hingga mengunggah foto kartu dan membaca hasil pengenalannya — tanpa perlu mengunduh dataset Kaggle (`5,75 GB`), mengekstrak ulang *cache* fitur, maupun menjalankan ulang optimasi algoritma.

---

## 1. Persyaratan Awal

- **Akun Google** (untuk membuka Google Colab dan mengakses folder runtime di Google Drive).
- **Koneksi internet & peramban modern** (Chrome, Edge, Firefox, atau Safari).
- **Foto kartu uji** dalam format **`.jpg`**, **`.png`**, atau **`.webp`** *(foto `.heic` dari iPhone perlu dikonversi ke `.jpg`/`.png` terlebih dahulu)*.
- **Repositori GitHub proyek:** `https://github.com/CookieAL/CardMatch`
- **Akses paket runtime (`CardMatch_v2_2_Runtime`, ~549 MiB, *Viewer / read-only*):** `https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing`

---

## 2. Menghubungkan Paket Runtime di Google Drive

### Cara Utama (Disarankan — Tanpa Mengurangi Kuota Drive)

1. Buka tautan Google Drive bersama untuk folder **`CardMatch_v2_2_Runtime`**:  
   `https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing`
2. Di halaman Google Drive tersebut, klik dropdown nama folder **`CardMatch_v2_2_Runtime`** di bagian atas (atau klik kanan folder / ikon menu `⋮`), lalu pilih **Organize -> Add shortcut** (*Tambahkan pintasan*) -> **All locations -> My Drive -> Add** *(atau klik langsung ikon **Add shortcut to Drive** di pojok kanan atas)*.
3. Pastikan nama pintasan tetap `CardMatch_v2_2_Runtime` di root **My Drive**.
   - *Catatan:* menambahkan pintasan tidak menyalin file dan memakai **0 MB** kuota Google Drive Anda.

### Cara Alternatif (Jika Pintasan Tidak Tersedia / Diblokir Akun Institusi)

- **Alternatif A (Salin ke Drive Pribadi):** unduh lalu unggah folder `CardMatch_v2_2_Runtime` langsung ke `My Drive` Anda (membutuhkan ruang kosong ~550 MiB).
- **Alternatif B (Tanpa Google Drive):** jika pengelola menyediakan tautan langsung file arsip `CardMatch_v2_2_Runtime.zip`, Anda dapat mengisi variabel `RUNTIME_ARCHIVE_URL` dan mengubah `USE_GOOGLE_DRIVE = False` pada Bagian 1 notebook (atau mengunggah ZIP ke panel Files Colab di `/content/CardMatch_v2_2_Runtime.zip`).

---

## 3. Membuka Notebook di Google Colab

1. Buka repositori `https://github.com/CookieAL/CardMatch` lalu klik tombol **Open in Colab** — atau buka langsung tautan berikut:  
   `https://colab.research.google.com/github/CookieAL/CardMatch/blob/main/TCG_KNN_GA_Colab.ipynb`
2. *(Opsional, disarankan)* Aktifkan akselerator GPU agar pencarian katalog lebih cepat:
   - Klik menu **Runtime -> Change runtime type** -> pilih **T4 GPU** -> klik **Save**.
   - Jika kuota GPU tidak tersedia, mode **CPU** tetap berjalan normal dengan hasil perhitungan identik.

---

## 4. Menjalankan Setup & Memilih Mode Eksekusi

- **Mode yang disarankan:** biarkan pengaturan bawaan **`MODE = "DEMO_ONLY"`** dan **`REBUILD = False`** pada **Bagian 1 (`tcg-03`)**. Mode ini bersifat *read-only* (aman pada folder bersama, tidak mengunduh dataset, dan tidak menimpa hasil eksperimen).
- **Langkah eksekusi cepat (khusus demo interaktif — cukup 2 sel):**
  1. Jalankan sel kode **Bagian 1 (`tcg-03`)** (klik tombol ▶ di kiri sel).
  2. Saat muncul jendela izin Google Drive, klik **Connect to Google Drive** dan pilih akun Google Anda.
  3. Tunggu ~10–15 detik hingga muncul output:
     - `WORKSPACE RUNTIME : /content/drive/MyDrive/CardMatch_v2_2_Runtime` *(atau path folder runtime Anda)*
     - `OPENCV VERSION    : 4.14.0 (OK ...)`
     - `V2 KNN PARITY     : {'device': 'cuda' / 'cpu', 'scipy_parity': 'passed', ...}`
     - `INFERENCE READY   : True`
  4. Langsung gulir ke **Bagian 10 (`tcg-21` — Interactive Card Recognition)** dan jalankan sel tersebut.
- **Atau jalankan seluruh laporan (*Run all*):** klik **Runtime -> Run all** untuk melihat audit dataset, grafik optimasi SGA, *recorded trace* Generasi-1, dan ringkasan evaluasi foto fisik (semuanya *read-only*) sebelum berhenti di bagian unggah foto pada Bagian 10.

---

## 5. Mengunggah Foto Kartu

1. Pada **Bagian 10 (`tcg-21`)**, pastikan pengaturan bawaan:
   - `MODEL_VERSION = "v2.2_sga"`
   - `RUN_INTERACTIVE_UPLOAD = True`
2. Saat sel selesai memuat model terkunci (~10–15 detik pada pemuatan pertama), tombol **Choose Files** akan muncul di bawah sel.
3. Pilih satu atau beberapa file gambar (`.jpg`, `.png`, `.webp`).
4. *(Tips pemotretan)*: letakkan kartu tegak di atas permukaan polos yang kontras, hindari pantulan lampu/silau langsung di permukaan foil, dan pastikan keempat sudut kartu terlihat jelas.
5. *(Opsional — tes tanpa mengunggah foto sendiri)*: ubah `RUN_INTERACTIVE_UPLOAD = False` lalu jalankan ulang `tcg-21` untuk menjalankan demo otomatis menggunakan satu foto simulasi kartu katalog.

---

## 6. Cara Membaca Hasil Pengenalan

Setelah foto diproses (< 1 detik per gambar setelah model dimuat), notebook menampilkan **4 panel gambar** dan **ringkasan teks diagnostik**:

1. **Panel 1 (Input & Lokalisasi):** foto asli dengan kotak deteksi tepi kartu (*hijau* = terpilih, *cyan* = kandidat kedua, *oranye* = kontur dalam yang ditekan, *merah* = sub-kotak internal yang ditolak).
2. **Panel 2 (Citra Kanonik `160 × 224`):** kartu yang telah diluruskan dengan *homography*, lengkap dengan indikator *blur*, *glare*, dan status rotasi $90^\circ$.
3. **Panel 3 (`KNN-Only`, 922 dimensi) & Panel 4 (`SGA-KNN`, 699d / 287d):** perbandingan berdampingan antara KNN penuh tanpa seleksi fitur dan model utama CardMatch v2.2 hasil seleksi SGA 12-bit.

### Arti Status Utama

| Status | Warna Panel | Penjelasan |
|---|---|---|
| **ACCEPTED + `known_match`** | Hijau | *Franchise* diterima (Pokémon / Yu-Gi-Oh!) dan identitas cocok yakin dengan kandidat `#1` pada katalog `35.007` kartu. *Thumbnail* kartu referensi ditampilkan langsung. |
| **ACCEPTED + `ambiguous_identity`** | Oranye | *Franchise* diterima dan kandidat terdekat mirip, tetapi kandidat `#2` hampir sama dekat (sering terjadi pada kartu *reprint* dengan ilustrasi identik). Periksa daftar *Top-5* di teks output. |
| **ACCEPTED + `unknown_identity`** | Kuning | *Franchise* dikenali (Pokémon / Yu-Gi-Oh!), tetapi kartu belum ada di katalog referensi atau terganggu pantulan foil berat. |
| **UNCONFIRMED (`unconfirmed_franchise_candidate`)** | Biru muda | Berada di zona ambang tipis Tahap 1 dan **tidak diterima** (*not accepted*). |
| **REJECTED (`rejected_unsupported_or_noncard`)** | Merah muda | Ditolak pada Tahap 1 sebagai kartu dari game lain (misalnya Digimon, MTG) atau objek non-kartu. |

> **Perhatian tentang angka metrik:** nilai jarak (`d1`, `d_win`), rasio (`d1/d2`, `competing_ratio`), dan fraksi suara $K = 5$ (`vote_frac`) **bukan probabilitas terkalibrasi** (bukan persen keyakinan statistik). Semakin kecil `d1` dan `d1/d2`, semakin dekat dan semakin terpisah kandidat teratas dari pesaingnya.

---

## 7. Masalah Umum & Solusi (*Troubleshooting*)

| Masalah | Penyebab Umum | Solusi |
|---|---|---|
| `FileNotFoundError: Paket runtime CardMatch v2.2 belum ditemukan` | Pintasan `CardMatch_v2_2_Runtime` belum ditambahkan ke `My Drive`, atau berada di dalam subfolder bersarang. | Pindahkan/tambahkan pintasan ke root `My Drive`, atau isi `WORKSPACE_DIR = "/content/drive/MyDrive/<nama_folder_Anda>"` pada sel `tcg-03`. |
| Peringatan versi OpenCV (`!= 4.14.0`) atau error *cache* fitur v2 | Runtime Google Colab memperbarui versi bawaan `opencv-python-headless`. | Jalankan `!pip install -q "opencv-python-headless==4.14.0.*"` lalu klik **Runtime -> Restart session** dan jalankan ulang `tcg-03`. |
| `[SKIP] Gagal membaca '*.heic'` | Format `.heic` bawaan iPhone tidak didukung secara default. | Konversi foto ke `.jpg` atau `.png` terlebih dahulu sebelum diunggah. |
| Kotak lokalisasi (Panel 1) memotong bagian dalam kartu atau meleset | Foto terlalu rapat, latar *binder* gelap, atau jari menutupi sudut kartu. | Pada `tcg-21`, ubah `LOCALIZATION_MODE = "full_image"` (jika foto sudah terpotong rapat) atau aktifkan `COMPARE_LOCALIZATION_MODES = True`, atau isi koordinat 4 sudut di `MANUAL_CORNERS`. |
| Sesi Colab terputus (*disconnected*) / RAM ter-reset | Batas waktu idle Colab. | Cukup jalankan ulang **Bagian 1 (`tcg-03`)** lalu **Bagian 10 (`tcg-21`)**; semua file runtime tetap tersimpan aman di Google Drive. |
| Ingin menyimpan hasil diagnostik gambar yang diunggah | Default tidak menyimpan file apa pun. | Set `PERSIST_UPLOAD_DIAGNOSTICS = True` di `tcg-21`; hasil disimpan di `/content/tcg-work/demo_outputs` (bisa diunduh dari panel Files Colab tanpa menulis ke Drive bersama). |

---

## 8. Estimasi Kebutuhan Sumber Daya

- **Ruang Google Drive:** `0 MB` (jika menggunakan *shortcut*), atau `~550 MiB` (jika membuat salinan pribadi).
- **RAM Colab:** ~2,5–3,5 GB saat memuat katalog dan indeks KNN `35.007` kartu (aman di Colab Free tier ~12,7 GB RAM).
- **Waktu eksekusi:**
  - Setup `tcg-03`: ~10–15 detik.
  - Muat model `tcg-21` pertama kali: ~10–15 detik.
  - Inferensi per foto kartu: ~0,2–0,4 detik (GPU T4) atau ~0,3–0,6 detik (CPU).

---

## 9. Batasan Sistem

- Hanya mengenali **Pokémon TCG** dan **Yu-Gi-Oh! TCG**; permainan kartu lain dan benda non-kartu dirancang untuk ditolak.
- Katalog referensi `99,997%` berbahasa Inggris; kartu berbahasa Indonesia atau Jepang dicocokkan berdasarkan **padanan ilustrasi / *passcode*** (*Level 2*), bukan identifikasi cetakan/bahasa tepat (*Level 3*).
- Pantulan foil holografis berat dan kartu *reprint* dengan ilustrasi identik dapat menghasilkan status `unknown_identity` atau `ambiguous_identity` secara konservatif.
- Koreksi rotasi otomatis mendukung kartu miring $90^\circ$, tetapi kartu terbalik $180^\circ$ perlu diputar tegak terlebih dahulu sebelum diunggah.
