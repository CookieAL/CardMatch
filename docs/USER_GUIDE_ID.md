# CardMatch v2.2 — User Guide (Bahasa Indonesia)

Panduan singkat ini menjelaskan cara menjalankan **CardMatch v2.2** di Google Colab dari awal sampai mengunggah foto kartu dan membaca hasilnya. Pengguna tidak perlu mengunduh dataset Kaggle mentah (`5,75 GB`), membangun ulang *feature cache*, maupun menjalankan ulang optimasi SGA.

---

## 1. Prerequisites

- **Akun Google** untuk membuka Google Colab dan mengakses folder runtime di Google Drive.
- **Koneksi internet dan peramban modern** (Chrome, Edge, Firefox, atau Safari).
- **Foto kartu statis** dalam format **`.jpg`**, **`.png`**, atau **`.webp`** *(foto `.heic` dari iPhone perlu dikonversi terlebih dahulu, dan dukungan umum untuk animated GIF tidak diklaim)*.
- **GitHub Repository:** `https://github.com/CookieAL/CardMatch`
- **Shared Runtime Folder (`CardMatch_v2_2_Runtime`, ~549 MiB, *Viewer / read-only*):** `https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing`

---

## 2. Connecting the Runtime Package in Google Drive

### Recommended Setup: Google Drive Shortcut (0 MB Quota)

1. Buka tautan Google Drive bersama untuk folder **`CardMatch_v2_2_Runtime`**:  
   `https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing`
2. Di halaman Google Drive tersebut, klik dropdown nama folder **`CardMatch_v2_2_Runtime`** di bagian atas (atau klik kanan folder / ikon menu `⋮`), lalu pilih **Organize -> Add shortcut** (*Tambahkan shortcut*) -> **All locations -> My Drive -> Add** *(atau klik langsung ikon **Add shortcut to Drive** di pojok kanan atas)*.
3. Pastikan nama shortcut tetap `CardMatch_v2_2_Runtime` di root **My Drive**.
   - *Catatan:* menambahkan shortcut tidak menyalin file dan memakai **0 MB** kuota Google Drive Anda.

### Alternative Setup

- **Fallback A (Salinan Drive Pribadi):** jika akun Google Workspace membatasi shortcut folder bersama, unduh lalu unggah folder `CardMatch_v2_2_Runtime` langsung ke `My Drive` Anda (~550 MiB).
- **Fallback B (Tanpa Google Drive):** jika Anda memiliki file arsip `CardMatch_v2_2_Runtime.zip`, unggah ke panel Files Colab di `/content/CardMatch_v2_2_Runtime.zip` (atau isi `RUNTIME_ARCHIVE_URL`) lalu atur `USE_GOOGLE_DRIVE = False` pada Bagian 1 notebook.

---

## 3. Opening the Notebook in Google Colab

1. Buka repositori `https://github.com/CookieAL/CardMatch` lalu klik tombol **Open in Colab**, atau buka langsung tautan berikut:  
   `https://colab.research.google.com/github/CookieAL/CardMatch/blob/main/TCG_KNN_GA_Colab.ipynb`
2. *(Opsional, disarankan)* Aktifkan GPU agar pencarian katalog lebih cepat:
   - Klik **Runtime -> Change runtime type** -> pilih **T4 GPU** -> klik **Save**.
   - Jika kuota GPU tidak tersedia, mode **CPU** tetap berjalan normal dengan hasil perhitungan identik terhadap SciPy `cdist`.

---

## 4. Environment Setup and Execution Mode

- **Mode yang disarankan:** biarkan pengaturan bawaan **`MODE = "DEMO_ONLY"`** dan **`REBUILD = False`** pada **Bagian 1 (`tcg-03`)**. Mode ini menjalankan kebijakan *read-only* pada level aplikasi sehingga tidak menulis ke folder Google Drive bersama, tidak mengunduh dataset mentah, dan tidak menimpa hasil eksperimen.
- **Demo cepat (2 sel saja):**
  1. Jalankan sel kode **Bagian 1 (`tcg-03`)**.
  2. Saat jendela izin Google Drive muncul, klik **Connect to Google Drive** lalu pilih akun Google Anda.
  3. Tunggu ~10–15 detik sampai muncul ringkasan verifikasi:
     - `ACTIVE MODE       : DEMO_ONLY`
     - `WRITE POLICY      : READ-ONLY (no writes to runtime workspace)`
     - `RUNTIME WORKSPACE : /content/drive/MyDrive/CardMatch_v2_2_Runtime`
     - `DEMO OUTPUTS DIR  : /content/tcg-work/demo_outputs (local Colab storage, writable)`
     - `OPENCV VERSION    : 4.14.0 (OK ...)`
     - `V2 KNN PARITY     : {'device': 'cuda' / 'cpu', 'scipy_parity': 'passed', ...}`
     - `INFERENCE READY   : True`
  4. Langsung gulir ke **Bagian 10 (`tcg-21` — Interactive Card Recognition)** dan jalankan sel tersebut.
- **Menjalankan seluruh laporan (*Run all*):** klik **Runtime -> Run all** untuk melihat audit dataset, grafik optimasi SGA, *recorded trace* Generasi-1, dan ringkasan evaluasi foto fisik dalam mode *read-only* sebelum sampai ke unggah foto pada Bagian 10.

---

## 5. Uploading Card Photos

1. Pada **Bagian 10 (`tcg-21`)**, pastikan pengaturan bawaan:
   - `MODEL_VERSION = "v2.2_sga"`
   - `RUN_INTERACTIVE_UPLOAD = True`
2. Setelah model terkunci selesai dimuat (~10–15 detik pada pemuatan pertama), tombol **Choose Files** akan muncul di bawah sel.
3. Pilih satu atau beberapa file gambar statis (`.jpg`, `.png`, atau `.webp`).
4. *(Tips pemotretan)*: letakkan kartu tegak di atas permukaan polos yang kontras, hindari pantulan lampu langsung di permukaan foil, dan pastikan keempat sudut kartu terlihat jelas.
5. *(Opsional — tes tanpa mengunggah foto sendiri)*: ubah `RUN_INTERACTIVE_UPLOAD = False` lalu jalankan ulang `tcg-21` untuk menjalankan demo otomatis menggunakan satu foto simulasi kartu katalog.

---

## 6. Interpreting Recognition Results

Setelah foto diproses (< 1 detik per gambar setelah model dimuat), notebook menampilkan **4 panel visual** dan **ringkasan teks diagnostik**:

1. **Panel 1 (Input dan Lokalisasi):** foto asli beserta kotak deteksi tepi kartu (*hijau* = terpilih, *cyan* = kandidat kedua, *oranye* = kontur dalam yang ditekan, *merah* = sub-kotak internal yang ditolak).
2. **Panel 2 (Citra Kanonik `160 × 224`):** kartu yang sudah diluruskan dengan *homography*, lengkap dengan indikator *blur*, *glare*, dan status rotasi $90^\circ$.
3. **Panel 3 (`KNN-Only (v2.2)`, 922 dimensi) dan Panel 4 (`SGA-KNN (v2.2)`, 699d / 287d):** perbandingan berdampingan antara KNN penuh tanpa seleksi fitur dan model utama CardMatch v2.2 hasil seleksi SGA 12-bit.

### Main Output Statuses

| Status | Warna Panel | Penjelasan |
|---|---|---|
| **ACCEPTED + `known_match`** | Hijau | *Franchise* diterima (Pokémon atau Yu-Gi-Oh!) dan identitas kartu memenuhi ambang penerimaan Tahap 2 pada katalog `35.007` kartu. *Thumbnail* referensi ditampilkan langsung. |
| **ACCEPTED + `ambiguous_identity`** | Oranye | *Franchise* diterima dan kandidat terdekat mirip, tetapi kandidat `#2` terlalu dekat (umum pada kartu *reprint* dengan ilustrasi identik). Periksa daftar *Top-5* di teks output. |
| **ACCEPTED + `unknown_identity`** | Kuning | *Franchise* diterima (Pokémon atau Yu-Gi-Oh!), tetapi sistem belum dapat menerima identitas katalog secara yakin (`ID: UNKNOWN / NOT ACCEPTED`). Status ini tidak selalu berarti kartu absen dari katalog karena bisa juga disebabkan pantulan foil berat, lokalisasi kurang tepat, atau cetakan *alternative artwork* yang belum terwakili di indeks. |
| **UNCONFIRMED (`unconfirmed_franchise_candidate`)** | Biru muda | Berada di sekitar ambang penerimaan Tahap 1 dan **tidak diterima** (*not accepted*). |
| **REJECTED (`rejected_unsupported_or_noncard`)** | Merah muda | Ditolak pada Tahap 1 sebagai kartu dari *franchise* lain (misalnya Digimon, MTG) atau objek non-kartu. |

> **Catatan tentang metrik:** nilai jarak (`d1`, `d_win`), rasio (`d1/d2`, `competing_ratio`), dan fraksi suara $K = 5$ (`vote_frac`) **bukan probabilitas terkalibrasi**. Nilai `d1` dan `d1/d2` yang lebih kecil menunjukkan kandidat teratas lebih dekat dan lebih terpisah dari pesaingnya.

---

## 7. Common Errors and Troubleshooting

| Masalah | Penyebab Umum | Solusi |
|---|---|---|
| `FileNotFoundError: Paket runtime CardMatch v2.2 belum ditemukan` | Shortcut `CardMatch_v2_2_Runtime` belum ditambahkan ke `My Drive`, atau berada di dalam subfolder lain. | Tambahkan shortcut ke root `My Drive`, atau isi `WORKSPACE_DIR = "/content/drive/MyDrive/<nama_folder_Anda>"` pada sel `tcg-03`. |
| Peringatan versi OpenCV (`!= 4.14.0`) atau error *feature cache* v2 | Runtime Google Colab memperbarui versi bawaan `opencv-python-headless`. | Jalankan `!pip install -q "opencv-python-headless==4.14.0.*"` lalu klik **Runtime -> Restart session** dan jalankan ulang `tcg-03`. |
| `[SKIP] Gagal membaca '*.heic'` | Format `.heic` bawaan iPhone tidak didukung secara default. | Konversi foto ke `.jpg` atau `.png` terlebih dahulu sebelum diunggah. |
| Kotak lokalisasi (Panel 1) memotong bagian dalam kartu atau meleset | Foto terlalu rapat, latar *binder* gelap, atau jari menutupi sudut kartu. | Pada `tcg-21`, ubah `LOCALIZATION_MODE = "full_image"` (jika foto sudah terpotong rapat), aktifkan `COMPARE_LOCALIZATION_MODES = True`, atau isi koordinat 4 sudut di `MANUAL_CORNERS`. |
| Sesi Colab terputus (*disconnected*) atau RAM ter-reset | Batas waktu idle Colab. | Jalankan ulang **Bagian 1 (`tcg-03`)** lalu **Bagian 10 (`tcg-21`)** karena seluruh file runtime tetap tersimpan aman di Google Drive. |
| Ingin menyimpan hasil diagnostik gambar yang diunggah | Default tidak menyimpan file keluaran. | Atur `PERSIST_UPLOAD_DIAGNOSTICS = True` pada `tcg-21`. Hasil disimpan di penyimpanan lokal Colab (`/content/tcg-work/demo_outputs`) dan tidak menulis ke Google Drive bersama. |

---

## 8. Expected Resource Requirements

- **Ruang Google Drive:** `0 MB` (jika menggunakan shortcut), atau `~550 MiB` (jika membuat salinan pribadi).
- **RAM Colab:** ~2,5–3,5 GB saat memuat katalog dan indeks KNN `35.007` kartu (aman di Colab Free tier ~12,7 GB RAM).
- **Waktu eksekusi:**
  - Setup `tcg-03`: ~10–15 detik.
  - Pemuatan model `tcg-21` pertama kali: ~10–15 detik.
  - Inferensi per foto kartu: ~0,2–0,4 detik (GPU T4) atau ~0,3–0,6 detik (CPU).

---

## 9. System Limitations

- Sistem hanya mengenali **Pokémon TCG** dan **Yu-Gi-Oh! TCG**. Permainan kartu lain dan benda non-kartu dirancang untuk ditolak pada Tahap 1.
- Katalog referensi `99,997%` berbahasa Inggris. Kartu berbahasa Indonesia atau Jepang dicocokkan berdasarkan **padanan ilustrasi atau *passcode*** (*Level 2*), bukan identifikasi cetakan atau bahasa tepat (*Level 3*).
- **Alternative artwork pada passcode Yu-Gi-Oh! yang sama:** setiap *passcode* pada katalog Yu-Gi-Oh! (`14.147` kartu) hanya memiliki `1` gambar referensi (`identity_level = "card"`, misalnya `Blue-Eyes White Dragon` pada `yugioh::89631139`). Cetakan dengan ilustrasi berbeda pada *passcode* yang sama dapat menghasilkan `unknown_identity` di Tahap 2 sambil tetap mempertahankan *franchise* Yu-Gi-Oh! tanpa salah terima.
- Pantulan foil holografis berat dan kartu *reprint* dengan ilustrasi identik dapat memicu status `unknown_identity` atau `ambiguous_identity` secara konservatif.
- Koreksi rotasi otomatis mendukung kartu miring $90^\circ$, sedangkan kartu terbalik $180^\circ$ perlu diputar tegak terlebih dahulu sebelum diunggah. Format yang didukung secara resmi adalah gambar statis `.jpg`, `.png`, dan `.webp` (dukungan umum untuk *animated GIF* tidak diklaim).
