# CardMatch — Metodologi Akademik, Landasan Matematis, Contoh Perhitungan, dan Referensi Terverifikasi

**Identitas Proyek:**
- **Judul Terdaftar:** Identifikasi Kartu Pokémon dan Yu-Gi-Oh! dari Foto Menggunakan KNN dengan Optimasi Algoritma Genetika
- **Nama Sistem:** CardMatch (Rilis Utama: **CardMatch v2.2 — Classroom-Aligned SGA**)
- **Topik Terdaftar:** A. Pembelajaran Mesin untuk Pengenalan Pola
- **Anggota Kelompok:** Muhamad Ramadhan Al Bukhori (`[NIM tidak dipublikasikan]`), Nabiel Faikhar Ahsan (`[NIM tidak dipublikasikan]`)
- **Mata Kuliah:** Kecerdasan Buatan (`ACK3BAA3` pada LMS aktif; catatan verifikasi administratif: slide pengantar mencantumkan `ACK3BAB3`), Kelas `BS1TK-48-REG-07`, 3 SKS
- **Dosen Pengampu:** Dr. Budhi Irawan, S.Si., M.T.
- **Program Studi:** S1 Teknik Komputer, Fakultas Teknik Elektro, Universitas Telkom (Tahun Akademik 2026/2027)

---

## 1. Perumusan Masalah dan Arsitektur Dua Tahap

CardMatch dirancang untuk mengenali kartu **Pokémon TCG** dan **Yu-Gi-Oh! TCG** dari gambar scan digital maupun foto kamera fisik. Dua algoritma utama yang menjadi inti sistem adalah **K-Nearest Neighbors (KNN)** untuk klasifikasi serta pencarian identitas kartu, dan **Simple Genetic Algorithm (SGA)** biner yang diselaraskan langsung dengan materi kuliah Universitas Telkom (`project/tcg/sga.py`) untuk memilih kombinasi *feature group*.

Proses pengolahan gambar dengan OpenCV (`preprocess_v2_1.py`) dan ekstraksi 12 *feature group* visual klasik (`features_v2.py`, total 922 dimensi, `illumination_mode = "none"`) berperan sebagai tahap pendukung sebelum data masuk ke KNN. Tidak ada CNN, neural network, transformer, OCR, maupun SIFT/ORB di dalam *pipeline* utama.

Secara arsitektur, CardMatch memecah pengenalan menjadi dua tugas terpisah yang saling melengkapi:

1. **Tahap 1 — Franchise Classification (*Identity-Disjoint Open-Set*):**
   Diberikan sebuah foto input $I$, sistem memutuskan apakah gambar tersebut benar-benar kartu TCG yang didukung, lalu memprediksi *franchise*-nya $y_{\text{fr}} \in \{\text{pokemon}, \text{yugioh}\}$, atau menolaknya sebagai `rejected_unsupported_or_noncard` / `rejected_unusable_image`. Evaluasi menggunakan partisi **identity-disjoint**: kartu pada *test set* (beserta seluruh *reprint* dengan nama kartu sama atau klaster `dHash` mirip) tidak pernah muncul di *reference set* *franchise*.
2. **Tahap 2 — Individual Card Identification (*Reference Retrieval*):**
   Jika Tahap 1 menerima *franchise* kartu tersebut, sistem mencari identitas katalog spesifik $y_{\text{id}} \in \mathcal{C}$ dari katalog referensi berukuran `35.007` kartu (`480` kartu sengaja dikeluarkan sebagai *holdout* untuk menguji kasus kartu belum terdaftar). Sistem menampilkan peringkat *Top-K* kandidat terdekat, atau melaporkan `unknown_identity` (sambil tetap mempertahankan hasil *franchise*) maupun `ambiguous_identity` jika bukti visualnya terlalu mirip dengan kandidat lain.

---

## 2. Landasan Matematis

### 2.1 Card Localization dan Planar Homography (OpenCV)

Foto kartu dari kamera ponsel biasanya miring, terputar, memiliki margin meja, atau terkena latar belakang yang ramai. Sebelum *feature extraction*, gambar kartu melalui tahap *card localization* untuk menemukan empat sudut luar kartu dan meluruskannya ke ukuran kanonik $W \times H = 160 \times 224$ piksel.

Misalkan $\mathbf{p}_i = (x_i, y_i)^\top$, $i \in \{1, 2, 3, 4\}$, adalah empat sudut terurut $(\text{TL}, \text{TR}, \text{BR}, \text{BL})$ dari kontur segiempat kartu yang terdeteksi (menggunakan Canny edge detection [Canny, 1986], ekstraksi kontur border-following [Suzuki & Abe, 1985], aproksimasi poligon Douglas-Peucker, serta segmentasi *foreground* berbasis warna Lab dan batas tepi). Sementara itu, $\mathbf{q}_i = (u_i, v_i)^\top$ adalah empat sudut persegi panjang tegak kanonik $(0, 0), (W-1, 0), (W-1, H-1), (0, H-1)$.

Transformasi projektif (*planar homography*) $\mathbf{H} \in \mathbb{R}^{3 \times 3}$ memetakan setiap sudut foto input ke sudut kanonik melalui hubungan:
$$\begin{bmatrix} s u_i \\ s v_i \\ s \end{bmatrix} = \mathbf{H} \begin{bmatrix} x_i \\ y_i \\ 1 \end{bmatrix}, \quad i = 1, 2, 3, 4$$

Dengan menetapkan $h_{33} = 1$, keempat pasangan titik membentuk sistem persamaan linear 8 derajat kebebasan (*8-DOF*) yang diselesaikan secara eksak oleh `cv2.getPerspectiveTransform`, lalu diterapkan ke seluruh piksel dengan `cv2.warpPerspective`. Hasilnya menghilangkan distorsi perspektif, rotasi bidang, perbedaan skala, dan gangguan latar meja dalam satu langkah. Jika kartu terdeteksi dalam posisi tidur (*landscape*), orientasinya otomatis diputar $90^\circ$ ke posisi tegak (*portrait*).

### 2.2 Ablasi Normalisasi Iluminasi dan Mode Terpilih (`illumination_mode = "none"`)

Untuk menguji apakah normalisasi pencahayaan di level piksel membantu menstabilkan foto kamera, kami membandingkan beberapa skema praproses pada citra kanonik $160 \times 224$:
- **CLAHE pada kanal $L^*$ (CIE $L^*a^*b^*$)** [Zuiderveld, 1994] dengan *clip limit* $\beta = 1{,}8$ dan grid $4 \times 4$.
- **Clamped Gray-World White Balance**, yang menskalakan tiap kanal $c \in \{R, G, B\}$ dengan faktor $g_c = \operatorname{clip}(\bar{\mu} / \mu_c, 0{,}78, 1{,}28)$.
- Kombinasi keduanya (`wb_clahe`, `gray_world_clahe`) serta `glare_softclip`.

Hasil ablasi validasi pada Pilot 2 dan investigasi CardMatch v2.1 menunjukkan bahwa **`illumination_mode = "none"` konsisten menyamai atau mengungguli semua mode normalisasi pencahayaan**. Penyebabnya adalah ketahanan terhadap perubahan cahaya sudah tertanam di dalam deskriptor fitur itu sendiri (DCT tanpa komponen DC, kromatisitas $a^*b^*$ berpusat nol, HOG, dan uniform LBP), sedangkan CLAHE justru sedikit mengikis kontras bingkai kartu. Karena itu, *pipeline* terkunci CardMatch v2.2 memakai `illumination_mode = "none"` di seluruh tahap (katalog, optimasi SGA, evaluasi formal, dan demo).

### 2.3 Ekstraksi Fitur Visual Multi-Cue Berbasis Zona (12 Feature Groups, 922 Dimensi)

Pendekatan lama (*legacy baseline*) hanya memakai histogram HSV $4 \times 4$ (256 dimensi) dengan `StandardScaler`. Cara ini gagal saat terkena foto nyata karena sangat sensitif terhadap pergeseran warna pencahayaan dan mengalami pembesaran varians (*variance explosion*) pada bin histogram yang jarang muncul.

CardMatch v2 memecah gambar kartu $160 \times 224$ menjadi **12 *feature group* semantik** $\mathbf{f}_1(I), \dots, \mathbf{f}_{12}(I)$ berdasarkan zona tata letak kartu (*border*, *header*, *artwork*, *text box*, dan *full layout*) serta jenis informasi visual (*color*, *gradient/HOG*, *texture/LBP*, *frequency/DCT*):

| # | Nama Feature Group | Zona Kartu | Deskriptor (*Cue*) | Dimensi | Karakteristik Utama |
|---:|---|---|---|---:|---|
| 1 | `border_color_lab` | Bingkai luar | Root-Lab Histogram | 64 | Membedakan bingkai kuning/abu Pokémon vs bingkai gelap Yu-Gi-Oh! |
| 2 | `header_hog` | Judul atas | HOG | 96 | Menangkap geometri teks judul, HP, ikon atribut, dan bintang level |
| 3 | `header_color_lab` | Judul atas | Root-Lab Histogram | 32 | Menangkap warna bilah judul dan jenis kartu (Monster/Spell/Trap) |
| 4 | `artwork_color_lab` | Area ilustrasi | Root-Lab Histogram | 64 | Distribusi warna global ilustrasi di ruang CIE Lab |
| 5 | `artwork_color_hsv` | Area ilustrasi | Root-HSV Histogram | 64 | Distribusi *hue*, saturasi, dan kecerahan ilustrasi |
| 6 | `artwork_dct_lum` | Area ilustrasi | Zero-DC 2D DCT | 63 | Pola struktur pencahayaan frekuensi rendah tanpa komponen DC |
| 7 | `artwork_spatial_ab` | Area ilustrasi | Zero-Centered Spatial $a^*b^*$ | 128 | Peta spasial $8 \times 8$ posisi warna ilustrasi, bebas *color cast* global |
| 8 | `artwork_hog` | Area ilustrasi | HOG | 128 | Arah garis dan siluet objek utama pada ilustrasi |
| 9 | `artwork_lbp` | Area ilustrasi | Uniform $\text{LBP}_{8,1}^{riu2}$ | 40 | Pola tekstur mikro lokal yang invarian terhadap perubahan kontras monoton |
| 10 | `text_hog` | Kotak teks bawah | HOG | 96 | Struktur baris teks serangan Pokémon vs kotak berbingkai Yu-Gi-Oh! |
| 11 | `text_color_lab` | Kotak teks bawah | Root-Lab Histogram | 64 | Warna dasar kotak deskripsi dan bingkai teks bawah |
| 12 | `full_layout_edge_dct` | Seluruh kartu | Edge Density + 2D DCT | 83 | Ringkasan tata letak tepi dan struktur global keseluruhan kartu |

Ringkasan rumus tiap jenis deskriptor:
- **Root-Normalized Color Histogram (Geometri Hellinger):** Untuk histogram probabilitas $\mathbf{p} = (p_1, \dots, p_B)$ dengan $\sum_b p_b = 1$, transformasi akar kuadrat $\tilde{p}_b = \sqrt{p_b}$ memetakan jarak Hellinger [Cha, 2007] langsung ke jarak Euclidean biasa:
  $$d_{\text{Hellinger}}(\mathbf{p}, \mathbf{q}) = \frac{1}{\sqrt{2}} \left\| \sqrt{\mathbf{p}} - \sqrt{\mathbf{q}} \right\|_2$$
  Cara ini menghindari ketidakstabilan `StandardScaler` pada bin yang nilainya mendekati nol.
- **Histogram of Oriented Gradients (HOG)** [Dalal & Triggs, 2005]: Magnitudo gradien $M = \sqrt{G_x^2 + G_y^2}$ dan arah tak bertanda $\theta = \operatorname{atan2}(G_y, G_x) \bmod \pi$ dikelompokkan ke 8 bin orientasi per sel dengan pemotongan lokal *L2-Hys*. Deskriptor ini kuat terhadap perubahan kecerahan karena hanya bergantung pada perubahan intensitas relatif.
- **Rotation-Invariant Uniform Local Binary Patterns ($\text{LBP}_{8,1}^{riu2}$)** [Ojala et al., 2002]: Untuk piksel pusat $(x_c, y_c)$ dan 8 piksel tetangganya $g_0, \dots, g_7$:
  $$\text{LBP}_{8,1}(x_c, y_c) = \sum_{p=0}^{7} \mathbb{I}(g_p \ge g_c) \, 2^p$$
  Pola seragam ($\le 2$ transisi bit melingkar) dipetakan ke 9 bin struktur ditambah 1 bin non-seragam. Karena hanya membandingkan apakah tetangga lebih terang atau lebih gelap dari pusat, LBP tahan terhadap perubahan kontras monoton.
- **Zero-DC 2D Discrete Cosine Transform (DCT):** Koefisien frekuensi rendah $C(u, v)$ untuk $u, v < 8$ diambil tanpa komponen rata-rata $C(0, 0)$ (63 nilai). Menghapus $C(0, 0)$ membuat fitur tahan terhadap pergeseran kecerahan aditif.
- **Zero-Centered Spatial Lab Chromaticity:** Kanal warna $a^*$ dan $b^*$ diringkas ke grid $8 \times 8$ lalu dikurangi nilai rata-ratanya $(a^* - \bar{a}^*)$ dan $(b^* - \bar{b}^*)$ (128 nilai). Fitur ini merekam *di mana* warna berada pada ilustrasi sekaligus mengurangi efek *white balance* lampu ruangan.

Setiap *feature group* dinormalisasi L2 secara terpisah sehingga $\|\hat{\mathbf{f}}_g\|_2 = 1$. Normalisasi per grup ini penting secara matematis karena memastikan kuadrat jarak Euclidean tiap grup selalu berada pada rentang seragam $[0, 4]$, tidak peduli apakah grup tersebut punya 32 dimensi atau 128 dimensi:
$$d_g^2(q, r) = \left\|\hat{\mathbf{f}}_g(q) - \hat{\mathbf{f}}_g(r)\right\|_2^2 = 2\left(1 - \langle \hat{\mathbf{f}}_g(q), \hat{\mathbf{f}}_g(r) \rangle\right) \in [0, 4]$$

### 2.4 Dari KNN Konvensional ke Group-Weighted KNN di CardMatch

Agar mudah dipelajari saat presentasi kuliah, pahami dulu alur **KNN konvensional** sebelum melihat ekstensi CardMatch.

#### A. Alur KNN Konvensional [Cover & Hart, 1967]
1. **Representasi Feature Vector:** Setiap gambar diubah menjadi vektor angka $\mathbf{x} = (x_1, x_2, \dots, x_D) \in \mathbb{R}^D$.
2. **Perhitungan Euclidean Distance:** Saat ada gambar baru (*query*) $\mathbf{q}$, KNN menghitung jaraknya ke setiap data referensi $\mathbf{r}$ di *training set* / katalog:
   $$d(\mathbf{q}, \mathbf{r}) = \sqrt{\sum_{i=1}^{D} (q_i - r_i)^2}$$
3. **Pengurutan Tetangga (*Sorting Neighbors*):** Semua data referensi diurutkan dari jarak paling kecil (paling mirip) ke paling besar.
4. **Pemilihan Nilai $K$:** Sistem mengambil $K$ data referensi teratas sebagai himpunan tetangga terdekat $\mathcal{N}_K(\mathbf{q})$.
5. **Majority Voting & Keputusan Klasifikasi:** Pada KNN standar, setiap tetangga mendapat 1 suara sama rata. Kelas dengan suara terbanyak menjadi prediksi akhir.

#### B. Ekstensi KNN pada CardMatch v2.2
Pada kasus kartu TCG dengan 12 *feature group* dan skenario *open-set*, KNN standar diperluas menjadi lima komponen yang tetap sederhana dan eksak:

1. **Normalized & Group-Weighted Euclidean Distance:**
   Setiap *feature group* $g \in \{1, \dots, 12\}$ diberi bobot non-negatif $w_g \ge 0$ dengan $\sum_{g=1}^{12} w_g = 1$ (hasil dekode kromosom biner SGA):
   $$D_{\mathbf{w}}(q, r) = \sqrt{ \sum_{g=1}^{12} w_g \, \left\|\hat{\mathbf{f}}_g(q) - \hat{\mathbf{f}}_g(r)\right\|_2^2 }$$
   Dengan menskalakan vektor fitur menjadi $\tilde{\mathbf{x}} = \bigoplus_{g=1}^{12} \sqrt{w_g}\, \hat{\mathbf{f}}_g(x)$, jarak berbobot grup ini ekuivalen 100% dengan Euclidean distance biasa: $D_{\mathbf{w}}(q, r) = \|\tilde{\mathbf{q}} - \tilde{\mathbf{r}}\|_2$. Grup dengan $w_g = 0$ langsung dibuang dari matriks indeks sehingga menghemat memori dan mempercepat pencarian.

2. **Distance-Weighted Voting** [Dudani, 1976]:
   Tetangga yang jaraknya lebih dekat diberi bobot suara lebih besar, yaitu berbanding terbalik dengan jaraknya $1 / (D_{\mathbf{w}}(q, r) + \varepsilon)$ (dengan $\varepsilon = 10^{-6}$ agar tidak terjadi pembagian dengan nol).

3. **Class-Balanced Voting:**
   Karena jumlah kartu Pokémon (`13.863`) lebih banyak daripada Yu-Gi-Oh! (`9.195`) pada *reference set* *franchise*, setiap suara dikalikan faktor keseimbangan kelas invers-frekuensi $c(y)$ agar kelas mayoritas tidak mendominasi voting secara tidak adil. Skor akhir tiap kelas *franchise* $y$ adalah:
   $$S(y \mid q) = \sum_{r \in \mathcal{N}_k(q),\, y_r = y} \frac{c(y)}{D_{\mathbf{w}}(q, r) + \varepsilon}, \qquad \hat{y} = \arg\max_{y} S(y \mid q)$$
   Jika terjadi skor seri, *tie-breaking* bersifat deterministik dengan memilih label paling awal secara alfabetis.

4. **Franchise Classification dengan $K = 5$ (`699` dimensi pada SGA 12-bit):**
   Pemilihan $K = 5$ pada Tahap 1 membuat *distance-weighted voting*, *class balancing*, tingkat kesepakatan tetangga (*vote confidence*), dan *competing ratio* antar-franchise benar-benar bekerja.
   *(Catatan arsip historis: pada baseline lama CardMatch v2, Franchise sempat memakai $K=1$ sehingga voting dan class balancing tidak aktif. Mulai v2.1 dan pada metodologi utama v2.2, Franchise ditetapkan pada $K=5$.)*

5. **Individual Card Identification dengan $K = 1$ / Top-$K$ (`287` dimensi pada SGA 12-bit):**
   Karena katalog referensi berisi 1 scan digital per ID kanonik (`35.007` kartu), identifikasi kartu individual memakai $K = 1$ dengan pemeringkatan *Top-K* yang sudah dideduplikasi per identitas kanonik. Pencarian diarahkan (*franchise routing* `franchise_first`) hanya ke kartu dalam *franchise* yang lolos Tahap 1, sehingga ruang pencarian berkurang sekitar setengahnya.

### 2.5 Mekanisme Open-Set Rejection dan Ambiguity Gating [Scheirer et al., 2013; Lowe, 2004]

KNN konvensional selalu memaksa setiap input masuk ke salah satu kelas yang ada (*closed-set*). Di dunia nyata, pengguna bisa memotret kartu game lain (seperti Magic: The Gathering atau Digimon), memotret benda bukan kartu, atau memotret kartu Pokémon/Yu-Gi-Oh! edisi baru yang belum ada di katalog.

Untuk menangani hal itu, CardMatch v2.2 menerapkan tiga gerbang *rejection* yang seluruh ambangnya (*threshold*) dikalibrasi murni pada *validation set*. Perlu dicatat bahwa nilai jarak, rasio, dan fraksi voting di sini **bukan** probabilitas terkalibrasi, melainkan skor jarak geometris di *feature space*.

1. **Stage 0 — Quality Gate (`preprocess.py`):**
   Menolak gambar kosong/seragam (`brightness_std < 5` dan `blur < 2`) atau gambar beresolusi terlalu kecil (`< 48` piksel) sebagai `rejected_unusable_image`.

2. **Stage 1 — Franchise 2D Manifold & Competing-Ratio Gate pada $K = 5$ (`rejection_v2_1.py`, `mode = "hybrid_margin"`):**
   Dari tetangga terdekat di masing-masing *franchise*, sistem menghitung rata-rata jarak $K=5$ ke *franchise* pemenang $d_{\text{win}}(q)$, rata-rata jarak $K=5$ ke *franchise* pesaing $d_{\text{run}}(q)$, rasio pesaing (*competing ratio*) $\gamma(q) = d_{\text{win}}(q) / (d_{\text{run}}(q) + \varepsilon)$, dan kesepakatan voting $\text{conf}(q) = S(\hat{y} \mid q) / \sum_y S(y \mid q)$:
   - **Tier 1 (`core_supported`):** Diterima jika $d_{\text{win}}(q) \le \tau_{\text{core}}(\hat{y})$ dan $\text{conf}(q) \ge 0{,}60$.
   - **Tier 2 (`margin_verified_shift`):** Diterima untuk foto dengan pergeseran pencahayaan/kamera jika $d_{\text{win}}(q) \le \tau_{\text{shift}}(\hat{y})$, $\gamma(q) \le \tau_{\gamma}(\hat{y})$, dan $\text{conf}(q) \ge 0{,}80$. Syarat rasio $\gamma$ ini memisahkan kartu Pokémon/Yu-Gi-Oh! yang sedikit bergeser dari kartu game lain (seperti MTG yang jaraknya hampir sama jauhnya ke kedua *franchise*, $\gamma \approx 0{,}90\text{--}1{,}02$).
   - **Tier Diagnostik Non-Terima (`unconfirmed_franchise_candidate`, `accepted = False`):** Jika berada di luar Tier 1 dan 2 tetapi masih dalam batas ambang tipis (`d_win <= tau_border`, $\gamma \le 0{,}89$, $\text{conf} \ge 0{,}80$), sistem **tidak** menerima secara resmi dan melewati identifikasi resmi Tahap 2, tetapi tetap menampilkan indikasi diagnostik agar tidak keliru melabeli kartu bergeser parah sebagai pasti *unsupported*.
   - **Penolakan Definitif (`rejected_unsupported_or_noncard`):** Selain kondisi di atas, input ditolak sebagai kartu tidak didukung atau bukan kartu.
   *(Catatan arsip historis: CardMatch v2 sebelumnya memakai satu ambang jarak 1D pada $K=1$; v2.1 dan v2.2 menggantinya dengan gerbang 2D `hybrid_margin` pada $K=5$.)*

3. **Stage 2 — Identity Distance & Ratio Ambiguity Gate pada $K = 1$ (`rejection.py`):**
   Misalkan $d_1 = D_{\mathbf{w}}(q, r_{(1)})$ adalah jarak ke kartu katalog terdekat dan $d_2$ adalah jarak ke **identitas pesaing berbeda** yang paling dekat. Rasio jarak bergaya Lowe dihitung sebagai $\rho = d_1 / (d_2 + \varepsilon)$:
   - Jika $d_1 > \tau_{\text{id}}$: laporkan `unknown_identity`, sambil **tetap mempertahankan** hasil *franchise* dari Tahap 1.
   - Jika $d_1 \le \tau_{\text{id}}$ dan $\rho \le \tau_{\text{ratio,conf}}$: terima sebagai `known_match`.
   - Jika $\tau_{\text{ratio,conf}} < \rho \le \tau_{\text{ratio,ambig}}$: laporkan `ambiguous_identity` dan tampilkan kandidat *Top-K* (sering muncul pada kartu *reprint* berilustrasi identik).
   - Selain itu ($\rho > \tau_{\text{ratio,ambig}}$): laporkan `unknown_identity` karena tetangga terlalu padat/tidak bisa dibedakan.

### 2.6 Metodologi Optimasi Utama — Simple Genetic Algorithm (SGA) Sesuai Kuliah TEL-U

Mengapa *feature selection* dibutuhkan? Eksperimen Pilot 2D membuktikan bahwa 12 *feature group* punya peran yang saling bertolak belakang antara Tahap 1 dan Tahap 2:
- Untuk **Franchise Classification**, ciri bingkai dan tata letak kotak teks (`border_color_lab`, `text_hog`, `header_color_lab`) sangat kuat, sedangkan beberapa fitur ilustrasi bisa menambah *noise* saat kartu belum pernah terlihat sebelumnya.
- Untuk **Identity Retrieval**, warna bingkai justru tidak membedakan kartu dalam *franchise* yang sama (misalnya sesama kartu Pokémon berbingkai kuning), sementara struktur judul dan pola ilustrasi (`header_hog`, `artwork_dct_lum`, `artwork_spatial_ab`) jauh lebih menentukan. Selain itu, membuang grup yang tidak perlu langsung memangkas jumlah dimensi dan mempercepat pencarian KNN.

Sesuai materi kuliah Kecerdasan Buatan Universitas Telkom (`references/12_Optimasi_AG_part1_2025-TELU.pdf`, `13_Optimasi_AG_case 1_2025-TELU.pdf`, `13_Optimasi_AG_case 2_2025-TELU.pdf`, `14_Optimasi_part3_2025-TELU.pdf`; [Mitchell, 1999; Suyanto, 2008]), **CardMatch v2.2** mengimplementasikan **Simple Genetic Algorithm (SGA)** murni di `project/tcg/sga.py`:

1. **Representasi Kromosom Biner (Dua Kandidat yang Diuji pada Validasi):**
   - **Kandidat A — Seleksi Biner 12-Bit (*terpilih sebagai model utama `unified_candA_12bit`*):** Analogi langsung dari *Studi Kasus 2* (Knapsack biner `'0'/'1'`). Setiap bit $b_g \in \{0, 1\}$ menentukan apakah *feature group* ke-$g$ aktif (`1`) atau dimatikan (`0`). Bobot KNN hasil dekode dibagi rata ke seluruh grup yang aktif:
     $$\mathbf{b} = (b_1, b_2, \dots, b_{12}) \in \{0, 1\}^{12}, \qquad w_g = \begin{cases} \dfrac{b_g}{\sum_{j=1}^{12} b_j}, & \text{jika } \sum_{j=1}^{12} b_j > 0 \\ \text{tidak valid (fitness } 0\text{)}, & \text{jika } \sum_{j=1}^{12} b_j = 0 \end{cases}$$
   - **Kandidat B — Pembobotan Biner 48-Bit (`12 × 4` bit):** Analogi langsung dari *Studi Kasus 1* (bilangan bulat 4-bit pada rentang $[0, 15]$). Dua belas segmen 4-bit $\mathbf{s}_g = (b_{4g-3}, b_{4g-2}, b_{4g-1}, b_{4g}) \in \{0, 1\}^4$ didekode menjadi bilangan bulat $q_g = 8b_{4g-3} + 4b_{4g-2} + 2b_{4g-1} + b_{4g} \in \{0, \dots, 15\}$, lalu dinormalisasi:
     $$w_g = \frac{q_g}{\sum_{j=1}^{12} q_j}, \qquad \sum_{g=1}^{12} w_g = 1 \quad \left(\text{tidak valid, fitness } 0 \text{ jika } \sum_{j=1}^{12} q_j = 0\right)$$
     Semua operator genetika tetap bekerja pada string biner 48-bit; $w_g$ hanya nilai fenotipe hasil dekode yang diteruskan ke KNN.

2. **Inisialisasi Populasi Awal:**
   Sebanyak $N = 24$ kromosom biner dibangkitkan secara acak seragam dari $\{0, 1\}^L$ menggunakan `random seed` tetap `(11, 22, 33)` agar hasil 100% dapat direproduksi.

3. **Fungsi Fitness Non-Negatif (TEL-U Sesi 1 Slide 27–32):**
   Setiap kromosom dievaluasi murni pada *validation set* berdasarkan metrik performa $M_{\text{val}} \in [0, 1]$ dan penalti proporsi dimensi aktif $\lambda \cdot \text{frac\_dims}(\mathbf{c})$ ($\lambda = 0{,}01$, $\text{frac\_dims} = D_{\text{aktif}} / 922$):
   - **Mode `inverse_error` (Tahap 1 Franchise, mengikuti Sesi 1 Slide 31):**
     Meminimalkan galat validasi ditambah biaya dimensi $h(\mathbf{c}) = \max\big(0,\, (1 - M_{\text{val}}(\mathbf{c})) + \lambda \cdot \text{frac\_dims}(\mathbf{c})\big)$ lalu mengubahnya menjadi nilai *fitness* positif melalui rumus invers:
     $$f(\mathbf{c}) = \begin{cases} \dfrac{1}{h(\mathbf{c}) + \varepsilon}, & \text{jika } \mathbf{c} \text{ valid } (\sum q_j > 0) \\ 0, & \text{jika } \mathbf{c} \text{ bernilai nol semua (tidak valid)} \end{cases}$$
     dengan $\varepsilon = 0{,}05$ dan $M_{\text{val}} = 0{,}40 \cdot \text{MacroF1}_{\text{unseen}} + 0{,}60 \cdot \text{AUROC}_{\text{2D-openset}}$.
   - **Mode `direct_nonnegative` (Tahap 2 Identity, mengikuti Sesi 1 Slide 29):**
     $$f(\mathbf{c}) = \begin{cases} \max\big(0,\; M_{\text{val}}(\mathbf{c}) - \lambda \cdot \text{frac\_dims}(\mathbf{c})\big), & \text{jika } \mathbf{c} \text{ valid} \\ 0, & \text{jika } \mathbf{c} \text{ nol semua} \end{cases}$$
     dengan $M_{\text{val}} = 0{,}55 \cdot (0{,}6\,\text{Top1}_{\text{mod}} + 0{,}4\,\text{MRR}_{\text{mod}}) + 0{,}45 \cdot (0{,}6\,\text{Top1}_{\text{hard}} + 0{,}4\,\text{MRR}_{\text{hard}})$.

4. **Operator SGA Murni (Tanpa Operator GA Lanjutan):**
   - **Roulette Wheel Selection (Slide 33–38):** Probabilitas terpilih tiap kromosom adalah $P_i = f_i / \sum_{j=1}^{N} f_j$ dan probabilitas kumulatifnya $C_i = \sum_{j=1}^{i} P_j$. Lakukan Roulette Wheel Selection sebanyak $N = 24$ kali dengan bilangan acak $r_t \sim U[0, 1)$, lalu pasangkan hasilnya secara berurutan menjadi $N/2 = 12$ pasang *parent*. Kromosom tidak valid ($f_i = 0$) memiliki interval roulette kosong sehingga tidak pernah terpilih. Jika secara ekstrem $\sum f_j = 0$, sistem memakai *fallback* seragam agar tidak terjadi pembagian dengan nol.
   - **One-Point Crossover (Slide 39–40):** Untuk tiap pasangan *parent*, bangkitkan bilangan acak $R \sim U[0, 1)$. Jika $R < P_c = 0{,}85$, pilih *crossover point* $t \in \{1, \dots, L-1\}$ secara acak dari kiri, lalu tukar bagian bit setelah titik tersebut dari kedua *parent* untuk menghasilkan dua *offspring*. Jika $R \ge P_c$, kedua *parent* disalin utuh menjadi *offspring* tanpa pertukaran bit.
   - **Per-Bit Binary Flip Mutation — Skema 1 (Slide 41–43):** Pada setiap posisi bit $1 \dots L$ di setiap *offspring*, bangkitkan $r \sim U[0, 1)$. Jika $r < P_m = 0{,}01$, bit dibalik dari `'0'` ke `'1'` atau sebaliknya. Nilai $P_m = 0{,}01$ berada tepat di dalam rentang anjuran slide kuliah $[1/(N \cdot L), 1/L]$ baik untuk $L = 12$ maupun $L = 48$.
   - **Generational Replacement & Best-Ever Tracking Terpisah (Studi Kasus 1 Slide 11 & Sesi 1 Slide 45):** Seluruh $N = 24$ *offspring* menggantikan populasi generasi sebelumnya tanpa elitisme. Kromosom terbaik sepanjang evolusi (*best-ever chromosome*) disimpan di variabel terpisah dan hanya diperbarui bila muncul individu baru dengan *fitness* lebih tinggi.
   - **Kriteria Penghentian (*Termination*):** Evolusi berhenti ketika mencapai target *fitness* (jika ditetapkan) atau mencapai batas maksimum $G_{\max} = 30$ generasi per seed.
   - **Pembanding Adil (*Fair Controls*):** Performa SGA dibandingkan terhadap Uniform KNN (922d), ablasi satu grup, serta **Matched Binary Random Search Control** di ruang biner 12-bit dan 48-bit dengan anggaran evaluasi unik dan seed yang sama.

#### Audit Kepatuhan Kode `tcg/sga.py` terhadap Slide Kuliah Universitas Telkom

Seluruh halaman (diagram, rumus, tabel, dan contoh soal) dari 4 PDF kuliah di `references/` diperiksa langsung untuk memastikan implementasi `tcg/sga.py` cocok dengan materi perkuliahan:

| Komponen SGA | Bukti Referensi Kuliah TEL-U (File & Halaman) | Implementasi Utama (`tcg/sga.py`, CardMatch v2.2) | Arsip Historis (`tcg/ga_v2.py`, v2 / v2.1) |
|---|---|---|---|
| **Kromosom Biner** | `12_Optimasi_AG_part1_2025-TELU.pdf` hlm. 24–26 (*"Pada SGA, representasi kromosom selalu menggunakan representasi biner"*); `case 1` hlm. 3, 5 (4-bit `[0,15]`); `case 2` hlm. 4, 6 (1-bit seleksi) | **SESUAI:** Kandidat A = 12-bit seleksi biner (`binary_selection`); Kandidat B = 48-bit (`12 × 4`-bit) pembobotan (`binary_weighting`, `decode_chromosome()`). Bobot numerik hanya fenotipe hasil dekode. | Non-SGA (vektor real simplex + `k, voting` diskrit) |
| **Inisialisasi Populasi** | `part1` hlm. 13, 15, 22 (`n_pop` tetap, acak biner); `case 1` hlm. 5; `case 2` hlm. 6 | **SESUAI:** `init_binary_population()` membangkitkan `population = 24` string biner acak murni tanpa *seeding* manual. | Memakai *prior* manual + Dirichlet |
| **Fungsi Fitness & Kendala** | `part1` hlm. 27–32 (maksimasi langsung hlm. 29–30; invers minimasi $f = 1/(h + 0{,}001)$ hlm. 31–32); `case 2` hlm. 5, 7 (pelanggar kendala $\rightarrow$ `fitness = 0`); `part3` hlm. 3, 5 | **SESUAI:** `compute_sga_fitness()` menyediakan `inverse_error` (hlm. 31) dan `direct_nonnegative` (hlm. 29), dengan `fitness = 0.0` untuk kromosom *all-zero*. | Penalti linear kontinu (bisa bernilai negatif) |
| **Roulette Wheel Selection** | `part1` hlm. 16, 33–36 ($P_i = f_i / \sum f$, putar $N$ kali $\rightarrow N/2$ pasangan); `case 1` hlm. 7–8; `case 2` hlm. 8–9; `part3` hlm. 3, 5 | **SESUAI:** `roulette_wheel_select()` menghitung $P_i$, memutar $N$ kali di $[0, 1)$, memasangkan berurutan, mengecualikan `f_i = 0`, dengan *fallback* aman jika $\sum f = 0$. | Non-SGA (*tournament selection* $k=3$) |
| **Probabilitas Kumulatif $C_i$** | `part1` hlm. 37–38 (garis bilangan $C_i$ dan area kromosom); `case 1` hlm. 7–8; `case 2` hlm. 8–9 (area kosong saat `f=0`) | **SESUAI:** Menyimpan lengkap `cumulative_probabilities` $C_i$ dan `wheel_intervals` $[C_{i-1}, C_i]$ (`None` saat $f_i = 0$) agar bisa dicek manual. | Tidak ada |
| **One-Point Crossover** | `part1` hlm. 17, 39–40 ($R < P_c$, 1 *crossover point*); `case 1` hlm. 2, 9 (`P_c = 0.85`); `case 2` hlm. 10; `part3` hlm. 3, 5 | **SESUAI:** `one_point_crossover()` memeriksa $R < P_c$ (`0.85`), memilih *crossover point* acak $t \in \{1, \dots, L-1\}$, lalu menukar bagian bit setelah titik tersebut; jika tidak, kedua *parent* disalin utuh menjadi *offspring*. | Non-SGA (BLX-$\alpha$ kontinu) |
| **Bit-Flip Mutation** | `part1` hlm. 18, 41–43 (Skema 1: tiap gen $r < P_m$, balik bit, $P_m \in [1/(N\cdot L), 1/L]$); `case 1` hlm. 2, 10 (`P_m = 0.01`); `case 2` hlm. 11 | **SESUAI:** `per_bit_mutation()` memeriksa tiap bit terhadap $P_m = 0{,}01$ (masuk batas anjuran untuk $L=12$ dan $L=48$) lalu membalik `'0' <-> '1'`. | Non-SGA (Gaussian + *sparse zero-toggle*) |
| **Generational Replacement** | `part1` hlm. 21–23 (*flowchart* penggantian generasi); `case 1` hlm. 10–11; `case 2` hlm. 11–12 | **SESUAI:** `_breed_sga_generation()` mengganti semua $N$ slot populasi dengan $N$ *offspring* baru tanpa menyuntikkan *elite* ke populasi. | Non-SGA (elitisme 2 individu) |
| **Pelacakan Best-Ever** | `part1` hlm. 45; `case 1` hlm. 6, 10, 11 (*"Selama tidak diperoleh individu baru yang fitnessnya lebih tinggi, best individunya tidak berubah"*); `case 2` hlm. 7, 11, 12 | **SESUAI:** `best_ever_by_seed` dan `best_ever_overall` dilacak terpisah tanpa mengubah populasi aktif. | Digabung dengan elitisme populasi |
| **Kriteria Berhenti** | `part1` hlm. 21, 45 (target fitness tercapai ATAU batas generasi maksimum); `case 1` hlm. 11; `case 2` hlm. 12 | **SESUAI:** Berhenti saat `target_fitness` tercapai atau `generation == max_generations` (`30`), lengkap dengan *checkpoint* atomik per generasi. | Hanya jumlah generasi tetap |

### 2.7 Arsip Pembanding Historis — Advanced Real-Valued GA (CardMatch v2 & v2.1)

Sebelum penyelarasan dengan SGA kuliah, CardMatch v2 dan v2.1 sempat mengeksplorasi GA lanjutan bernilai real (`project/tcg/ga_v2.py`) berdasarkan literatur pembobotan fitur kontinu [Siedlecki & Sklansky, 1989; Kelly & Davis, 1991; Punch et al., 1993; Raymer et al., 2000; Goldberg, 1989]. Versi tersebut menggunakan vektor simplex kontinu $\mathbf{w} \in \Delta^{11}$ dengan *sparsity pruning* ($\tau_{\text{prune}} = 0{,}025$), *3-tournament selection*, BLX-$\alpha$ ($\alpha = 0{,}25$), mutasi Gaussian + *sparse zero-toggle*, serta elitisme $E = 2$. **Modul `tcg/ga_v2.py` tetap disimpan utuh hanya sebagai pembanding historis/suplemen dan bukan metodologi utama CardMatch v2.2.**

### 2.8 Tata Kelola Partisi dan Kebijakan Anti-Leakage

Untuk menjaga kejujuran evaluasi lintas versi (v2 $\rightarrow$ v2.1 $\rightarrow$ v2.2), setiap kelompok data dipisahkan perannya secara tegas:
- **Validation Splits (`val_unknown` 600 + `val_known` 450 + `MTG M21` 60 + `NonCard val` 80):** Dipakai khusus untuk pencarian SGA v2.2, pemilihan kandidat (`unified_candA_12bit` menang murni pada validasi atas `candB_48bit`), serta kalibrasi *rejection threshold* Tahap 1 dan Tahap 2.
- **Benchmark Historis v2/v2.1 (`fr_test_idx` 6.220, `test_known_idx` 300/120, `hard_pairs` 100, `test_unknown_idx` 240/120, `MTG DMU` 60, `NonCard test` 80, `degenerate` 6):** Karena partisi ini sudah pernah diamati pada pengembangan v2 dan v2.1 (dan `test_known_idx` sempat dipakai memilih strategi *routing* Tahap 5A pada v2 di `tcg/run_experiments.py:826-851`), penggunaannya ulang pada v2.2 dilabeli jujur sebagai **Benchmark Historis / Evaluasi Regresi**, bukan *untouched final test set*.
- **Lima Foto Diagnostik Pengembangan (`queries/photos/development_diagnostics/`):** Disimpan khusus untuk analisis akar masalah dan regresi pengembangan, tidak pernah masuk manifest validasi maupun uji akhir.
- **Validasi Fisik `val_s01` ($n=20$) dan Uji Akhir Independen `test_s02` ($n=20$, AT-13):** Sudah selesai dievaluasi menggunakan *locked configuration* yang sama (`locked_config_v2_2_sga.json`, SHA-256 `5c0b99c2...`) tanpa kalibrasi ulang terhadap `test_s02`, sementara 15 foto provisional `test_s01` yang terdeteksi satu sesi dengan `val_s01` diarsipkan tanpa inferensi. Laporan lengkap tersedia di [`docs/12_cardmatch_v2_2_at13_validation_and_protocol_audit.md`](file:///content/drive/MyDrive/TCG_KNN_GA/docs/12_cardmatch_v2_2_at13_validation_and_protocol_audit.md) dan [`docs/13_cardmatch_v2_2_at13_final_test_report.md`](file:///content/drive/MyDrive/TCG_KNN_GA/docs/13_cardmatch_v2_2_at13_final_test_report.md).

---

## 3. Contoh Perhitungan Matematis dan Recorded SGA Trace (Untuk Belajar & Presentasi)

### 3.1 Contoh Hitung KNN Berbobot Grup dan Open-Set Rejection (*Contoh Ilustratif*)

> **Catatan:** Angka jarak per grup di bawah ini adalah **contoh ilustratif** sederhana untuk memperlihatkan cara kerja rumus seleksi 12-bit SGA pada jarak KNN, bukan hasil pengukuran eksperimen. Data eksperimen aktual tercatat di `artifacts/v2_2_sga/` dan `docs/11_cardmatch_v2_2_sga_report.md`.

Misalkan kita membandingkan **Uniform KNN** pada 4 *feature group* yang sudah dinormalisasi L2 (`header_hog`, `artwork_dct_lum`, `artwork_spatial_ab`, `border_color_lab`) melawan pola seleksi **kromosom pemenang Identity SGA 12-bit CardMatch v2.2 (`010001100000`)**. Kromosom ini mematikan `border_color_lab` (`0`) yang terkena pantulan silau dan memberi bobot merata $w_g = 1/3$ pada 3 grup terpilih:

| Feature Group $g$ | Bobot Uniform $w_g$ | Bobot SGA 12-bit $w_g$ | $d_g^2(q, r_A)$ (Kartu Benar) | $d_g^2(q, r_B)$ (Pesaing) |
|---|---:|---:|---:|---:|
| `header_hog` | 0,250 | 0,333 | 0,12 | 0,24 |
| `artwork_dct_lum` | 0,250 | 0,333 | 0,08 | 0,45 |
| `artwork_spatial_ab` | 0,250 | 0,333 | 0,10 | 0,42 |
| `border_color_lab` *(terkena silau)* | 0,250 | **0,000** | 0,62 | 0,10 |

1. **Dengan Uniform KNN** ($w_g = 1/4$):
   $$D_{\text{unif}}(q, r_A) = \sqrt{\frac{0{,}12 + 0{,}08 + 0{,}10 + 0{,}62}{4}} = \sqrt{0{,}2300} = 0{,}480$$
   $$D_{\text{unif}}(q, r_B) = \sqrt{\frac{0{,}24 + 0{,}45 + 0{,}42 + 0{,}10}{4}} = \sqrt{0{,}3025} = 0{,}550$$
   Rasio pesaingnya $\rho_{\text{unif}} = 0{,}480 / 0{,}550 = 0{,}873$. Marginnya sangat tipis karena silau pada bingkai memperbesar jarak kartu yang benar.
2. **Dengan Classroom SGA 12-bit KNN** ($w_g = 1/3$ pada 3 grup aktif, `border_color_lab` dibuang):
   $$D_{\text{SGA}}(q, r_A) = \sqrt{\frac{0{,}12 + 0{,}08 + 0{,}10}{3}} = \sqrt{0{,}1000} = 0{,}316$$
   $$D_{\text{SGA}}(q, r_B) = \sqrt{\frac{0{,}24 + 0{,}45 + 0{,}42}{3}} = \sqrt{0{,}3700} = 0{,}608$$
   Rasio pesaingnya turun tajam menjadi $\rho_{\text{SGA}} = 0{,}316 / 0{,}608 = 0{,}520 \ll \tau_{\text{ratio,conf}}$. Kartu benar terpisah jauh lebih tegas sekaligus memangkas dimensi aktif.

Untuk skenario **kartu Pokémon yang belum masuk katalog**, Tahap 1 (**Franchise $K = 5$**, *distance-weighted class-balanced voting*, gerbang 2D `hybrid_margin`) memperoleh misalnya $d_{\text{win}} = 0{,}32 \le \tau_{\text{core}}$ dan $\gamma = 0{,}72$ sehingga menerima **Franchise = Pokémon**. Selanjutnya Tahap 2 (**Identity $K = 1$**) melihat $d_1 = 0{,}78 > \tau_{\text{id}}$ sehingga melaporkan **`unknown_identity`** sambil tetap mempertahankan prediksi Pokémon.

### 3.2 Recorded SGA Trace Generasi-1 Classroom SGA 12-Bit (*Data Eksperimen Aktual*)

> **Status Verifikasi:** Seluruh string biner, nilai *fitness*, probabilitas $P_i$, kumulatif $C_i$, angka seleksi Roulette Wheel $r$, *crossover point* $t$, dan mutasi bit di bawah ini diambil **apa adanya (verbatim)** dari log eksekusi aktual [`artifacts/v2_2_sga/sga_teaching_traces.json`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/sga_teaching_traces.json) dan [`sga_recorded_gen1_trace.md`](file:///content/drive/MyDrive/TCG_KNN_GA/artifacts/v2_2_sga/sga_recorded_gen1_trace.md) yang dihasilkan oleh [`project/tcg/sga.py`](file:///content/drive/MyDrive/TCG_KNN_GA/project/tcg/sga.py). Tidak ada angka yang direkayasa.

**Konfigurasi Eksekusi (Stage 1 Franchise SGA, Kandidat A 12-bit, `seed = 33`, `k = 5`, `illumination_mode = "none"`):**
- Ukuran populasi $N = 24$, panjang kromosom $L = 12$, $P_c = 0{,}85$ (*one-point crossover*), $P_m = 0{,}01$ (*per-bit flip mutation*, Skema 1), *generational replacement* tanpa elitisme, dan penyimpanan *best-ever* terpisah.
- Rumus *fitness* (`inverse_error`, TEL-U Sesi 1 Slide 31):
  $$f(\mathbf{c}) = \frac{1}{\max\big(0,\, (1 - M_{\text{val}}(\mathbf{c})) + 0{,}01 \cdot \text{frac\_dims}(\mathbf{c})\big) + 0{,}05}$$

1. **Dekode Populasi Awal, Fitness, dan Tabel Roulette Wheel (Cuplikan 5 dari 24 Kromosom Gen-1; $\sum_{i=1}^{24} f_i = 163{,}470415$):**

| Kromosom | Biner 12-Bit | Dim Aktif | $M_{\text{val}}$ | Fitness $f_i$ | Prob $P_i = f_i / \sum f$ | Kumulatif $C_i$ | Interval Roulette Wheel |
|---|---|---:|---:|---:|---:|---:|---|
| `K1` | `000100010000` | 192 | `0.8425` | `4.7707` | `0.0292` | `0.0292` | `[0.0000, 0.0292]` |
| `K15` | `111110111101` | 795 | `0.9366` | `8.1923` | `0.0501` | `0.6230` | `[0.5729, 0.6230]` |
| `K16` *(Terbaik Gen-1)* | `110110001011` | 475 | `0.9364` | **`8.4189`** | **`0.0515`** | `0.6745` | `[0.6230, 0.6745]` |
| `K20` *(Terendah Gen-1)* | `000100001000` | 104 | `0.7621` | `3.4594` | `0.0212` | `0.8214` | `[0.8003, 0.8214]` |
| `K24` | `111001011101` | 602 | `0.9337` | `8.1426` | `0.0498` | `1.0000` | `[0.9502, 1.0000]` |

   *Cek hitung manual untuk `K16`:* $\text{frac\_dims} = 475 / 922 = 0{,}51518$; $h = (1 - 0{,}936371) + 0{,}01(0{,}51518) = 0{,}068781$; $f = 1 / (0{,}068781 + 0{,}05) = 8{,}4189$; $P_{16} = 8{,}418866 / 163{,}470415 = 0{,}051501$.

2. **Roulette Wheel Selection (dilakukan $N = 24$ kali untuk mendapatkan 12 pasang *parent* berurutan):**
   - Putaran 1: $r = 0{,}510747 \in [0{,}4830, 0{,}5253] \Rightarrow \text{K13}$; Putaran 2: $r = 0{,}355967 \in [0{,}3290, 0{,}3606] \Rightarrow \text{K9}$ $\rightarrow$ **Pasangan 1: `(K13, K9)`**.
   - Putaran 3: $r = 0{,}254659 \Rightarrow \text{K7}$; Putaran 4: $r = 0{,}243293 \Rightarrow \text{K6}$ $\rightarrow$ **Pasangan 2: `(K7, K6)`**.
   - Putaran 5: $r = 0{,}062297 \Rightarrow \text{K2}$; Putaran 6: $r = 0{,}014375 \Rightarrow \text{K1}$ $\rightarrow$ **Pasangan 3: `(K2, K1)`**.

3. **One-Point Binary Crossover ($P_c = 0{,}85$; 9 dari 12 pasangan mengalami *crossover*, 3 disalin utuh):**
   - **Pasangan 1 (`K13 × K9`):** $R_{\text{cross}} = 0{,}588845 < 0{,}85 \Rightarrow$ **CROSS** pada *crossover point* $t = 5$:
     - `K13 = 01100 | 1111111` $\times$ `K9 = 01000 | 0100000` $\rightarrow$ `Offspring 1 = 011000100000`, `Offspring 2 = 010001111111`.
   - **Pasangan 2 (`K7 × K6`):** $R_{\text{cross}} = 0{,}158356 < 0{,}85 \Rightarrow$ **CROSS** pada *crossover point* $t = 2$:
     - `K7 = 10 | 0110110011` $\times$ `K6 = 00 | 1111010101` $\rightarrow$ `Offspring 3 = 101111010101`, `Offspring 4 = 000110110011`.

4. **Per-Bit Binary Flip Mutation (Skema 1, $P_m = 0{,}01$; terjadi 4 kali balik bit dari $24 \times 12 = 288$ uji bit):**
   - `K6'` bit ke-2 (`r = 0.002000 < 0.01`): `000100010010` $\rightarrow$ `010100010010`.
   - `K13'` bit ke-3 & ke-4 (`r = 0.006178, 0.007223 < 0.01`): `100000100000` $\rightarrow$ `101100100000`.
   - `K17'` bit ke-2 (`r = 0.001566 < 0.01`): `100010001110` $\rightarrow$ **`110010001110`** (`424d`).

5. **Generational Replacement & Pembaruan Best-Ever (Gen-1 $\rightarrow$ Gen-2):**
   - Seluruh 24 *offspring* menggantikan populasi Gen-1 tanpa elitisme. *Offspring* hasil mutasi `K17' = 110010001110` meraih $M_{\text{val}} = 0{,}938927$ dengan **`fitness = 8.6452`**, melampaui terbaik Gen-1 (`K16`, `8.4189`), sehingga **Best-Ever** naik dari `8.4189` ke `8.6452`.
   - **Catatan Stage 2 Identity SGA (`identity_candA_12bit_seed33`, $K = 1$, `direct_nonnegative`):** Pada Pasangan 1 (`K12 = 11001 | 1100000` $\times$ `K9 = 01000 | 0100000`, $R_{\text{cross}} = 0{,}588845 < 0{,}85$, *crossover point* $t = 5$), *one-point crossover* langsung membentuk **`010001100000`** (`287/922` dimensi: `header_hog`, `artwork_dct_lum`, `artwork_spatial_ab`, `fitness = 0.8103` vs terbaik Gen-1 `0.8055`), yaitu kromosom pemenang Identity yang terkunci di CardMatch v2.2.

### 3.3 Catatan Arsip Suplemen (GA Bernilai Real v2 / v2.1)

Baseline historis `tcg/ga_v2.py` (dijelaskan pada §2.7) bekerja pada vektor simplex kontinu $\mathbf{w} \in \Delta^{11}$ menggunakan *3-tournament selection*, *BLX-0.25 crossover*, mutasi Gaussian/sparse-toggle dengan *pruning threshold* $\tau_{\text{prune}} = 0{,}025$, serta elitisme $E = 2$. Mekanisme tersebut hanya disimpan sebagai arsip pembanding historis, bukan bagian dari metodologi utama Classroom SGA CardMatch v2.2.

Untuk memahami detail implementasi modul-modul aktif yang dilindungi *checksum* (`preprocess_v2_1.py`, `features_v2.py`, `preprocess.py`, `rejection.py`), baca juga panduan kode beranotasi di [`docs/14_annotated_walkthrough_protected_modules.md`](file:///content/drive/MyDrive/TCG_KNN_GA/docs/14_annotated_walkthrough_protected_modules.md).

---

## 4. Referensi Akademik Terverifikasi

1. **Canny, J. (1986).** A Computational Approach to Edge Detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8(6), 679–698. DOI: `10.1109/TPAMI.1986.4767851`
2. **Cha, S.-H. (2007).** Comprehensive Survey on Distance/Similarity Measures between Probability Density Functions. *International Journal of Mathematical Models and Methods in Applied Sciences*, 1(4), 300–307. ISSN: `1998-0140`
3. **Cover, T., & Hart, P. (1967).** Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27. DOI: `10.1109/TIT.1967.1053964`
4. **Dalal, N., & Triggs, B. (2005).** Histograms of Oriented Gradients for Human Detection. *IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, 886–893. DOI: `10.1109/CVPR.2005.177`
5. **Dudani, S. A. (1976).** The Distance-Weighted $k$-Nearest-Neighbor Rule. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-6(4), 325–327. DOI: `10.1109/TSMC.1976.5408784`
6. **Goldberg, D. E. (1989).** *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
7. **Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012).** Leakage in Data Mining: Formulation, Detection, and Avoidance. *ACM Transactions on Knowledge Discovery from Data (TKDD)*, 6(4), Article 15. DOI: `10.1145/2382577.2382579`
8. **Kelly, J. D., Jr., & Davis, L. (1991).** A Hybrid Genetic Algorithm for Classification. *Proceedings of the 12th International Joint Conference on Artificial Intelligence (IJCAI-91)*, 645–650.
9. **Lowe, D. G. (2004).** Distinctive Image Features from Scale-Invariant Keypoints. *International Journal of Computer Vision (IJCV)*, 60(2), 91–110. DOI: `10.1023/B:VISI.0000029664.99615.94`
10. **Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002).** Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 24(7), 971–987. DOI: `10.1109/TPAMI.2002.1017623`
11. **Punch, W. F., Goodman, E. D., Pei, M., Chia-Shun, L., Hovland, P., & Enbody, R. (1993).** Further Research on Feature Selection and Classification Using Genetic Algorithms. *Proceedings of the 5th International Conference on Genetic Algorithms (ICGA-93)*, 557–564.
12. **Raymer, M. L., Punch, W. F., Goodman, E. D., Kuhn, L. A., & Jain, A. K. (2000).** Dimensionality Reduction Using Genetic Algorithms. *IEEE Transactions on Evolutionary Computation*, 4(2), 164–171. DOI: `10.1109/4235.850656`
13. **Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011).** ORB: An efficient alternative to SIFT or SURF. *IEEE International Conference on Computer Vision (ICCV)*, 2564–2571. DOI: `10.1109/ICCV.2011.6126544`
14. **Scheirer, W. J., de Rezende Rocha, A., Sapkota, A., & Boult, T. E. (2013).** Toward Open Set Recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 35(7), 1757–1772. DOI: `10.1109/TPAMI.2012.256`
15. **Siedlecki, W., & Sklansky, J. (1989).** A note on genetic algorithms for large-scale feature selection. *Pattern Recognition Letters*, 10(5), 335–347. DOI: `10.1016/0167-8655(89)90037-8`
16. **Suzuki, S., & Abe, K. (1985).** Topological structural analysis of digitized binary images by border following. *Computer Vision, Graphics, and Image Processing*, 30(1), 32–46. DOI: `10.1016/0734-189X(85)90016-7`
17. **Swain, M. J., & Ballard, D. H. (1991).** Color Indexing. *International Journal of Computer Vision (IJCV)*, 7(1), 11–32. DOI: `10.1007/BF00130487`
18. **Zuiderveld, K. (1994).** Contrast Limited Adaptive Histogram Equalization. In *Graphics Gems IV* (pp. 474–485). Academic Press. DOI: `10.1016/B978-0-12-336156-1.50061-6`
19. **Mitchell, M. (1999).** *An Introduction to Genetic Algorithms*. MIT Press. *(Dirujuk pada Slide 50 TEL-U AG Sesi 1)*
20. **Suyanto. (2008).** *Evolutionary Computing*. Penerbit Informatika, Bandung. *(Dirujuk pada Slide 50 TEL-U AG Sesi 1)*
21. **Universitas Telkom (2025).** *Algoritma Genetika — Materi Kuliah Kecerdasan Buatan* (`12_Optimasi_AG_part1_2025-TELU.pdf`, `13_Optimasi_AG_case 1_2025-TELU.pdf`, `13_Optimasi_AG_case 2_2025-TELU.pdf`, `14_Optimasi_part3_2025-TELU.pdf`).
