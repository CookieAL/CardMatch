# CardMatch — Audit Dataset Nyata dan Kebijakan Identitas Katalog

**Snapshot Fingerprint:** `bfc55aeb2385df5612deffac174363e7278d4505f0a7a65d3d21e3d1c1c1ec19`  
**Total Rekam Sumber Diaudit:** `35.538`  
**Total Kartu Depan Penuh yang Layak Pakai:** `35.487`  
**Memenuhi Syarat Minimal 100 Sampel Nyata:** `True` *(catatan: setiap identitas pada sumber Kaggle hanya berisi 1 scan digital, tanpa foto multi-sesi kamera)*

---

## 1. Sumber Data dan Ringkasan Jumlah Kartu

| Game | Handle Kaggle | Versi | Lisensi | Rekam Sumber | Kartu Layak | Dikeluarkan | ID Unik | Flag Near-Duplicate `dHash` |
|---|---|---|---|---:|---:|---:|---:|---:|
| `pokemon` | `ellimaaac/pokemon-tcg-all-image-cards` | `v9` | CC0: Public Domain | 21.340 | 21.340 | 0 | 21.340 | 1.662 |
| `yugioh` | `faresbbch/all-yu-gi-oh-cards` | `v2` | CC0: Public Domain | 14.198 | 14.147 | 51 | 14.147 | 40 |

---

## 2. Distribusi Resolusi dan Status Audit Gambar

- **Lebar gambar layak (min / median / max):** `392 / 734 / 973 px`
- **Tinggi gambar layak (min / median / max):** `550 / 1024 / 1351 px`

**Peran Gambar pada Rekam Sumber:**
- `pokemon` / `full_front`: `21.340`
- `yugioh` / `full_front`: `14.149`
- `yugioh` / `missing_file`: `49`

**Alasan Eksklusi Utama (Tercatat di `audit.csv`):**
- `yugioh` — Gambar ID tidak ditemukan: `49`
- `yugioh` — Konflik ID pada piksel identik (perlu tinjau label): `2`

---

## 3. Kebijakan Identitas Kanonik dan Pembagian Protokol

- **Pokémon TCG (`ellimaaac/pokemon-tcg-all-image-cards` v9):** Identitas kanonik memakai format set + nomor kolektor (`pokemon::<set>/<number>` atau `pokemon::<set>/<code>/<number>/<name>`, `identity_level='printing'`) jika nomor kolektor terstruktur tersedia, atau `pokemon::<set>/<stem>` (`identity_level='artwork'`) bila tidak terstruktur. Setiap ID kanonik memiliki tepat 1 gambar.
- **Yu-Gi-Oh! TCG (`faresbbch/all-yu-gi-oh-cards` v2):** Identitas kanonik memakai passcode kartu Konami (`yugioh::<id>`, `identity_level='card'`) yang dicocokkan 1:1 antara `all_ygo_cards.csv` dan `images_file/<id>.jpg`. String multi-set pada kolom `card_sets` (`A | B`) sengaja tidak dipecah menjadi label duplikat dari satu scan tunggal.
- **Partisi Anti-Leakage untuk Franchise (Protokol A):** *Union-Find* mengelompokkan seluruh kartu yang berbagi `pixel_sha256` sama, `near_hash` (`dHash`) sama, `near_review` ($\le 2$ bit `dHash`), atau `(game, normalized_card_name)` sama agar kartu *reprint* tidak pernah bocor lintas `train`, `val`, dan `test`:
  - **Pokémon (`21.340` baris / `8.852` komponen):** `train = 13.863` (`5.644` komp.), `val = 3.733` (`1.750` komp.), `test = 3.744` (`1.458` komp.).
  - **Yu-Gi-Oh! (`14.147` baris / `14.126` komponen):** `train = 9.195` (`9.183` komp.), `val = 2.476` (`2.472` komp.), `test = 2.476` (`2.471` komp.).
- **Ukuran Katalog Identitas Terkunci:** `35.007` kartu (`480` kartu sengaja dikeluarkan: `240` untuk `val_unknown` dan `240` untuk `test_unknown` Protokol D).
  - Rincian alokasi: `pokemon:catalog_only = 20.800`, `pokemon:val_known = 150`, `pokemon:test_known = 150`, `pokemon:val_unknown_excluded = 120`, `pokemon:test_unknown_excluded = 120`, `yugioh:catalog_only = 13.607`, `yugioh:val_known = 150`, `yugioh:test_known = 150`, `yugioh:val_unknown_excluded = 120`, `yugioh:test_unknown_excluded = 120`.
- **Protokol C (*Supervised* $K > 1$ per Identitas Kartu):** Dinyatakan **tidak tersedia** pada data mentah Kaggle karena setiap identitas kanonik hanya punya 1 scan tanpa foto multi-sesi independen. Identifikasi kartu memakai **Protokol B (*reference retrieval* $K=1$ + peringkat *Top-K*)**.
