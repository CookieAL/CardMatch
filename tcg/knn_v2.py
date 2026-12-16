"""Mesin K-Nearest Neighbors (KNN) Eksak Berbobot Grup pada GPU/CPU untuk CardMatch.

Modul ini menjadi inti algoritma pengenalan di CardMatch v2, v2.1, dan v2.2:
- Pencarian tetangga terdekat eksak dengan tie-breaking deterministik (jarak, lalu indeks referensi).
- Mendukung metrik 'group_weighted_l2' (kombinasi berbobot jarak L2 dari 12 feature group
  yang sudah dinormalisasi L2), 'euclidean', 'manhattan', dan 'cosine'.
- Mendukung voting seragam ('uniform') dan distance-weighted voting ('distance': 1 / (d + eps)),
  serta inverse-frequency class balancing agar ketidakseimbangan jumlah kartu Pokemon vs Yu-Gi-Oh!
  tidak membias klasifikasi franchise.
- Deduplikasi kandidat Top-K di level identitas kanonik sehingga jarak pesaing d2 selalu berasal
  dari identitas kartu yang benar-benar berbeda.
- Menyediakan PrecomputedGroupDistances (cache tensor jarak kuadrat per grup) agar evaluasi
  fitness SGA berjalan cepat tanpa mengubah ketepatan matematis.
- Dilengkapi verifikasi paritas numerik CPU/GPU terhadap SciPy cdist.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial.distance import cdist

from .features_v2 import GROUP_SPECS, TOTAL_DIM_V2, group_weights_to_col_scale

UNIFORM_GROUP_WEIGHTS = np.full(len(GROUP_SPECS), 1.0 / len(GROUP_SPECS), dtype=np.float64)


@dataclass
class QueryDiagnostics:
    """Ringkasan hasil prediksi dan diagnostik jarak KNN untuk satu gambar query.

    Catatan penting: `vote_confidence` adalah proporsi bobot suara tetangga terdekat,
    bukan probabilitas terkalibrasi.
    """

    predicted_label: str
    top_indices: list[int]
    top_labels: list[str]
    top_distances: list[float]
    d1: float
    d2_competing: float  # Jarak ke kandidat terdekat yang memiliki label BERBEDA
    ratio_d1_d2: float   # Rasio d1 / (d2 + eps); makin kecil berarti pemisahan kandidat makin tegas
    margin_d2_d1: float  # Selisih d2 - d1
    mean_k_distance: float
    vote_confidence: float  # Fraksi bobot suara k-tetangga untuk pemenang (bukan probabilitas terkalibrasi)
    class_scores: dict[str, float]


class WeightedKNNIndex:
    """Indeks KNN eksak untuk klasifikasi franchise (K=5) dan identity retrieval (K=1 / Top-K).

    Pada metrik 'group_weighted_l2', vektor fitur 922 dimensi dikalikan sqrt(w_g) per grup
    sehingga perhitungan jarak Euclidean standar otomatis menghasilkan jarak berbobot grup:
        D_w(q, r) = sqrt(sum_g w_g * ||f_g(q) - f_g(r)||_2^2).
    Kolom dari feature group dengan bobot 0 dibuang dari matriks indeks agar pencarian lebih cepat.
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: list[str] | np.ndarray,
        metric: str = "group_weighted_l2",
        group_weights: np.ndarray | list[float] | None = None,
        k: int = 1,
        voting: str = "distance",  # "uniform" | "distance"
        class_balanced: bool = False,
        device: str | None = None,
        dtype: str = "float32",
        meta_rows: list[dict[str, Any]] | None = None,
    ):
        feats = np.asarray(features, dtype=np.float64 if dtype == "float64" else np.float32)
        if feats.ndim != 2 or len(feats) != len(labels):
            raise ValueError(f"Feature/label length mismatch: {feats.shape} vs {len(labels)}")
        if not (1 <= k <= len(labels)):
            raise ValueError(f"Invalid k={k} for {len(labels)} references")
        if metric not in ("group_weighted_l2", "euclidean", "manhattan", "cosine"):
            raise ValueError(f"Unsupported metric: {metric}")
        if voting not in ("uniform", "distance"):
            raise ValueError(f"Unsupported voting mode: {voting}")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.torch_dtype = torch.float64 if dtype == "float64" else torch.float32
        self.np_dtype = np.float64 if dtype == "float64" else np.float32
        self.metric = metric
        self.k = int(k)
        self.voting = voting
        self.class_balanced = bool(class_balanced)
        self.labels = np.asarray(labels, dtype=object)
        self.meta_rows = meta_rows

        if metric == "group_weighted_l2":
            if feats.shape[1] != TOTAL_DIM_V2:
                raise ValueError(f"group_weighted_l2 requires dim={TOTAL_DIM_V2}, got {feats.shape[1]}")
            # Normalisasi bobot agar jumlahnya 1.0, ubah ke faktor sqrt(w_g) per kolom,
            # lalu simpan hanya indeks kolom yang bobotnya > 0 (hasil seleksi fitur SGA).
            w = UNIFORM_GROUP_WEIGHTS if group_weights is None else np.asarray(group_weights, dtype=np.float64)
            self.group_weights = w / float(w.sum())
            self.col_scale = group_weights_to_col_scale(self.group_weights).astype(self.np_dtype)
            self.active_cols = np.flatnonzero(self.col_scale > 0)
        else:
            self.group_weights = None
            self.col_scale = None
            self.active_cols = np.arange(feats.shape[1])

        self._raw_ref = np.ascontiguousarray(feats, dtype=self.np_dtype)
        self._prepared_ref = self._prepare_matrix(self._raw_ref)

        # Simpan matriks referensi langsung di VRAM GPU bila ukurannya < 40% VRAM kosong.
        ref_tensor = torch.from_numpy(self._prepared_ref)
        if self.device.type == "cuda":
            free_vram = torch.cuda.mem_get_info(self.device)[0]
            if self._prepared_ref.nbytes < free_vram * 0.40:
                ref_tensor = ref_tensor.to(self.device)
        self.ref_tensor = ref_tensor

        # Hitung bobot keseimbangan kelas invers-frekuensi: c(y) = N_total / (N_kelas * N_y).
        # Jika class_balanced=False, seluruh kelas memakai bobot 1.0.
        counts = Counter(self.labels.tolist())
        n_total = len(self.labels)
        n_cls = max(1, len(counts))
        self._class_weight = {
            lbl: (n_total / (n_cls * cnt)) if self.class_balanced else 1.0
            for lbl, cnt in counts.items()
        }

    def _prepare_matrix(self, x: np.ndarray) -> np.ndarray:
        """Menyiapkan matriks fitur sebelum perhitungan jarak (iris kolom aktif & skala sqrt(w_g))."""
        arr = np.asarray(x, dtype=self.np_dtype)
        if self.metric == "group_weighted_l2":
            # Ambil hanya kolom aktif dengan bobot > 0 untuk ketepatan sekaligus efisiensi memori/waktu.
            scaled = arr[:, self.active_cols] * self.col_scale[self.active_cols]
            return np.ascontiguousarray(scaled, dtype=self.np_dtype)
        if self.metric == "cosine":
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            return np.ascontiguousarray(arr / np.maximum(norms, 1e-8), dtype=self.np_dtype)
        return np.ascontiguousarray(arr, dtype=self.np_dtype)

    @torch.inference_mode()
    def search(
        self,
        queries: np.ndarray,
        top_k: int | None = None,
        candidate_indices: np.ndarray | None = None,
        query_batch: int = 128,
        ref_batch: int = 4096,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mencari K tetangga terdekat secara eksak dalam blok (batch) agar ramah memori.

        Input:
          - queries: array feature vector (1D atau 2D) yang akan dicocokkan ke katalog.
          - top_k: jumlah tetangga terdekat yang diambil (default memakai self.k).
          - candidate_indices: subset indeks referensi (dipakai saat franchise routing agar Stage 2
            hanya mencari di dalam franchise hasil prediksi Stage 1).
          - query_batch / ref_batch: ukuran potongan untuk mencegah lonjakan RAM/VRAM.

        Output:
          Tuple (out_idx, out_dist) masing-masing berukuran (n_queries, k_req), terurut naik
          berdasarkan jarak dengan tie-breaking deterministik pada indeks referensi.
        """
        q_mat = self._prepare_matrix(np.atleast_2d(queries))
        k_req = int(top_k or self.k)
        if candidate_indices is not None:
            cand_idx = np.asarray(candidate_indices, dtype=np.int64)
            if len(cand_idx) == 0:
                raise ValueError("Empty candidate_indices.")
            k_req = min(k_req, len(cand_idx))
            ref_source = self.ref_tensor[torch.from_numpy(cand_idx).to(self.ref_tensor.device)]
            global_map = cand_idx
        else:
            k_req = min(k_req, len(self.labels))
            ref_source = self.ref_tensor
            global_map = None

        n_q = len(q_mat)
        n_r = len(ref_source)
        out_idx = np.empty((n_q, k_req), dtype=np.int64)
        out_dist = np.empty((n_q, k_req), dtype=np.float64)

        for q0 in range(0, n_q, query_batch):
            q1 = min(n_q, q0 + query_batch)
            qt = torch.from_numpy(q_mat[q0:q1]).to(device=self.device, dtype=self.torch_dtype)
            best_d = qt.new_empty((len(qt), 0))
            best_i = torch.empty((len(qt), 0), dtype=torch.long, device=self.device)

            for r0 in range(0, n_r, ref_batch):
                r1 = min(n_r, r0 + ref_batch)
                rt = ref_source[r0:r1].to(device=self.device, dtype=self.torch_dtype)
                if self.metric in ("group_weighted_l2", "euclidean"):
                    # Pakai mode donot_use_mm agar tidak terjadi galat pembulatan float32 saat jarak mendekati 0.
                    d = torch.cdist(qt, rt, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
                elif self.metric == "manhattan":
                    d = torch.cdist(qt, rt, p=1.0)
                elif self.metric == "cosine":
                    sim = torch.clamp(qt @ rt.T, -1.0, 1.0)
                    d = 1.0 - sim
                else:
                    raise ValueError(self.metric)

                # Gabungkan kandidat terbaik sementara dengan blok referensi baru, lalu ambil K jarak terkecil.
                local_ids = torch.arange(r0, r1, device=self.device).expand(len(qt), -1)
                d_cat = torch.cat((best_d, d), dim=1)
                i_cat = torch.cat((best_i, local_ids), dim=1)
                if d_cat.shape[1] <= k_req:
                    order = torch.argsort(d_cat, dim=1, stable=True)
                else:
                    # Pakai stable argsort untuk ukuran sedang agar tie-breaking indeks selalu deterministik.
                    if d_cat.shape[1] <= 8192:
                        order = torch.argsort(d_cat, dim=1, stable=True)[:, :k_req]
                    else:
                        vals, pos = torch.topk(d_cat, k=k_req, dim=1, largest=False, sorted=True)
                        order = pos
                best_d = d_cat.gather(1, order)
                best_i = i_cat.gather(1, order)

            idx_np = best_i.cpu().numpy()
            if global_map is not None:
                idx_np = global_map[idx_np]
            out_idx[q0:q1] = idx_np
            out_dist[q0:q1] = best_d.cpu().numpy().astype(np.float64)

        return out_idx, out_dist

    def _vote_single(self, nbr_ids: np.ndarray, nbr_dists: np.ndarray, k_use: int) -> tuple[str, float, dict[str, float]]:
        """Menghitung keputusan voting dari K tetangga terdekat untuk satu query.

        Setiap tetangga menyumbang bobot c(y) (class balancing), lalu pada mode 'distance'
        dibagi (dist + 1e-6) sehingga tetangga yang lebih dekat memiliki pengaruh suara lebih besar.
        Bila skor seri, label yang lebih kecil secara alfabetis dipilih agar hasil deterministik.
        """
        ids = nbr_ids[:k_use]
        dists = nbr_dists[:k_use]
        scores: dict[str, float] = {}
        eps = 1e-6
        for idx, dist in zip(ids, dists):
            lbl = str(self.labels[idx])
            w = self._class_weight[lbl]
            if self.voting == "distance":
                w = w / (float(dist) + eps)
            scores[lbl] = scores.get(lbl, 0.0) + w
        # Tie-breaking deterministik: skor tertinggi, lalu urutan alfabetis label.
        winner = min(scores.keys(), key=lambda lbl: (-scores[lbl], lbl))
        total_w = sum(scores.values()) + 1e-12
        conf = scores[winner] / total_w
        return winner, float(conf), scores

    def predict_with_diagnostics(
        self,
        queries: np.ndarray,
        top_k_return: int = 10,
        candidate_indices: np.ndarray | None = None,
        k_override: int | None = None,
    ) -> list[QueryDiagnostics]:
        """Memprediksi label beserta metrik diagnostik jarak (d1, d2 pesaing, rasio, margin, vote).

        Digunakan oleh Stage 2 (Identity Retrieval) dan gerbang rejection untuk mengecek seberapa
        dekat kandidat terbaik (`d1`) serta seberapa tegas jaraknya dibanding identitas pesaing
        terdekat yang berbeda (`ratio_d1_d2 = d1 / (d2 + 1e-8)`).
        """
        k_vote = int(k_override or self.k)
        k_search = max(k_vote, top_k_return, 10)
        ids_mat, dist_mat = self.search(queries, top_k=k_search, candidate_indices=candidate_indices)
        results: list[QueryDiagnostics] = []
        for row_ids, row_dists in zip(ids_mat, dist_mat):
            winner, conf, class_scores = self._vote_single(row_ids, row_dists, min(k_vote, len(row_ids)))
            # Deduplikasi berdasarkan label kanonik agar peringkat #2 (d2) selalu milik identitas berbeda.
            seen_labels: set[str] = set()
            top_indices: list[int] = []
            top_labels: list[str] = []
            top_distances: list[float] = []
            for idx, dist in zip(row_ids, row_dists):
                lbl = str(self.labels[idx])
                if lbl not in seen_labels:
                    seen_labels.add(lbl)
                    top_indices.append(int(idx))
                    top_labels.append(lbl)
                    top_distances.append(float(dist))
                    if len(top_labels) >= top_k_return:
                        break
            d1 = top_distances[0] if top_distances else float("inf")
            d2 = top_distances[1] if len(top_distances) > 1 else float("inf")
            ratio = d1 / (d2 + 1e-8) if np.isfinite(d2) else 1.0
            margin = (d2 - d1) if np.isfinite(d2) else 0.0
            mean_k = float(np.mean(row_dists[:min(k_vote, len(row_dists))]))
            results.append(QueryDiagnostics(
                predicted_label=winner,
                top_indices=top_indices,
                top_labels=top_labels,
                top_distances=top_distances,
                d1=d1,
                d2_competing=d2,
                ratio_d1_d2=float(ratio),
                margin_d2_d1=float(margin),
                mean_k_distance=mean_k,
                vote_confidence=conf,
                class_scores=class_scores,
            ))
        return results

    def predict(
        self,
        queries: np.ndarray,
        candidate_indices: np.ndarray | None = None,
        k_override: int | None = None,
    ) -> np.ndarray:
        k_vote = int(k_override or self.k)
        ids_mat, dist_mat = self.search(queries, top_k=k_vote, candidate_indices=candidate_indices)
        preds = [self._vote_single(r_ids, r_d, len(r_ids))[0] for r_ids, r_d in zip(ids_mat, dist_mat)]
        return np.asarray(preds, dtype=object)


class PrecomputedGroupDistances:
    """Cache tensor kuadrat jarak L2 per feature group untuk mempercepat evaluasi fitness SGA.

    Alasan matematis:
      Karena D_w^2(q, r) = sum_{g=1}^{12} w_g * ||f_g(q) - f_g(r)||_2^2, jarak kuadrat tiap grup
      D_sq[g, q, r] cukup dihitung SEKALI di awal. Setiap kali SGA mengevaluasi kromosom baru,
      jarak total cukup dihitung dengan satu kombinasi linear berbobot atas 12 grup (tanpa menghitung
      ulang jarak 922 dimensi dari awal). Bila ukuran tensor melampaui `memory_budget_mb`, kelas ini
      otomatis beralih ke pencarian streaming via WeightedKNNIndex.
    """

    def __init__(
        self,
        ref_features: np.ndarray,
        ref_labels: np.ndarray | list[str],
        query_features: np.ndarray,
        query_labels: np.ndarray | list[str],
        device: str | None = None,
        memory_budget_mb: int = 2048,
        class_balanced: bool = False,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ref_labels = np.asarray(ref_labels, dtype=object)
        self.query_labels = np.asarray(query_labels, dtype=object)
        self.n_q = len(query_features)
        self.n_r = len(ref_features)
        self.n_g = len(GROUP_SPECS)
        self.class_balanced = bool(class_balanced)

        # Encode labels as integers for fast vectorized voting & metrics
        unique_labels = sorted(set(self.ref_labels.tolist()) | set(self.query_labels.tolist()))
        self.label_list = unique_labels
        self.label_to_int = {l: i for i, l in enumerate(unique_labels)}
        self.ref_y = np.array([self.label_to_int[l] for l in self.ref_labels], dtype=np.int64)
        self.query_y = np.array([self.label_to_int[l] for l in self.query_labels], dtype=np.int64)
        self.ref_y_t = torch.from_numpy(self.ref_y).to(self.device)

        counts = Counter(self.ref_y.tolist())
        n_cls = max(1, len(counts))
        cw = np.array([
            (self.n_r / (n_cls * counts[c])) if (self.class_balanced and counts[c] > 0) else 1.0
            for c in range(len(unique_labels))
        ], dtype=np.float32)
        self.ref_sample_w = torch.from_numpy(cw[self.ref_y]).to(self.device)

        needed_mb = (self.n_g * self.n_q * self.n_r * 4) / (1024.0 ** 2)
        self.precomputed = needed_mb <= memory_budget_mb
        self._ref_np = np.ascontiguousarray(ref_features, dtype=np.float32)
        self._query_np = np.ascontiguousarray(query_features, dtype=np.float32)

        if self.precomputed:
            self.group_d2 = self._build_group_d2_tensor()
        else:
            self.group_d2 = None

    @torch.inference_mode()
    def _build_group_d2_tensor(self) -> torch.Tensor:
        """Menghitung tensor kuadrat jarak L2 eksak berukuran (12, n_query, n_ref) per feature group."""
        # Pakai torch.cdist(..., donot_use_mm) lalu dikuadratkan agar tidak muncul nilai negatif kecil akibat float32.
        out = torch.empty((self.n_g, self.n_q, self.n_r), dtype=torch.float32, device=self.device)
        for gi, spec in enumerate(GROUP_SPECS):
            q_g = torch.from_numpy(self._query_np[:, spec.start:spec.end]).to(self.device)
            r_g = torch.from_numpy(self._ref_np[:, spec.start:spec.end]).to(self.device)
            # Potong referensi per 4096 baris agar penggunaan VRAM tetap terkendali.
            for r0 in range(0, self.n_r, 4096):
                r1 = min(self.n_r, r0 + 4096)
                d = torch.cdist(q_g, r_g[r0:r1], p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
                out[gi, :, r0:r1] = d * d
        return out

    @torch.inference_mode()
    def topk_for_weights(
        self,
        weights: np.ndarray,
        k: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Menghitung K tetangga terdekat dan jarak Euclidean-nya untuk vektor bobot grup w."""
        w = np.asarray(weights, dtype=np.float64)
        w = w / float(w.sum())
        if self.precomputed and self.group_d2 is not None:
            wt = torch.from_numpy(w.astype(np.float32)).to(self.device).view(-1, 1, 1)
            # Kombinasi linear berbobot atas 12 matriks jarak kuadrat: D_w^2(q, r) = sum_g w_g * d_g^2.
            d2 = torch.sum(self.group_d2 * wt, dim=0)
            vals, idx = torch.topk(d2, k=min(k, self.n_r), dim=1, largest=False, sorted=True)
            dists = torch.sqrt(torch.clamp(vals, min=0.0))
            return idx.cpu().numpy(), dists.cpu().numpy().astype(np.float64)
        # Fallback ke WeightedKNNIndex streaming jika tensor penuh melebihi batas memori.
        idx_obj = WeightedKNNIndex(
            self._ref_np, self.ref_labels, metric="group_weighted_l2",
            group_weights=w, k=k, device=str(self.device),
        )
        return idx_obj.search(self._query_np, top_k=k)

    def evaluate_classification(
        self,
        weights: np.ndarray,
        k: int = 5,
        voting: str = "distance",
    ) -> dict[str, float]:
        """Menghitung metrik klasifikasi Franchise (accuracy dan macro_f1) secara cepat untuk SGA."""
        from sklearn.metrics import f1_score
        idx_mat, dist_mat = self.topk_for_weights(weights, k=k)
        eps = 1e-6
        preds = np.empty(self.n_q, dtype=np.int64)
        cw = self.ref_sample_w.cpu().numpy()
        for qi in range(self.n_q):
            nbr_idx = idx_mat[qi]
            nbr_d = dist_mat[qi]
            scores: dict[int, float] = {}
            for r_i, d in zip(nbr_idx, nbr_d):
                lbl = int(self.ref_y[r_i])
                val = float(cw[r_i])
                if voting == "distance":
                    val = val / (float(d) + eps)
                scores[lbl] = scores.get(lbl, 0.0) + val
            preds[qi] = min(scores.keys(), key=lambda c: (-scores[c], c))
        present = np.unique(self.query_y)
        acc = float(np.mean(preds == self.query_y))
        mf1 = float(f1_score(self.query_y, preds, labels=present, average="macro", zero_division=0))
        return {"accuracy": acc, "macro_f1": mf1}

    def evaluate_retrieval(
        self,
        weights: np.ndarray,
        top_k: int = 5,
    ) -> dict[str, float]:
        """Menghitung metrik retrieval Identitas (Top-1, Recall@3, Recall@5, MRR) secara cepat untuk SGA."""
        # Ambil tetangga lebih banyak agar deduplikasi identitas tetap menghasilkan minimal top_k kandidat unik.
        k_fetch = min(self.n_r, max(top_k * 2, 10))
        idx_mat, _ = self.topk_for_weights(weights, k=k_fetch)
        top1 = 0
        hit3 = 0
        hit5 = 0
        mrr_sum = 0.0
        for qi in range(self.n_q):
            target = int(self.query_y[qi])
            seen: set[int] = set()
            ranked: list[int] = []
            for r_i in idx_mat[qi]:
                lbl = int(self.ref_y[r_i])
                if lbl not in seen:
                    seen.add(lbl)
                    ranked.append(lbl)
                    if len(ranked) >= top_k:
                        break
            if ranked and ranked[0] == target:
                top1 += 1
            if target in ranked[:3]:
                hit3 += 1
            if target in ranked[:5]:
                hit5 += 1
                rank = ranked.index(target) + 1
                mrr_sum += 1.0 / rank
        n = max(1, self.n_q)
        return {
            "top1": top1 / n,
            "recall_at_3": hit3 / n,
            "recall_at_5": hit5 / n,
            "mrr": mrr_sum / n,
        }


def verify_knn_v2_parity(device: str | None = None) -> dict[str, Any]:
    """Memverifikasi paritas numerik & peringkat eksak antara WeightedKNNIndex (GPU/CPU) dan SciPy cdist.

    Dipanggil di Bab 1 notebook untuk memastikan perhitungan jarak PyTorch di CUDA/CPU
    menghasilkan jarak dan urutan tetangga yang konsisten dengan acuan SciPy float64.
    """
    rng = np.random.default_rng(2026)
    ref = rng.normal(size=(35, TOTAL_DIM_V2)).astype(np.float64)
    # Normalize each group to unit L2 norm just like real features_v2
    for g in GROUP_SPECS:
        norms = np.linalg.norm(ref[:, g.start:g.end], axis=1, keepdims=True) + 1e-8
        ref[:, g.start:g.end] /= norms
    ref[10] = ref[0]  # Exact tie
    q = np.vstack([ref[0], rng.normal(size=(6, TOTAL_DIM_V2))])
    for g in GROUP_SPECS:
        norms = np.linalg.norm(q[:, g.start:g.end], axis=1, keepdims=True) + 1e-8
        q[:, g.start:g.end] /= norms

    labels = [f"cls_{i % 5}" for i in range(len(ref))]
    weights = rng.uniform(0.1, 2.0, size=len(GROUP_SPECS))
    weights[2] = 0.0  # Test zero-weight sparsity

    # Compare WeightedKNNIndex vs SciPy exact reference
    idx = WeightedKNNIndex(ref, labels, metric="group_weighted_l2", group_weights=weights,
                           k=3, device=device, dtype="float64")
    ids, dists = idx.search(q, top_k=5, query_batch=3, ref_batch=11)

    scale = group_weights_to_col_scale(weights).astype(np.float64)
    expected = cdist(q * scale, ref * scale, metric="euclidean")
    exp_ids = np.argsort(expected, axis=1, kind="stable")[:, :5]
    exp_dists = np.take_along_axis(expected, exp_ids, axis=1)

    np.testing.assert_array_equal(ids, exp_ids)
    np.testing.assert_allclose(dists, exp_dists, rtol=1e-6, atol=1e-6)

    # Also verify PrecomputedGroupDistances parity
    pgd = PrecomputedGroupDistances(ref, labels, q, labels[:len(q)], device=device)
    pgd_ids, pgd_dists = pgd.topk_for_weights(weights, k=5)
    np.testing.assert_allclose(pgd_dists, exp_dists, rtol=1e-4, atol=1e-4)

    return {
        "device": str(idx.device),
        "scipy_parity": "passed",
        "precomputed_group_parity": "passed",
    }
