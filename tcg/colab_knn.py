"""Pencarian eksak dengan urutan seri (jarak, indeks baris referensi)."""
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from .features import columns
from .genetic import FULL


class Index:
    def __init__(self, features, rows, k=1, device=None, scaler=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rows = rows
        self.k = k
        if len(features) != len(rows) or not 1 <= k <= len(rows):
            raise ValueError("Ukuran indeks atau k tidak valid.")
        if scaler is None:
            fitted = StandardScaler().fit(features)
            scaler = fitted.mean_, fitted.scale_
        self.mean, self.scale = scaler
        scaled = self.transform(features)
        self.reference = torch.from_numpy(scaled)
        if self.device.type == "cuda" and scaled.nbytes < torch.cuda.mem_get_info()[0] // 2:
            self.reference = self.reference.to(self.device)
        self.labels = np.array([r["label"] for r in rows])

    def transform(self, x):
        return np.ascontiguousarray((x - self.mean) / self.scale, dtype=np.float64)

    @torch.inference_mode()
    def nearest(self, x, mask=FULL, query_batch=32, ref_batch=2048):
        keep = torch.from_numpy(np.flatnonzero(columns(mask))).to(self.device)
        scaled = self.transform(x)
        ids, distances = [], []
        for start in range(0, len(x), query_batch):
            query = torch.from_numpy(scaled[start:start+query_batch]).to(self.device)[:, keep]
            best_d = query.new_empty((len(query), 0))
            best_i = best_d.long()
            for offset in range(0, len(self.rows), ref_batch):
                ref = self.reference[offset:offset+ref_batch].to(self.device)[:, keep]
                d = torch.cdist(query, ref, compute_mode="donot_use_mm_for_euclid_dist")
                idx = torch.arange(offset, offset+len(ref), device=self.device).expand(len(query), -1)
                d = torch.cat((best_d, d), dim=1)
                idx = torch.cat((best_i, idx), dim=1)
                take = torch.argsort(d, dim=1, stable=True)[:, :self.k]
                best_d, best_i = d.gather(1, take), idx.gather(1, take)
            ids.extend(best_i.cpu().numpy())
            distances.extend(best_d.cpu().numpy())
        return np.asarray(ids), np.asarray(distances)

    def predict(self, x, mask=FULL):
        ids, distances = self.nearest(x, mask)
        winners = []
        matched = []
        for neighbors in ids:
            names, counts = np.unique(self.labels[neighbors], return_counts=True)
            label = names[counts.argmax()]
            winners.append(label)
            matched.append(next(i for i in neighbors if self.labels[i] == label))
        return np.array(winners), matched, ids, distances


def check_backend(device=None):
    rng = np.random.default_rng(52)
    x = rng.normal(size=(17, 256))
    x[5] = x[0]
    q = np.vstack((x[0], rng.normal(size=(3, 256))))
    rows = [dict(label=str(i % 4)) for i in range(len(x))]
    idx = Index(x, rows, k=3, device=device)
    for mask in (FULL, "10"*8):
        keep = columns(mask)
        expected = cdist(idx.transform(q)[:, keep], idx.transform(x)[:, keep])
        pos = np.argsort(expected, axis=1, kind="stable")[:, :3]
        ids, d = idx.nearest(q, mask, query_batch=2, ref_batch=4)
        np.testing.assert_array_equal(pos, ids)
        np.testing.assert_allclose(np.take_along_axis(expected, pos, axis=1), d, rtol=1e-8, atol=1e-8)
        truth = [min(set(v), key=lambda s: (-list(v).count(s), s)) for v in idx.labels[pos]]
        np.testing.assert_array_equal(idx.predict(q, mask)[0], truth)
    return dict(detected=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
                distance_device=str(idx.device), scipy_parity="passed")


def check_catalog_sample(index, features):
    # A few real probes against the entire combined index, batched on the device.
    selected = np.linspace(0, len(features)-1, min(4,len(features)), dtype=int)
    query = features[selected]
    refs = index.reference.cpu().numpy()
    expected = cdist(index.transform(query),refs)
    ids = np.argsort(expected,axis=1,kind="stable")[:,:index.k]
    actual, distances = index.nearest(query)
    np.testing.assert_allclose(distances,np.take_along_axis(expected,ids,axis=1),rtol=1e-8,atol=1e-8)
    np.testing.assert_array_equal(index.labels[ids],index.labels[actual])
    return dict(probes=len(query),candidates=len(refs),distance_device=str(index.device),cpu_parity="passed")

