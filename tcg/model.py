from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from .features import columns


def neighbors(train, query):
    """Batasi matriks jarak sekitar 32 MiB. Seri jarak mengikuti urutan train."""
    batch = max(1, min(128, (32 * 1024**2) // (8 * len(train))))
    for start in range(0, len(query), batch):
        distances = cdist(query[start:start + batch], train, metric="euclidean")
        rows = np.arange(len(distances))
        indices = np.empty((len(rows), 3), dtype=int)
        nearest = np.empty_like(indices, dtype=float)
        for rank in range(3):
            idx = distances.argmin(axis=1)
            indices[:, rank] = idx
            nearest[:, rank] = distances[rows, idx]
            distances[rows, idx] = np.inf
        yield indices, nearest


def vote(ids):
    # Dua suara menang. Jika tiga label berbeda, pilih indeks kelas terkecil.
    a, b, c = np.sort(ids, axis=1).T
    return np.where(b == c, b, a)


def classify(train, y, query):
    return np.concatenate([vote(y[idx]) for idx, _ in neighbors(train, query)])


@dataclass
class Model:
    mask: str
    mean: np.ndarray
    scale: np.ndarray
    vectors: np.ndarray
    y: np.ndarray
    paths: np.ndarray
    labels: np.ndarray

    @classmethod
    def fit(cls, x, y, paths, labels, mask):
        selected = x[:, columns(mask)]
        scaler = StandardScaler().fit(selected)
        return cls(mask, scaler.mean_, scaler.scale_, scaler.transform(selected),
                   y, np.array(paths), np.array(labels))

    def transform(self, x):
        return (x[:, columns(self.mask)] - self.mean) / self.scale

    def predict(self, x):
        return classify(self.vectors, self.y, self.transform(x))

    def trace(self, x):
        indices, distances = next(neighbors(self.vectors, self.transform(x)))
        return [dict(path=str(self.paths[i]), label=str(self.labels[self.y[i]]), distance=float(d))
                for i, d in zip(indices[0], distances[0])]

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(str(data["mask"].item()), **{k: data[k] for k in data.files if k != "mask"})
