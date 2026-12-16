from collections import Counter, defaultdict
from random import Random

from .common import SPLITS, SPLIT_SEED


def verify(rows):
    """Periksa hasil aktual, termasuk split yang sudah ditetapkan pemilik data."""
    for key in ("group_id", "pixel_sha256"):
        seen = {}
        for row in rows:
            if seen.setdefault(row[key], row["split"]) != row["split"]:
                raise ValueError(f"Kebocoran {key}: {row[key]}")
    classes = {r["label"] for r in rows}
    for split in SPLITS:
        if {r["label"] for r in rows if r["split"] == split} != classes:
            raise ValueError(f"Kelas tidak lengkap di {split}.")
    if sum(r["split"] == "train" for r in rows) < 3:
        raise ValueError("KNN memerlukan sedikitnya tiga citra train.")


def partition(rows, mode):
    # Satu grup bisa memuat beberapa kelas. Pindahkan grup secara utuh.
    group_counts = defaultdict(Counter)
    by_label = defaultdict(set)
    fixed = {}
    for r in rows:
        group, label = r["group_id"], r["label"]
        group_counts[group][label] += 1
        by_label[label].add(group)
        if mode == "official" or (mode == "train/test" and r["official_split"] == "test"):
            fixed[group] = r["official_split"]

    if mode == "official":
        for r in rows:
            r["split"] = fixed[r["group_id"]]
        verify(rows)
        return

    choices = ("train", "val") if mode == "train/test" else SPLITS
    fractions = (0.75, 0.25) if mode == "train/test" else (0.6, 0.2, 0.2)
    mutable = sorted(set(group_counts) - set(fixed))
    totals = Counter()
    for group in mutable:
        totals.update(group_counts[group])
    target = {s: {c: n*f for c, n in totals.items()} for s, f in zip(choices, fractions)}
    rng = Random(SPLIT_SEED)
    best_score, best = float("inf"), None
    # Coba lebih banyak urutan untuk katalog kecil.
    for _ in range(max(12, min(160, 120000 // max(1, len(mutable))))):
        assigned = fixed.copy()
        counts = {s: Counter() for s in choices}

        def place(group, split):
            assigned[group] = split
            counts[split].update(group_counts[group])

        def cost(group, split):
            # Perubahan galat kuadrat proporsi per kelas.
            return sum((2*(counts[split][c]-target[split][c])*n + n*n) / totals[c]**2
                       for c, n in group_counts[group].items())

        # Penuhi cakupan kelas yang grupnya paling sedikit terlebih dahulu.
        labels = sorted(totals)
        rng.shuffle(labels)
        labels.sort(key=lambda c: len(by_label[c]))
        for label in labels:
            missing = [s for s in choices if not counts[s][label]]
            rng.shuffle(missing)
            free = sorted(g for g in by_label[label] if g not in assigned) if missing else []
            rng.shuffle(free)
            for split in missing:
                if free:
                    place(free.pop(), split)
        remaining = [g for g in mutable if g not in assigned]
        rng.shuffle(remaining)
        for group in remaining:
            place(group, min(choices, key=lambda s: cost(group, s)))
        if any(not counts[s][c] for s in choices for c in totals) or counts["train"].total() < 3:
            continue
        score = sum(((counts[s][c]-target[s][c])/totals[c])**2 for s in choices for c in totals)
        if score < best_score:
            best_score, best = score, assigned
        if score == 0:
            break
    if best is None:
        raise ValueError("Pencarian gagal membagi semua kelas. Tinjau grup bersama atau berikan split valid.")
    for row in rows:
        row["split"] = best[row["group_id"]]
    verify(rows)
