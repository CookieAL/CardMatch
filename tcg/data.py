from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .common import (GAMES, SMOKE, SPLITS, checked_path, digest, file_hash, machine,
                     protocol, read_csv, read_json, write_csv, write_json)
from .features import decode, extract, pixel_hash
from .splitting import partition

INPUT = ["path", "game", "card_id", "group_id", "split"]
AUDIT = ["kind", "path", "game", "card_id", "label", "source_group", "group_id",
         "official_split", "split", "file_sha256", "pixel_sha256", "feature_sha256", "outcome", "reason"]


def template(data):
    manifest = data / "manifest.csv"
    if manifest.exists():
        raise ValueError(f"Manifest sudah ada: {manifest}")
    rows = []
    for image in sorted((data / "raw").glob("*/*/**/*")):
        if image.is_file():
            game, card, *_ = image.relative_to(data / "raw").parts
            rows.append(dict(path=image.relative_to(data).as_posix(), game=game, card_id=card))
    if not rows:
        raise ValueError("Folder kosong. Gunakan raw/<game>/<card_id>/<gambar>.")
    write_csv(manifest, rows, INPUT)
    print(f"{manifest}: {len(rows)} baris. Periksa label dan isi group_id.")


class GroupLinks:
    """Gabungkan asal duplikat secara transitif, juga untuk citra lain dari asal itu."""
    def __init__(self):
        self.parent = {}

    def root(self, group):
        self.parent.setdefault(group, group)
        while self.parent[group] != group:
            self.parent[group] = self.parent[self.parent[group]]
            group = self.parent[group]
        return group

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        self.parent[max(a, b)] = min(a, b)


def split_mode(rows):
    given = {r["official_split"] for r in rows}
    if given == {""}:
        return "generated"
    if given == {"train", "test"}:
        return "train/test"
    if given == set(SPLITS):
        return "official"
    raise ValueError("Split harus kosong semua, train/test lengkap, atau train/val/test lengkap.")


def eligibility(rows, mode):
    groups = {r["group_id"] for r in rows}
    if len(groups) < 3:
        return f"Hanya {len(groups)} grup terbaca setelah deduplikasi; perlu minimal tiga asal independen."
    if mode == "official" and {r["official_split"] for r in rows} != set(SPLITS):
        return "Kelas tidak terwakili di semua split resmi."
    if mode == "train/test":
        train = {r["group_id"] for r in rows if r["official_split"] == "train"}
        if len(train) < 2 or not any(r["official_split"] == "test" for r in rows):
            return "Perlu dua grup train dan satu grup test resmi."
    return ""


def audit(manifest, source_path, run, kind=None):
    manifest, run = manifest.resolve(), run.resolve()
    root = manifest.parent
    source = read_json(source_path) if source_path.exists() else {}
    kind = kind or source.get("kind", "REAL")
    if kind not in ("REAL", SMOKE) or source.get("kind", kind) != kind:
        raise ValueError("Jenis data dan jenis run berbeda.")
    if kind == SMOKE and run.is_relative_to(Path("runs/real").resolve()):
        raise ValueError("Simpan run sintetis di luar runs/real.")
    if kind == "REAL" and run.is_relative_to(Path("runs/smoke").resolve()):
        raise ValueError("Simpan run nyata di luar runs/smoke.")
    inputs = read_csv(manifest)
    if not inputs or not set(INPUT[:-1]).issubset(inputs[0]):
        raise ValueError("Manifest kosong atau kolom wajib belum lengkap.")
    if any(r.get("kind") and r["kind"] != kind for r in inputs):
        raise ValueError("Penanda jenis pada manifest berbeda dari source.json.")
    run.mkdir(parents=True, exist_ok=False)
    cache = run / "features"
    cache.mkdir()
    rows, issues, hashes = [], set(), defaultdict(list)
    links = GroupLinks()
    for item in inputs:
        r = {k: (item.get(k) or "").strip() for k in INPUT}
        group = r["group_id"]
        r.update(kind=kind, label=f"{r['game']}::{r['card_id']}", source_group=group,
                 official_split=r["split"], split="", outcome="candidate", reason="")
        rows.append(r)
        if r["game"] not in GAMES or not r["card_id"]:
            r.update(outcome="review", reason="Game atau ID cetakan tidak valid.")
            issues.add(r["reason"])
            continue
        path = checked_path(root, r["path"])
        try:
            data = path.read_bytes()
            r["file_sha256"] = digest(data)
            image = decode(data)
            key = r["pixel_sha256"] = pixel_hash(image)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            r.update(outcome="unreadable", reason=str(exc))
            continue
        if not group:
            r.update(outcome="review", reason="group_id kosong; asal harus dikonfirmasi.")
            issues.add(r["reason"])
        hashes[key].append(r)
        feature_path = cache / (key + ".npy")
        if not feature_path.exists():
            np.save(feature_path, extract(image), allow_pickle=False)
        r["feature_sha256"] = file_hash(feature_path)

    for copies in hashes.values():
        labels = {r["label"] for r in copies}
        splits = {r["official_split"] for r in copies}
        if len(labels) > 1 or len(splits) > 1:
            reason = "Piksel identik dengan label atau split resmi berbeda."
            issues.add(reason)
            for r in copies:
                r.update(outcome="review", reason=reason)
            continue
        groups = sorted({r["source_group"] for r in copies if r["source_group"]})
        for group in groups[1:]:
            links.join(groups[0], group)
        ordered = sorted(copies, key=lambda r: r["path"])
        for r in ordered[1:]:
            if r["outcome"] == "candidate":
                r.update(outcome="duplicate", reason="Piksel identik: " + ordered[0]["path"])

    official = defaultdict(set)
    for r in rows:
        if r["source_group"]:
            r["group_id"] = links.root(r["source_group"])
            official[r["group_id"]].add(r["official_split"])
    conflicts = {g for g, splits in official.items() if len(splits) > 1}
    if conflicts:
        issues.add("Grup sumber melintasi split resmi.")
        for r in rows:
            if r["group_id"] in conflicts and r["outcome"] == "candidate":
                r.update(outcome="review", reason="Grup sumber melintasi split resmi.")

    try:
        mode = split_mode(rows)
    except ValueError as exc:
        mode = "invalid"
        issues.add(str(exc))
    by_label = defaultdict(list)
    available = Counter(r["label"] for r in rows)
    for r in rows:
        if r["outcome"] == "candidate":
            by_label[r["label"]].append(r)
    catalog, accepted = [], []
    for label in sorted(available):
        items = by_label[label]
        reason = eligibility(items, mode)
        catalog.append(dict(kind=kind, game=label.split("::", 1)[0], label=label,
                            available_images=available[label], unique_candidates=len(items),
                            status="excluded" if reason else "eligible", reason=reason))
        if reason:
            for r in items:
                r.update(outcome="excluded", reason=reason)
        else:
            accepted.extend(items)
    if {r["game"] for r in accepted} != set(GAMES):
        issues.add("Kedua game harus memiliki ID layak dengan grup independen.")
    for game in GAMES:
        if not source.get("datasets", {}).get(game, {}).get("grouping_evidence", "").strip():
            issues.add(f"Bukti pengelompokan {game} belum diisi di source.json.")
    if not issues:
        try:
            partition(accepted, mode)
        except ValueError as exc:
            issues.add(str(exc))

    selected = [] if issues else sorted(accepted, key=lambda r: (r["label"], r["path"]))
    for r in accepted:
        r.update(outcome="pending" if issues else "accepted", reason="Audit tertahan." if issues else "")
        if issues:
            r["split"] = ""
    for item in catalog:
        if item["status"] == "eligible":
            item.update(status="pending" if issues else "included",
                        reason="Audit tertahan; lihat blockers." if issues else "")
    write_csv(run / "audit.csv", rows, AUDIT)
    write_csv(run / "split_manifest.csv", selected, AUDIT)
    write_csv(run / "catalog.csv", catalog, catalog[0].keys())
    counts = Counter((r["game"], r["label"], r["split"]) for r in selected)
    count_rows = []
    def add_count(game, label, values):
        count_rows.append(dict(kind=kind, game=game, label=label, **values, total=sum(values.values())))
    for game in GAMES:
        subtotal = Counter({s: 0 for s in SPLITS})
        for label in sorted({r["label"] for r in selected if r["game"] == game}):
            ns = {s: counts[game, label, s] for s in SPLITS}
            add_count(game, label, ns)
            subtotal.update(ns)
        add_count(game, "TOTAL", dict(subtotal))
    add_count("TOTAL", "TOTAL", {s: sum(r["split"] == s for r in selected) for s in SPLITS})
    write_csv(run / "split_counts.csv", count_rows, count_rows[0].keys())
    by_game = {g: dict(Counter(c["status"] for c in catalog if c["game"] == g),
                       available=sum(c["game"] == g for c in catalog)) for g in GAMES}
    for summary in by_game.values():
        for status in ("included", "excluded", "pending"):
            summary.setdefault(status, 0)
    usable_real = len(selected) if kind == "REAL" else 0
    info = dict(kind=kind, manifest=str(manifest), manifest_hash=file_hash(manifest),
                source_path=str(source_path.resolve()), source=source, protocol=protocol(), device=machine(),
                split_mode=mode, split_target={"generated": "60/20/20", "train/test": "75/25 of official train",
                                              "official": "as supplied"}.get(mode), blockers=sorted(issues),
                split_hash=file_hash(run/"split_manifest.csv"), audit_hash=file_hash(run/"audit.csv"),
                labels=sorted({r["label"] for r in selected}), ids_by_game=by_game,
                audit_counts=dict(Counter(r["outcome"] for r in rows)), usable_real=usable_real,
                minimum_100_real_met=usable_real >= 100, phase="blocked" if issues else "audited",
                grouping_limit="Hash memeriksa piksel identik. Asal dan near-duplicate perlu tinjauan manual.")
    write_json(run / "run_info.json", info)
    print(f"{kind} | {len(selected)} citra masuk split | usable_real={usable_real} | {run}")
    if issues:
        raise ValueError("Audit tertahan: " + " ".join(sorted(issues)))
    return info
