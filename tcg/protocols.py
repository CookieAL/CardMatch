"""Pembangun Protokol Data Anti-Leakage dan Manifest Tugas CardMatch.

Menjaga pemisahan ketat antar lima protokol evaluasi:
- Protokol A: Franchise Classification identity-disjoint (train/val/test dikelompokkan
  berdasarkan pixel_sha256, klaster near-duplicate dHash, dan nama kartu ternormalisasi).
- Protokol B: Known-Card Reference Retrieval (indeks 35.007 kartu + query val/test terpisah).
- Protokol C: Supervised Individual Identity (ditandai tidak tersedia pada dataset Kaggle mentah
  karena hanya tersedia 1 scan per kartu).
- Protokol D: Open-Set Rejection (480 kartu Pokemon/Yu-Gi-Oh! sengaja dikeluarkan dari indeks,
  ditambah kartu game tidak didukung dan foto non-kartu nyata).
- Protokol E: Controlled Synthetic Photo Robustness (diberi label eksplisit is_synthetic=True).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Any

import numpy as np

from .common import GAMES, SPLIT_SEED, digest, read_csv, write_csv, write_json


class UnionFind:
    """Struktur data Disjoint-Set (Union-Find) dengan path compression untuk mengelompokkan duplikat/reprint."""
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def normalize_card_name(name: str) -> str:
    """Normalize card name for leakage-safe grouping of reprints / alternate printings."""
    s = (name or "").lower().strip()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def build_leakage_groups(catalog_rows: list[dict[str, Any]]) -> dict[str, str]:
    """Mengelompokkan baris katalog ke komponen ekuivalen anti-leakage menggunakan Union-Find.

    Dua kartu digabung ke komponen yang sama (wajib masuk ke split yang sama) bila berbagi:
    - pixel_sha256 yang identik,
    - near_hash (64-bit dHash) yang identik atau berjarak <= 2 bit Hamming (near_review), atau
    - game dan normalized card_name yang sama agar kartu reprint tidak bocor lintas train/val/test.
    """
    uf = UnionFind()
    by_pixel: dict[str, str] = {}
    by_dhash: dict[str, str] = {}
    by_name: dict[tuple[str, str], str] = {}

    for r in catalog_rows:
        rid = r["row_id"]
        uf.find(rid)
        px = r.get("pixel_sha256", "")
        if px:
            if px in by_pixel:
                uf.union(rid, by_pixel[px])
            else:
                by_pixel[px] = rid
        dh = r.get("near_hash", "")
        if dh:
            if dh in by_dhash:
                uf.union(rid, by_dhash[dh])
            else:
                by_dhash[dh] = rid
        norm_name = normalize_card_name(r.get("card_name", ""))
        if norm_name and len(norm_name) >= 3:
            key = (r["game"], norm_name)
            if key in by_name:
                uf.union(rid, by_name[key])
            else:
                by_name[key] = rid

    # Link near-duplicate dHash pairs flagged in catalog near_review
    for r in catalog_rows:
        nr = r.get("near_review", "") or ""
        m = re.search(r"([0-9a-f]{16})", nr)
        if m and m.group(1) in by_dhash:
            uf.union(r["row_id"], by_dhash[m.group(1)])

    return {r["row_id"]: uf.find(r["row_id"]) for r in catalog_rows}


def build_franchise_splits(
    catalog_rows: list[dict[str, Any]],
    seed: int = SPLIT_SEED,
    ratios: tuple[float, float, float] = (0.65, 0.175, 0.175),
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assign every catalog row to train/val/test strictly by leakage-safe component, stratified per game."""
    comp_map = build_leakage_groups(catalog_rows)
    # Group components by game (if any cross-game near-hash ever occurred, assign by majority game)
    comp_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in catalog_rows:
        comp_rows[comp_map[r["row_id"]]].append(r)

    by_game_comps: dict[str, list[str]] = defaultdict(list)
    for cid, items in sorted(comp_rows.items()):
        maj_game = Counter(it["game"] for it in items).most_common(1)[0][0]
        by_game_comps[maj_game].append(cid)

    rng = Random(seed)
    row_to_split: dict[str, str] = {}
    stats: dict[str, Any] = {"seed": seed, "ratios": list(ratios), "by_game": {}}

    for game in GAMES:
        comps = list(by_game_comps.get(game, []))
        rng.shuffle(comps)
        # Greedy target-matching assignment by component size so row counts match target ratios cleanly
        total_rows = sum(len(comp_rows[c]) for c in comps)
        targets = {"train": total_rows * ratios[0], "val": total_rows * ratios[1], "test": total_rows * ratios[2]}
        counts = {"train": 0, "val": 0, "test": 0}
        comp_counts = {"train": 0, "val": 0, "test": 0}
        for cid in comps:
            n = len(comp_rows[cid])
            # Pick split with largest relative deficit
            chosen = max(("train", "val", "test"), key=lambda s: (targets[s] - counts[s]) / max(1.0, targets[s]))
            counts[chosen] += n
            comp_counts[chosen] += 1
            for it in comp_rows[cid]:
                row_to_split[it["row_id"]] = chosen
        stats["by_game"][game] = {
            "total_rows": total_rows,
            "total_components": len(comps),
            "rows_by_split": counts,
            "components_by_split": comp_counts,
        }

    verify_franchise_disjointness(catalog_rows, row_to_split, comp_map)
    return row_to_split, stats


def verify_franchise_disjointness(
    catalog_rows: list[dict[str, Any]],
    row_to_split: dict[str, str],
    comp_map: dict[str, str],
) -> None:
    """Pengaman keras anti-leakage: melempar ValueError bila ada komponen, label, hash, atau nama kartu yang menyeberang split."""
    seen_comp: dict[str, str] = {}
    seen_label: dict[str, str] = {}
    seen_px: dict[str, str] = {}
    seen_dhash: dict[str, str] = {}
    seen_name: dict[tuple[str, str], str] = {}

    for r in catalog_rows:
        rid = r["row_id"]
        sp = row_to_split[rid]
        c = comp_map[rid]
        if seen_comp.setdefault(c, sp) != sp:
            raise ValueError(f"Leakage: component {c} crosses splits!")
        if seen_label.setdefault(r["label"], sp) != sp:
            raise ValueError(f"Leakage: label {r['label']} crosses splits!")
        px = r.get("pixel_sha256", "")
        if px and seen_px.setdefault(px, sp) != sp:
            raise ValueError(f"Leakage: pixel_sha256 {px} crosses splits!")
        dh = r.get("near_hash", "")
        if dh and seen_dhash.setdefault(dh, sp) != sp:
            raise ValueError(f"Leakage: near_hash {dh} crosses splits!")
        nm = normalize_card_name(r.get("card_name", ""))
        if nm and len(nm) >= 3:
            key = (r["game"], nm)
            if seen_name.setdefault(key, sp) != sp:
                raise ValueError(f"Leakage: normalized card_name {key} crosses splits!")


def build_master_protocol_manifests(
    catalog_rows: list[dict[str, Any]],
    output_dir: Path,
    seed: int = SPLIT_SEED,
    n_unknown_val_per_game: int = 120,
    n_unknown_test_per_game: int = 120,
    n_known_val_per_game: int = 150,
    n_known_test_per_game: int = 150,
) -> dict[str, Any]:
    """Membangun dan menyimpan manifest protokol beku dengan isolasi ketat antara validasi dan pengujian.

    Jaminan utama:
    1. Protokol A (Franchise): train/val/test terpisah total berdasarkan komponen anti-leakage.
    2. Protokol D (Unknown Identity): 240 kartu val_unknown dan 240 kartu test_unknown diambil dari
       franchise_val/test dan dikeluarkan dari indeks identitas (sehingga tidak pernah dilihat
       baik oleh classifier Franchise maupun indeks Identity 35.007 kartu).
    3. Protokol B/E (Known Retrieval): val_known dan test_known diambil dari pool franchise_train
       dengan komponen yang juga saling terpisah.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    comp_map = build_leakage_groups(catalog_rows)
    row_to_split, split_stats = build_franchise_splits(catalog_rows, seed=seed)

    rng = Random(seed + 77)
    val_unknown_ids: set[str] = set()
    test_unknown_ids: set[str] = set()
    val_known_ids: set[str] = set()
    test_known_ids: set[str] = set()

    for game in GAMES:
        val_pool = [r["row_id"] for r in catalog_rows if r["game"] == game and row_to_split[r["row_id"]] == "val"]
        test_pool = [r["row_id"] for r in catalog_rows if r["game"] == game and row_to_split[r["row_id"]] == "test"]
        train_pool = [r["row_id"] for r in catalog_rows if r["game"] == game and row_to_split[r["row_id"]] == "train"]

        rng.shuffle(val_pool)
        rng.shuffle(test_pool)
        rng.shuffle(train_pool)

        vu = val_pool[:min(n_unknown_val_per_game, len(val_pool))]
        tu = test_pool[:min(n_unknown_test_per_game, len(test_pool))]
        val_unknown_ids.update(vu)
        test_unknown_ids.update(tu)

        # Known query pools drawn from franchise_train (guaranteed inside identity catalog, disjoint from val/test unknowns)
        # Keep components disjoint between val_known and test_known too!
        used_comps: set[str] = set()
        vk: list[str] = []
        tk: list[str] = []
        for rid in train_pool:
            c = comp_map[rid]
            if c in used_comps:
                continue
            used_comps.add(c)
            if len(vk) < n_known_val_per_game:
                vk.append(rid)
            elif len(tk) < n_known_test_per_game:
                tk.append(rid)
            else:
                break
        val_known_ids.update(vk)
        test_known_ids.update(tk)

    excluded_from_catalog = val_unknown_ids | test_unknown_ids

    # Double-check all disjointness invariants
    assert not (val_known_ids & test_known_ids)
    assert not (val_unknown_ids & test_unknown_ids)
    assert not (val_known_ids & excluded_from_catalog)
    assert not (test_known_ids & excluded_from_catalog)

    manifest_rows = []
    for idx, r in enumerate(catalog_rows):
        rid = r["row_id"]
        in_id_catalog = rid not in excluded_from_catalog
        id_role = "catalog_only"
        if rid in val_known_ids:
            id_role = "val_known"
        elif rid in test_known_ids:
            id_role = "test_known"
        elif rid in val_unknown_ids:
            id_role = "val_unknown_excluded"
        elif rid in test_unknown_ids:
            id_role = "test_unknown_excluded"
        manifest_rows.append({
            "catalog_idx": idx,
            "row_id": rid,
            "game": r["game"],
            "label": r["label"],
            "card_name": r.get("card_name", ""),
            "leakage_component": comp_map[rid],
            "franchise_split": row_to_split[rid],
            "in_identity_catalog": "1" if in_id_catalog else "0",
            "identity_eval_role": id_role,
        })

    write_csv(
        output_dir / "protocol_manifest.csv",
        manifest_rows,
        [
            "catalog_idx", "row_id", "game", "label", "card_name",
            "leakage_component", "franchise_split", "in_identity_catalog", "identity_eval_role",
        ],
    )

    summary = {
        "seed": seed,
        "total_audited_cards": len(catalog_rows),
        "franchise_splits": split_stats,
        "identity_catalog_size": sum(1 for r in manifest_rows if r["in_identity_catalog"] == "1"),
        "identity_excluded_unknown_total": len(excluded_from_catalog),
        "identity_eval_counts": dict(Counter((r["game"], r["identity_eval_role"]) for r in manifest_rows)),
        "supervised_k3_protocol_C": {
            "status": "unavailable_on_raw_kaggle_catalog",
            "reason": "Raw Kaggle datasets provide 1 single scan per canonical identity without multi-session capture groups.",
        },
        "invariants_verified": [
            "franchise_train_val_test_component_disjoint",
            "franchise_train_val_test_label_disjoint",
            "franchise_train_val_test_normalized_card_name_disjoint",
            "franchise_train_val_test_pixel_and_dhash_disjoint",
            "unknown_identities_excluded_from_identity_catalog_and_franchise_train",
            "val_known_and_test_known_component_disjoint",
        ],
    }
    # Convert tuple keys for JSON
    summary["identity_eval_counts"] = {f"{g}:{role}": n for (g, role), n in summary["identity_eval_counts"].items()}
    write_json(output_dir / "protocol_summary.json", summary)
    return summary


def ensure_user_query_templates(queries_dir: Path) -> dict[str, str]:
    """Create ready-to-use extended query manifests for real user-collected photos (never overwrites existing)."""
    queries_dir = Path(queries_dir)
    (queries_dir / "photos").mkdir(parents=True, exist_ok=True)
    templates = {
        "query_manifest_v2.csv": [
            "image_path", "expected_franchise", "true_card_id", "catalog_membership",
            "category", "capture_group", "source_provenance", "split", "independence_evidence", "notes",
        ],
        "unknown_manifest.csv": [
            "image_path", "expected_franchise", "card_name_note", "capture_group",
            "source_provenance", "split", "notes",
        ],
        "unsupported_manifest.csv": [
            "image_path", "actual_game_note", "capture_group", "source_provenance", "split", "notes",
        ],
        "noncard_manifest.csv": [
            "image_path", "object_description", "capture_group", "source_provenance", "split", "notes",
        ],
    }
    created: dict[str, str] = {}
    for filename, cols in templates.items():
        path = queries_dir / filename
        if not path.exists():
            write_csv(path, [], cols)
            created[filename] = "created"
        else:
            created[filename] = "preserved_existing"
    return created
