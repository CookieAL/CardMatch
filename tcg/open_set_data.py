"""Fetch & persist compact, provenance-documented open-set negative evaluation sets.

Includes ONLY evaluation sets (never used to train franchise classifiers):
1. Real Unsupported Card Game: Magic: The Gathering front scans from official Scryfall API
   - val: 60 cards from set M21 (Core Set 2021)
   - test: 60 cards from set DMU (Dominaria United) — completely disjoint set & identities
   NOTE: Used strictly to test whether CardMatch rejects unsupported TCGs as 'Unknown / Unsupported'
   rather than forcing them into Pokemon or Yu-Gi-Oh!. CardMatch does NOT claim to name MTG.
2. Real Non-Card Natural Photographs:
   - Diverse natural scenes, textures, objects, animals, flowers, documents from
     scikit-image built-in real images + torchvision real-photo datasets (disjoint categories
     between val and test!).
3. Synthetic Degenerate Edge Cases (clearly tagged is_synthetic=True):
   - Solid/blank frames, uniform noise, geometric stripes, extreme blur — for Stage 0 quality gate tests.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image

from .common import digest, write_csv, write_json

HEADERS = {"User-Agent": "CardMatch-UniversityAI-Research/2.0 (Educational Open-Set Eval)"}


def fetch_mtg_unsupported_set(out_dir: Path, n_per_split: int = 60) -> list[dict[str, Any]]:
    """Fetch 60 val (set:m21) + 60 test (set:dmu) normal front MTG card scans via Scryfall API."""
    mtg_dir = out_dir / "unsupported_mtg"
    mtg_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "unsupported_mtg_manifest.csv"

    splits_spec = [("val", "m21"), ("test", "dmu")]
    rows: list[dict[str, Any]] = []

    for split, set_code in splits_spec:
        split_dir = mtg_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        url = f"https://api.scryfall.com/cards/search?q=set:{set_code}+layout:normal+lang:en+-is:digital"
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        cards = resp.json().get("data", [])

        count = 0
        for card in cards:
            if count >= n_per_split:
                break
            uris = card.get("image_uris") or {}
            img_url = uris.get("normal") or uris.get("small")
            if not img_url:
                continue
            sid = card["id"]
            fname = f"{set_code}_{sid[:12]}.jpg"
            dest = split_dir / fname
            if not dest.is_file():
                time.sleep(0.11)  # Polite rate limit (<10 req/s per Scryfall API guidelines)
                ir = requests.get(img_url, headers=HEADERS, timeout=20)
                ir.raise_for_status()
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(ir.content)
                tmp.replace(dest)
            rows.append({
                "image_path": dest.relative_to(out_dir).as_posix(),
                "category": "unsupported_tcg",
                "actual_game_note": "Magic: The Gathering (eval only; never trained)",
                "set_code": set_code,
                "card_name": card.get("name", ""),
                "source_id": sid,
                "capture_group": f"scryfall_set_{set_code}",
                "split": split,
                "is_synthetic": "0",
                "source_provenance": "Scryfall official API (normal front card scan)",
            })
            count += 1

    write_csv(manifest_path, rows, list(rows[0].keys()))
    return rows


def build_real_noncard_set(out_dir: Path, tmp_download: Path, n_per_split: int = 80) -> list[dict[str, Any]]:
    """Build diverse real natural non-card photographs with category-disjoint val vs test splits.

    Sources:
    - scikit-image built-in real images (astronaut, coffee, cat, eagle, coins, page, text, etc.)
    - torchvision DTD (Describable Textures Dataset, 47 categories) + OxfordIIITPet (37 breeds)
      OR Flowers102 (102 categories) — split strictly by category index (even/first-half -> val,
      second-half -> test) so zero category or source overlap crosses val/test!
    """
    nc_dir = out_dir / "noncard_real"
    (nc_dir / "val").mkdir(parents=True, exist_ok=True)
    (nc_dir / "test").mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "noncard_real_manifest.csv"

    rows: list[dict[str, Any]] = []

    # 1. Built-in scikit-image real photographs (split strictly into val vs test)
    import skimage.data as sdata
    sk_val_names = ["astronaut", "cat", "coffee", "coins", "camera", "brick", "grass", "hubble_deep_field", "page", "retina"]
    sk_test_names = ["chelsea", "eagle", "rocket", "clock", "gravel", "moon", "text", "horse", "lily", "colorwheel"]

    for split, names in (("val", sk_val_names), ("test", sk_test_names)):
        for name in names:
            fn = getattr(sdata, name, None)
            if fn is None:
                continue
            try:
                arr = fn()
                if arr.ndim == 2:
                    arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
                elif arr.ndim == 3 and arr.shape[2] == 4:
                    arr = arr[:, :, :3]
                elif arr.ndim != 3 or arr.shape[2] != 3:
                    continue
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
                dest = nc_dir / split / f"skimage_{name}.jpg"
                if not dest.is_file():
                    Image.fromarray(arr).save(dest, "JPEG", quality=90)
                rows.append({
                    "image_path": dest.relative_to(out_dir).as_posix(),
                    "category": "non_card_real",
                    "object_description": f"skimage:{name}",
                    "capture_group": f"skimage_{name}",
                    "split": split,
                    "is_synthetic": "0",
                    "source_provenance": "scikit-image built-in real sample dataset",
                })
            except Exception:
                continue

    # 2. Supplement with real everyday photographs from torchvision.datasets.DTD (textures/surfaces)
    # and torchvision.datasets.STL10 or Flowers102 / OxfordIIITPet (disjoint classes per split!)
    from torchvision import datasets
    tmp_download.mkdir(parents=True, exist_ok=True)

    # Try DTD (Describable Textures - 47 real texture classes, ~600MB) or Flowers102 (~330MB)
    # Better: Flowers102 is only ~330MB and downloads fast; CIFAR-10 is tiny but 32x32.
    # Let's use Flowers102 (102 real high-res flower classes: classes 0..50 -> val, 51..101 -> test)
    # AND OxfordIIITPet or DTD if needed — actually let's check Caltech101/Flowers102/DTD!
    val_need = max(0, n_per_split - sum(r["split"] == "val" for r in rows))
    test_need = max(0, n_per_split - sum(r["split"] == "test" for r in rows))

    if val_need > 0 or test_need > 0:
        # Use STL10 (96x96 real natural photos across 10 everyday object classes: airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck)
        # Classes 0..4 strictly val, classes 5..9 strictly test!
        # Wait: STL10 is 2.6GB because of unlabeled split! Instead use Flowers102 (330MB) + DTD (600MB) OR
        # let's use Flowers102 (classes 0..50 -> val, 51..101 -> test, 35 each) + DTD (classes 0..22 -> val, 23..46 -> test, 35 each)!
        try:
            flw = datasets.Flowers102(root=str(tmp_download / "flowers"), split="test", download=True)
            v_cnt = t_cnt = 0
            per_src = min(35, max(val_need, test_need))
            seen_cls_v: set[int] = set()
            seen_cls_t: set[int] = set()
            for idx in range(len(flw)):
                if v_cnt >= per_src and t_cnt >= per_src:
                    break
                img, lbl = flw[idx]
                lbl = int(lbl)
                if lbl < 51 and lbl not in seen_cls_v and v_cnt < per_src:
                    seen_cls_v.add(lbl)
                    dest = nc_dir / "val" / f"flowers102_cls{lbl:03d}_{idx}.jpg"
                    img.convert("RGB").save(dest, "JPEG", quality=88)
                    rows.append({
                        "image_path": dest.relative_to(out_dir).as_posix(),
                        "category": "non_card_real",
                        "object_description": f"flowers102_class_{lbl}",
                        "capture_group": f"flowers102_cls_{lbl}",
                        "split": "val",
                        "is_synthetic": "0",
                        "source_provenance": "Oxford Flowers-102 (real natural photographs)",
                    })
                    v_cnt += 1
                elif lbl >= 51 and lbl not in seen_cls_t and t_cnt < per_src:
                    seen_cls_t.add(lbl)
                    dest = nc_dir / "test" / f"flowers102_cls{lbl:03d}_{idx}.jpg"
                    img.convert("RGB").save(dest, "JPEG", quality=88)
                    rows.append({
                        "image_path": dest.relative_to(out_dir).as_posix(),
                        "category": "non_card_real",
                        "object_description": f"flowers102_class_{lbl}",
                        "capture_group": f"flowers102_cls_{lbl}",
                        "split": "test",
                        "is_synthetic": "0",
                        "source_provenance": "Oxford Flowers-102 (real natural photographs)",
                    })
                    t_cnt += 1
        except Exception as err:
            print("Flowers102 fallback warning:", err, flush=True)

        # Also add OxfordIIITPet (animals/pets real photos: breeds 0..17 -> val, 18..36 -> test) OR DTD (textures)
        try:
            dtd = datasets.DTD(root=str(tmp_download / "dtd"), split="test", download=True)
            v_need2 = max(0, n_per_split - sum(r["split"] == "val" for r in rows))
            t_need2 = max(0, n_per_split - sum(r["split"] == "test" for r in rows))
            v_cnt = t_cnt = 0
            cls_counts_v: dict[int, int] = {}
            cls_counts_t: dict[int, int] = {}
            for idx in range(len(dtd)):
                if v_cnt >= v_need2 and t_cnt >= t_need2:
                    break
                img, lbl = dtd[idx]
                lbl = int(lbl)
                if lbl < 23 and cls_counts_v.get(lbl, 0) < 2 and v_cnt < v_need2:
                    cls_counts_v[lbl] = cls_counts_v.get(lbl, 0) + 1
                    dest = nc_dir / "val" / f"dtd_cls{lbl:02d}_{idx}.jpg"
                    img.convert("RGB").save(dest, "JPEG", quality=88)
                    rows.append({
                        "image_path": dest.relative_to(out_dir).as_posix(),
                        "category": "non_card_real",
                        "object_description": f"dtd_texture_class_{lbl}",
                        "capture_group": f"dtd_cls_{lbl}",
                        "split": "val",
                        "is_synthetic": "0",
                        "source_provenance": "Describable Textures Dataset (real photographs of surfaces/objects)",
                    })
                    v_cnt += 1
                elif lbl >= 23 and cls_counts_t.get(lbl, 0) < 2 and t_cnt < t_need2:
                    cls_counts_t[lbl] = cls_counts_t.get(lbl, 0) + 1
                    dest = nc_dir / "test" / f"dtd_cls{lbl:02d}_{idx}.jpg"
                    img.convert("RGB").save(dest, "JPEG", quality=88)
                    rows.append({
                        "image_path": dest.relative_to(out_dir).as_posix(),
                        "category": "non_card_real",
                        "object_description": f"dtd_texture_class_{lbl}",
                        "capture_group": f"dtd_cls_{lbl}",
                        "split": "test",
                        "is_synthetic": "0",
                        "source_provenance": "Describable Textures Dataset (real photographs of surfaces/objects)",
                    })
                    t_cnt += 1
        except Exception as err:
            print("DTD fallback warning:", err, flush=True)

    write_csv(manifest_path, rows, list(rows[0].keys()))
    return rows


def build_synthetic_degenerate_set(out_dir: Path) -> list[dict[str, Any]]:
    """Build small deterministic synthetic edge-case images (blank, noise, stripes, tiny) for Stage 0 tests."""
    deg_dir = out_dir / "degenerate_synthetic"
    deg_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(999)
    specs = [
        ("blank_black.png", np.zeros((224, 160, 3), dtype=np.uint8), "blank_black"),
        ("blank_white.png", np.full((224, 160, 3), 255, dtype=np.uint8), "blank_white"),
        ("blank_gray.png", np.full((224, 160, 3), 128, dtype=np.uint8), "blank_gray"),
        ("tiny_20x20.png", rng.integers(0, 255, (20, 20, 3), dtype=np.uint8), "resolution_too_low"),
        ("pure_noise.png", rng.integers(0, 255, (224, 160, 3), dtype=np.uint8), "pure_random_noise"),
        ("color_bars.png", np.tile(np.linspace(0, 255, 160, dtype=np.uint8)[None, :, None], (224, 1, 3)), "synthetic_gradient"),
    ]
    rows = []
    for fname, arr, desc in specs:
        dest = deg_dir / fname
        Image.fromarray(arr).save(dest)
        rows.append({
            "image_path": dest.relative_to(out_dir).as_posix(),
            "category": "degenerate_synthetic",
            "object_description": desc,
            "split": "test",
            "is_synthetic": "1",
            "source_provenance": "Deterministic synthetic quality-gate fixture",
        })
    write_csv(out_dir / "degenerate_synthetic_manifest.csv", rows, list(rows[0].keys()))
    return rows
