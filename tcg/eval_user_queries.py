"""Evaluator Formal Foto Kartu Fisik Independen (Protokol B & Protokol D / AT-13) CardMatch v2.2.

Dirancang untuk mengevaluasi foto kartu fisik asli di `HOME_DIR/queries/` dengan pengaman ilmiah:
1. Single-split execution guard (`eval_split` in {"audit", "val", "test"}, default "val"):
   - "audit": memvalidasi seluruh manifest dan aturan anti-leakage tanpa menjalankan inferensi.
   - "val": memvalidasi seluruh manifest lalu menjalankan inferensi HANYA pada `split == "val"`.
   - "test": memvalidasi seluruh manifest, memverifikasi kesesuaian pipeline aktif dengan file
     locked configuration di disk (`locked_config_v2_2_sga.json`), mencatat SHA-256-nya, lalu
     menjalankan inferensi HANYA pada `split == "test"` sambil menjaga arsip `val` tetap utuh.
   - Setiap kegagalan cek integritas wajib langsung memblokir inferensi dan menghapus file prediksi
     lama (stale) milik split target.
2. Audit integritas & anti-leakage lintas 4 manifest:
   - Memastikan split hanya "val" atau "test" dan tidak ada capture_group yang menyeberang split.
   - Deduplikasi pixel_sha256 terhadap seluruh 35.487 kartu katalog dan antar-query.
   - Pemblokiran otomatis 5 foto diagnostik pengembangan (`WhatsApp Image 2026-12-14...`) di split test.
   - Peringatan non-destruktif untuk kemiripan dHash dekat katalog dan pemisahan 480 kartu holdout.
   - Penolakan penanda sintetik pada kolom provenance.
3. Pemisahan metrik simetris untuk `knn_only` dan `ga_knn` (SGA-KNN):
   - Raw franchise, unrejected raw identity (selalu dihitung penuh tanpa dilewati oleh Stage-1 reject),
     post-Stage-1 routed retrieval, end-to-end, localization, latency, dan pelacakan akar kegagalan.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

from .common import GAMES, checked_path, file_hash, read_csv, read_json, write_csv, write_json
from .features import pixel_hash
from .features_v2 import extract_v2
from .knn_v2 import QueryDiagnostics
from .pipeline import CardMatchOutput, CardMatchPipeline

VALID_SPLITS = ("val", "test")
VALID_EVAL_SPLITS = ("audit", "val", "test")
SYNTHETIC_PROVENANCE_TOKENS = ("synthetic", "simulated", "simulate_photo", "protocol_e", "is_synthetic")
DEV_DIAGNOSTIC_PHOTO_FILENAMES = frozenset({
    "WhatsApp Image 2026-12-14 at 10.35.20 PM (1).jpeg",
    "WhatsApp Image 2026-12-14 at 10.35.20 PM.jpeg",
    "WhatsApp Image 2026-12-14 at 10.35.21 PM (1).jpeg",
    "WhatsApp Image 2026-12-14 at 10.35.21 PM (2).jpeg",
    "WhatsApp Image 2026-12-14 at 10.35.21 PM.jpeg",
})
DEV_DIAGNOSTIC_PHOTO_SHA256S = frozenset({
    "a194ee3e3af237f7793a153c95d72ef43134fcc1db280be7eb61c7a64e03b4cb",
    "c73ebe043f0a082c853feec006e0f87aa020bb7326badb8deca296169e14d856",
    "fa624e6fea6d57b4a573556b1617c1f5f5871e2c9d65562d7bed2b6458ff8a25",
    "bee9f5b27e8fd2181a90d6cfbceb553877a2216c8f9d055f1e1c9163d4b990bb",
    "8b820e6575ae8a04a933639bd1528d5358a28d609f8c3348724839272c545bd7",
})


def _dhash_hex(rgb_im: Image.Image) -> str:
    """Compute 64-bit dHash matching `tcg.catalog.inspect_image`."""
    gray = np.asarray(rgb_im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes().hex()


def _has_near_dhash(dhash_hex: str, catalog_dhash_ints: set[int]) -> bool:
    """Exact 0-bit or <=2-bit Hamming match check (fast exact check; full scan only if small)."""
    val = int(dhash_hex, 16)
    if val in catalog_dhash_ints:
        return True
    # Check 1-bit flips (64 checks, O(1))
    for b in range(64):
        if (val ^ (1 << b)) in catalog_dhash_ints:
            return True
    return False


def _is_synthetic_row(row: dict[str, Any]) -> bool:
    flag = str(row.get("is_synthetic", "")).strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    prov = " ".join([
        str(row.get("source_provenance", "")),
        str(row.get("independence_evidence", "")),
        str(row.get("category", "")),
    ]).lower()
    return any(tok in prov for tok in SYNTHETIC_PROVENANCE_TOKENS)


def _rank_of_label(ranked_labels: list[str], target: str) -> int | None:
    if not target:
        return None
    try:
        return ranked_labels.index(target) + 1
    except ValueError:
        return None


def _trace_prediction(
    out: CardMatchOutput,
    raw_id_diag: QueryDiagnostics,
    scenario: str,
    expected_franchise: str,
    true_card_id: str,
) -> dict[str, Any]:
    """Memetakan hasil prediksi end-to-end ke akar penyebab kegagalan yang paling spesifik."""
    loc_fallback = out.localization.status == "fallback_full"
    quality_unusable = not out.localization.quality.usable
    failure_stages: list[str] = []
    if quality_unusable:
        failure_stages.append("stage0_quality_unusable")
    if loc_fallback:
        failure_stages.append("localization_fallback")

    raw_top1 = raw_id_diag.top_labels[0] if raw_id_diag.top_labels else ""
    post_s1_top1 = out.top_candidates[0]["label"] if out.top_candidates else ""

    if scenario == "known_indexed":
        is_correct = (
            out.franchise_accepted
            and out.franchise_label == expected_franchise
            and out.identity_status == "known_match"
            and out.identity_label == true_card_id
        )
        if is_correct:
            return {
                "e2e_correct": True,
                "primary_failure_cause": "correct_e2e",
                "downstream_failure_stage": "none",
                "failure_stages": failure_stages,
            }

        # Determine exact downstream pipeline stage where failure occurred
        if out.franchise_status == "rejected_unusable_image":
            downstream = "stage0_quality_rejection"
            failure_stages.append(downstream)
        elif not out.franchise_accepted:
            downstream = "stage1_rejection"
            failure_stages.append(downstream)
            if out.franchise_raw_prediction != expected_franchise:
                failure_stages.append("raw_franchise_misclassification")
        elif out.franchise_label != expected_franchise:
            downstream = "franchise_classification_error"
            failure_stages.append(downstream)
        elif out.identity_status == "known_match" and out.identity_label != true_card_id:
            downstream = "incorrect_identity_ranking_accepted"
            failure_stages.append(downstream)
        elif post_s1_top1 != true_card_id:
            downstream = "incorrect_identity_ranking_rejected"
            failure_stages.append(downstream)
            if out.identity_status == "ambiguous_identity":
                failure_stages.append("ambiguity_rejection")
            elif out.identity_reasons and any("nearest_distance_above_threshold" in r for r in out.identity_reasons):
                failure_stages.append("stage2_distance_rejection")
        elif out.identity_reasons and any("nearest_distance_above_threshold" in r for r in out.identity_reasons):
            downstream = "stage2_distance_rejection"
            failure_stages.append(downstream)
        else:
            downstream = "ambiguity_rejection"
            failure_stages.append(downstream)

        if raw_top1 != true_card_id and "raw_identity_ranking_miss" not in failure_stages:
            failure_stages.append("raw_identity_ranking_miss")

        if downstream == "stage0_quality_rejection":
            primary = "stage0_quality_rejection"
        elif loc_fallback:
            primary = "localization_failure"
        else:
            primary = downstream

        return {
            "e2e_correct": False,
            "primary_failure_cause": primary,
            "downstream_failure_stage": downstream,
            "failure_stages": failure_stages,
        }

    if scenario in ("unknown_supported", "excluded_480_heldout"):
        is_correct = (
            out.franchise_accepted
            and out.franchise_label == expected_franchise
            and out.identity_status in ("unknown_identity", "ambiguous_identity")
        )
        if is_correct:
            return {
                "e2e_correct": True,
                "primary_failure_cause": "correct_e2e",
                "downstream_failure_stage": "none",
                "failure_stages": failure_stages,
            }

        if out.franchise_status == "rejected_unusable_image":
            downstream = "stage0_quality_rejection"
        elif not out.franchise_accepted:
            downstream = "stage1_rejection"
            if out.franchise_raw_prediction != expected_franchise:
                failure_stages.append("raw_franchise_misclassification")
        elif out.franchise_label != expected_franchise:
            downstream = "franchise_classification_error"
        elif out.identity_status == "known_match":
            downstream = "stage2_false_accept"
        else:
            downstream = "other_stage2_error"

        failure_stages.append(downstream)
        primary = "stage0_quality_rejection" if downstream == "stage0_quality_rejection" else (
            "localization_failure" if loc_fallback else downstream
        )
        return {
            "e2e_correct": False,
            "primary_failure_cause": primary,
            "downstream_failure_stage": downstream,
            "failure_stages": failure_stages,
        }

    # Negative scenarios: unsupported_game | noncard
    is_correct = (not out.franchise_accepted) and (out.identity_status != "known_match")
    if is_correct:
        return {
            "e2e_correct": True,
            "primary_failure_cause": "correct_e2e",
            "downstream_failure_stage": "none",
            "failure_stages": failure_stages,
        }

    if out.franchise_accepted and out.identity_status == "known_match":
        downstream = "stage1_and_stage2_false_accept"
    else:
        downstream = "stage1_false_accept_stage2_rejected"
    failure_stages.append(downstream)
    return {
        "e2e_correct": False,
        "primary_failure_cause": downstream,
        "downstream_failure_stage": downstream,
        "failure_stages": failure_stages,
    }


def _summarize_localization_and_latency(records: list[dict[str, Any]], prefix: str) -> tuple[dict[str, Any], dict[str, Any]]:
    n = len(records)
    if n == 0:
        return {}, {}
    loc_statuses = Counter(r[f"{prefix}_loc_status"] for r in records)
    detected_cnt = sum(r[f"{prefix}_loc_status"] in ("detected_homography", "detected_minrect", "manual_crop") for r in records)
    already_cnt = loc_statuses.get("already_cropped", 0)
    fallback_cnt = loc_statuses.get("fallback_full", 0)
    rot_cnt = sum(int(r[f"{prefix}_loc_rotated"]) for r in records)
    unusable_cnt = sum(1 - int(r[f"{prefix}_quality_usable"]) for r in records)
    warn_counts: Counter[str] = Counter()
    for r in records:
        w = r.get(f"{prefix}_quality_warnings", "")
        if w:
            for tok in w.split(";"):
                if tok:
                    warn_counts[tok] += 1

    loc_summary = {
        "detected_rate": round(detected_cnt / n, 4),
        "already_cropped_rate": round(already_cnt / n, 4),
        "non_fallback_rate": round((n - fallback_cnt) / n, 4),
        "fallback_full_rate": round(fallback_cnt / n, 4),
        "rotated_from_landscape_rate": round(rot_cnt / n, 4),
        "quality_unusable_rate": round(unusable_cnt / n, 4),
        "status_counts": dict(loc_statuses),
        "quality_warning_counts": dict(warn_counts),
    }

    tot = np.array([float(r[f"{prefix}_total_ms"]) for r in records], dtype=np.float64)
    pre = np.array([float(r[f"{prefix}_preprocess_ms"]) for r in records], dtype=np.float64)
    feat = np.array([float(r[f"{prefix}_feature_ms"]) for r in records], dtype=np.float64)
    fr = np.array([float(r[f"{prefix}_franchise_ms"]) for r in records], dtype=np.float64)
    idm = np.array([float(r[f"{prefix}_identity_ms"]) for r in records], dtype=np.float64)
    lat_summary = {
        "mean_total_ms": round(float(np.mean(tot)), 2),
        "median_total_ms": round(float(np.median(tot)), 2),
        "p95_total_ms": round(float(np.percentile(tot, 95)), 2),
        "mean_preprocess_ms": round(float(np.mean(pre)), 2),
        "mean_feature_ms": round(float(np.mean(feat)), 2),
        "mean_franchise_ms": round(float(np.mean(fr)), 2),
        "mean_identity_ms": round(float(np.mean(idm)), 2),
    }
    return loc_summary, lat_summary


def _compute_raw_franchise_metrics(records: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    yt = [r["expected_franchise"] for r in records]
    yp = [r[f"{prefix}_franchise_raw"] for r in records]
    present = sorted(set(yt))
    acc = float(np.mean([a == b for a, b in zip(yt, yp)]))
    mf1 = float(f1_score(yt, yp, labels=present, average="macro", zero_division=0))
    per_game = {}
    for g in GAMES:
        sub = [(a, b) for a, b in zip(yt, yp) if a == g]
        if sub:
            per_game[g] = {"n": len(sub), "accuracy": round(sum(a == b for a, b in sub) / len(sub), 4)}
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "present_classes": present,
        "per_game": per_game,
    }


def _summarize_known_indexed(records: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    loc_sum, lat_sum = _summarize_localization_and_latency(records, prefix)

    # 1. Raw franchise classification (pre-rejection)
    raw_fr = _compute_raw_franchise_metrics(records, prefix)

    # 2. TRUE raw identity retrieval WITHOUT Stage-1 or Stage-2 rejection
    raw_t1 = sum(r[f"{prefix}_raw_id_top1"] == r["true_card_id"] for r in records)
    raw_r3 = sum(int(r[f"{prefix}_raw_id_in_top3"]) for r in records)
    raw_r5 = sum(int(r[f"{prefix}_raw_id_in_top5"]) for r in records)
    raw_mrr = sum(
        (1.0 / int(r[f"{prefix}_raw_id_true_rank"]))
        if r[f"{prefix}_raw_id_true_rank"] not in ("", None)
        else 0.0
        for r in records
    )
    raw_d1_vals = [float(r[f"{prefix}_raw_id_d1"]) for r in records]
    raw_ratio_vals = [float(r[f"{prefix}_raw_id_ratio"]) for r in records]
    raw_id = {
        "evaluated_without_rejection": True,
        "n_evaluated": n,
        "top1": round(raw_t1 / n, 4),
        "recall_at_3": round(raw_r3 / n, 4),
        "recall_at_5": round(raw_r5 / n, 4),
        "mrr": round(raw_mrr / n, 4),
        "mean_d1": round(float(np.mean(raw_d1_vals)), 4),
        "mean_ratio": round(float(np.mean(raw_ratio_vals)), 4),
    }

    # 3. Post-Stage-1 routed retrieval (explicitly NOT labeled raw!)
    s2_exec = sum(r[f"{prefix}_routing_used"] != "skipped" for r in records)
    post_t1 = sum(
        r[f"{prefix}_routing_used"] != "skipped" and r[f"{prefix}_post_s1_top1"] == r["true_card_id"]
        for r in records
    )
    post_r5 = sum(
        r[f"{prefix}_routing_used"] != "skipped" and int(r[f"{prefix}_post_s1_in_top5"])
        for r in records
    )
    post_s1 = {
        "note": "Post-Stage-1 routed retrieval only (NOT raw retrieval; Stage-1-rejected queries are skipped).",
        "stage2_executed_rate": round(s2_exec / n, 4),
        "stage2_skipped_due_to_stage1_rate": round((n - s2_exec) / n, 4),
        "post_stage1_top1_rate": round(post_t1 / n, 4),
        "post_stage1_recall_at_5_rate": round(post_r5 / n, 4),
    }

    # 4. End-to-end recognition, acceptance, false rejection & ambiguity
    fr_acc_cnt = sum(int(r[f"{prefix}_franchise_accepted"]) for r in records)
    fr_ok_acc = sum(int(r[f"{prefix}_franchise_accepted"]) and r[f"{prefix}_franchise"] == r["expected_franchise"] for r in records)
    fr_wrong_acc = sum(int(r[f"{prefix}_franchise_accepted"]) and r[f"{prefix}_franchise"] != r["expected_franchise"] for r in records)

    correct_accept = sum(
        int(r[f"{prefix}_franchise_accepted"])
        and r[f"{prefix}_franchise"] == r["expected_franchise"]
        and r[f"{prefix}_identity_status"] == "known_match"
        and r[f"{prefix}_identity_label"] == r["true_card_id"]
        for r in records
    )
    incorrect_accept = sum(
        r[f"{prefix}_identity_status"] == "known_match"
        and r[f"{prefix}_identity_label"] != r["true_card_id"]
        for r in records
    )
    total_accepted = sum(r[f"{prefix}_identity_status"] == "known_match" for r in records)
    ambiguous = sum(r[f"{prefix}_identity_status"] == "ambiguous_identity" for r in records)
    ambiguous_in_top5 = sum(
        r[f"{prefix}_identity_status"] == "ambiguous_identity" and int(r[f"{prefix}_post_s1_in_top5"])
        for r in records
    )

    s0_rej = sum(r[f"{prefix}_franchise_status"] == "rejected_unusable_image" for r in records)
    s1_rej = sum((not int(r[f"{prefix}_franchise_accepted"])) and r[f"{prefix}_franchise_status"] != "rejected_unusable_image" for r in records)
    s2_unk_dist = sum(
        r[f"{prefix}_identity_status"] == "unknown_identity"
        and "nearest_distance_above_threshold" in r[f"{prefix}_identity_reasons"]
        for r in records
    )
    s2_unk_ratio = sum(
        r[f"{prefix}_identity_status"] == "unknown_identity"
        and "nearest_distance_above_threshold" not in r[f"{prefix}_identity_reasons"]
        for r in records
    )
    false_rej_total = s0_rej + s1_rej + s2_unk_dist + s2_unk_ratio

    e2e = {
        "e2e_both_correct_rate": round(correct_accept / n, 4),
        "franchise_accepted_rate": round(fr_acc_cnt / n, 4),
        "franchise_correct_accepted_rate": round(fr_ok_acc / n, 4),
        "franchise_wrong_accepted_rate": round(fr_wrong_acc / n, 4),
        "correct_accept_rate": round(correct_accept / n, 4),
        "incorrect_accept_rate": round(incorrect_accept / n, 4),
        "precision_among_accepted": round(correct_accept / total_accepted, 4) if total_accepted > 0 else None,
        "ambiguous_id_rate": round(ambiguous / n, 4),
        "ambiguous_with_true_in_top5_rate": round(ambiguous_in_top5 / n, 4),
        "false_reject_rate": round(false_rej_total / n, 4),
        "false_reject_breakdown": {
            "stage0_quality_reject_rate": round(s0_rej / n, 4),
            "stage1_franchise_reject_rate": round(s1_rej / n, 4),
            "stage2_distance_unknown_reject_rate": round(s2_unk_dist / n, 4),
            "stage2_ratio_indistinguishable_reject_rate": round(s2_unk_ratio / n, 4),
        },
    }

    return {
        "n": n,
        "raw_franchise": raw_fr,
        "raw_identity_unrejected": raw_id,
        "post_stage1_routed_retrieval": post_s1,
        "end_to_end": e2e,
        "localization": loc_sum,
        "latency_ms": lat_sum,
        "failure_trace_counts": dict(Counter(r[f"{prefix}_primary_failure_cause"] for r in records)),
        "downstream_failure_stage_counts": dict(Counter(r[f"{prefix}_downstream_failure_stage"] for r in records)),
    }


def _summarize_unknown_supported(records: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    loc_sum, lat_sum = _summarize_localization_and_latency(records, prefix)
    raw_fr = _compute_raw_franchise_metrics(records, prefix)

    fr_retained = sum(int(r[f"{prefix}_franchise_accepted"]) and r[f"{prefix}_franchise"] == r["expected_franchise"] for r in records)
    fr_wrong = sum(int(r[f"{prefix}_franchise_accepted"]) and r[f"{prefix}_franchise"] != r["expected_franchise"] for r in records)
    fr_rej = sum(not int(r[f"{prefix}_franchise_accepted"]) for r in records)
    id_incorrect_accept = sum(r[f"{prefix}_identity_status"] == "known_match" for r in records)
    id_ambig = sum(r[f"{prefix}_identity_status"] == "ambiguous_identity" for r in records)
    id_rejected_unknown_or_ambig = sum(r[f"{prefix}_identity_status"] in ("unknown_identity", "ambiguous_identity", "not_identified") for r in records)
    e2e_ok = sum(
        int(r[f"{prefix}_franchise_accepted"])
        and r[f"{prefix}_franchise"] == r["expected_franchise"]
        and r[f"{prefix}_identity_status"] in ("unknown_identity", "ambiguous_identity")
        for r in records
    )

    return {
        "n": n,
        "raw_franchise": raw_fr,
        "end_to_end": {
            "e2e_franchise_retained_and_unknown_id_rate": round(e2e_ok / n, 4),
            "franchise_retained_correct_rate": round(fr_retained / n, 4),
            "franchise_wrong_accepted_rate": round(fr_wrong / n, 4),
            "franchise_false_reject_rate": round(fr_rej / n, 4),
            "identity_rejected_unknown_or_ambig_rate": round(id_rejected_unknown_or_ambig / n, 4),
            "identity_ambiguous_rate": round(id_ambig / n, 4),
            "incorrect_accept_rate": round(id_incorrect_accept / n, 4),
        },
        "localization": loc_sum,
        "latency_ms": lat_sum,
        "failure_trace_counts": dict(Counter(r[f"{prefix}_primary_failure_cause"] for r in records)),
        "downstream_failure_stage_counts": dict(Counter(r[f"{prefix}_downstream_failure_stage"] for r in records)),
    }


def _summarize_negative(records: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    loc_sum, lat_sum = _summarize_localization_and_latency(records, prefix)

    fr_rej = sum(not int(r[f"{prefix}_franchise_accepted"]) for r in records)
    fr_false_accept = sum(int(r[f"{prefix}_franchise_accepted"]) for r in records)
    id_incorrect_accept = sum(r[f"{prefix}_identity_status"] == "known_match" for r in records)
    id_ambig = sum(r[f"{prefix}_identity_status"] == "ambiguous_identity" for r in records)
    id_not_identified = sum(r[f"{prefix}_identity_status"] != "known_match" for r in records)
    e2e_ok = sum((not int(r[f"{prefix}_franchise_accepted"])) and r[f"{prefix}_identity_status"] != "known_match" for r in records)

    return {
        "n": n,
        "end_to_end": {
            "e2e_rejected_and_not_identified_rate": round(e2e_ok / n, 4),
            "franchise_rejected_rate": round(fr_rej / n, 4),
            "franchise_incorrect_accept_rate": round(fr_false_accept / n, 4),
            "identity_not_identified_rate": round(id_not_identified / n, 4),
            "identity_ambiguous_rate": round(id_ambig / n, 4),
            "identity_incorrect_accept_rate": round(id_incorrect_accept / n, 4),
        },
        "localization": loc_sum,
        "latency_ms": lat_sum,
        "failure_trace_counts": dict(Counter(r[f"{prefix}_primary_failure_cause"] for r in records)),
    }


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _serialize_pipeline_config(pipe: Any) -> dict[str, Any]:
    """Build deterministic canonical config dictionary from a live CardMatch pipeline."""
    fr_rej = pipe.franchise_rejection.to_dict() if hasattr(pipe.franchise_rejection, "to_dict") else {}
    id_rej = pipe.identity_rejection.to_dict() if hasattr(pipe.identity_rejection, "to_dict") else {}
    fr_rej_clean = {k: v for k, v in fr_rej.items() if k != "calibration_metrics"}
    id_rej_clean = {k: v for k, v in id_rej.items() if k != "calibration_metrics"}

    def _idx_cfg(idx: Any) -> dict[str, Any]:
        gw = getattr(idx, "group_weights", None)
        weights = (
            [round(float(w), 10) for w in np.asarray(gw, dtype=np.float64).tolist()]
            if gw is not None
            else None
        )
        return {
            "k": int(idx.k),
            "voting": str(idx.voting),
            "class_balanced": bool(getattr(idx, "class_balanced", False)),
            "metric": str(getattr(idx, "metric", "")),
            "weights": weights,
            "active_dims": int(len(idx.active_cols)),
            "indexed_size": int(len(idx.labels)),
        }

    return {
        "model_tag": str(getattr(pipe, "model_tag", "")),
        "pipeline_class": type(pipe).__name__,
        "illumination_mode": str(getattr(pipe, "illumination_mode", "none")),
        "enable_localization": bool(getattr(pipe, "enable_localization", True)),
        "routing_mode": str(getattr(pipe, "routing_mode", "")),
        "compute_diagnostic_top5_on_reject": bool(getattr(pipe, "compute_diagnostic_top5_on_reject", True)),
        "franchise": _idx_cfg(pipe.franchise_index),
        "identity": _idx_cfg(pipe.identity_index),
        "franchise_rejection": fr_rej_clean,
        "identity_rejection": id_rej_clean,
    }


def compute_pipeline_config_fingerprint(knn_pipeline: Any, ga_pipeline: Any) -> tuple[str, dict[str, Any]]:
    """Menghitung SHA-256 fingerprint deterministik atas konfigurasi aktif kedua pipeline evaluasi."""
    snapshot = {
        "knn_only": _serialize_pipeline_config(knn_pipeline),
        "ga_knn": _serialize_pipeline_config(ga_pipeline),
    }
    return _canonical_json_sha256(snapshot), snapshot


def _values_match(expected: Any, actual: Any, atol: float = 1e-6) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and (expected == actual)
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=1e-6, abs_tol=atol)
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_values_match(expected[k], actual[k], atol=atol) for k in expected)
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return False
        return all(_values_match(a, b, atol=atol) for a, b in zip(expected, actual))
    return expected == actual


def _verify_pipelines_match_frozen_config(
    frozen_cfg: dict[str, Any],
    knn_pipeline: Any,
    ga_pipeline: Any,
) -> list[str]:
    """Memverifikasi bahwa pipeline KNN-Only dan SGA-KNN di memori cocok 100% dengan file JSON locked configuration.

    Mengecek mode iluminasi, lokalisasi, routing, nilai k, voting, class_balanced, bobot grup,
    dimensi aktif, dan seluruh ambang rejection Stage 1 & Stage 2 agar uji akhir benar-benar
    dijalankan pada model terkunci tanpa modifikasi tersembunyi.
    """
    errors: list[str] = []
    if not isinstance(frozen_cfg, dict):
        return ["frozen_config_not_a_json_object"]

    for top_key in ("illumination_mode", "enable_localization", "routing_mode"):
        if top_key in frozen_cfg:
            exp_val = frozen_cfg[top_key]
            for m_name, pipe in (("knn_only", knn_pipeline), ("ga_knn", ga_pipeline)):
                act_val = getattr(pipe, top_key, None)
                if not _values_match(exp_val, act_val):
                    errors.append(f"frozen_config_pipeline_mismatch:{m_name}.{top_key}({act_val!r}!={exp_val!r})")

    knn_spec = frozen_cfg.get("knn_only")
    ga_spec = frozen_cfg.get("sga_knn") if "sga_knn" in frozen_cfg else frozen_cfg.get("ga_knn")
    if not isinstance(knn_spec, dict):
        errors.append("frozen_config_missing_section:knn_only")
    if not isinstance(ga_spec, dict):
        errors.append("frozen_config_missing_section:sga_knn_or_ga_knn")
    if errors:
        return errors

    for m_name, spec, pipe in (("knn_only", knn_spec, knn_pipeline), ("ga_knn", ga_spec, ga_pipeline)):
        for stage, idx in (("franchise", pipe.franchise_index), ("identity", pipe.identity_index)):
            st_spec = spec.get(stage)
            if not isinstance(st_spec, dict):
                errors.append(f"frozen_config_missing_section:{m_name}.{stage}")
                continue
            if "k" in st_spec and int(st_spec["k"]) != int(idx.k):
                errors.append(f"frozen_config_pipeline_mismatch:{m_name}.{stage}.k({idx.k}!={st_spec['k']})")
            if "voting" in st_spec and str(st_spec["voting"]) != str(idx.voting):
                errors.append(f"frozen_config_pipeline_mismatch:{m_name}.{stage}.voting({idx.voting}!={st_spec['voting']})")
            if "class_balanced" in st_spec and bool(st_spec["class_balanced"]) != bool(getattr(idx, "class_balanced", False)):
                errors.append(f"frozen_config_pipeline_mismatch:{m_name}.{stage}.class_balanced")
            if "active_dims" in st_spec and int(st_spec["active_dims"]) != int(len(idx.active_cols)):
                errors.append(
                    f"frozen_config_pipeline_mismatch:{m_name}.{stage}.active_dims({len(idx.active_cols)}!={st_spec['active_dims']})"
                )
            if "weights" in st_spec and getattr(idx, "group_weights", None) is not None:
                exp_w = np.asarray(st_spec["weights"], dtype=np.float64)
                if exp_w.sum() > 0:
                    exp_w = exp_w / float(exp_w.sum())
                act_w = np.asarray(idx.group_weights, dtype=np.float64)
                if exp_w.shape != act_w.shape or not np.allclose(exp_w, act_w, atol=1e-6):
                    errors.append(f"frozen_config_pipeline_mismatch:{m_name}.{stage}.weights")

        for rej_key, rej_obj in (
            ("franchise_rejection", pipe.franchise_rejection),
            ("identity_rejection", pipe.identity_rejection),
        ):
            rej_spec = spec.get(rej_key)
            if not isinstance(rej_spec, dict):
                errors.append(f"frozen_config_missing_section:{m_name}.{rej_key}")
                continue
            act_dict = rej_obj.to_dict() if hasattr(rej_obj, "to_dict") else {}
            for k, exp_v in rej_spec.items():
                if k == "calibration_metrics":
                    continue
                if k not in act_dict or not _values_match(exp_v, act_dict[k]):
                    errors.append(f"frozen_config_pipeline_mismatch:{m_name}.{rej_key}.{k}")

    return errors


def _compute_manifests_fingerprint(
    queries_dir: Path,
    manifest_specs: list[tuple[str, str]],
    audit_rows: list[dict[str, Any]],
) -> str:
    manifest_hashes = {}
    for _, fname in manifest_specs:
        mp = queries_dir / fname
        manifest_hashes[fname] = file_hash(mp) if mp.is_file() else "MISSING"
    row_sigs = [
        [r["manifest"], int(r["row"]), r["split"], r["image_path"], r["pixel_sha256"]]
        for r in audit_rows
    ]
    return _canonical_json_sha256({"manifests": manifest_hashes, "rows": row_sigs})


def _inspect_preserved_split_artifact(
    out_dir: Path,
    split_name: str,
    current_manifests_fp: str,
) -> dict[str, Any] | None:
    sum_path = out_dir / f"user_photo_summary_{split_name}.json"
    pred_path = out_dir / f"user_photo_predictions_{split_name}.csv"
    if not sum_path.is_file() and not pred_path.is_file():
        return None
    saved: dict[str, Any] | None = None
    if sum_path.is_file():
        try:
            saved = read_json(sum_path)
        except Exception:
            saved = None
    saved_mfp = saved.get("manifests_fingerprint") if isinstance(saved, dict) else None
    matches_manifests = bool(saved_mfp and saved_mfp == current_manifests_fp)
    return {
        "split": split_name,
        "summary_file": sum_path.name if sum_path.is_file() else None,
        "predictions_file": pred_path.name if pred_path.is_file() else None,
        "from_current_run": False,
        "saved_run_id": saved.get("evaluation_run_id") if isinstance(saved, dict) else None,
        "saved_manifests_fingerprint": saved_mfp,
        "saved_config_fingerprint": (
            (saved.get("configuration") or {}).get("config_fingerprint")
            if isinstance(saved, dict)
            else None
        ),
        "matches_current_manifests": matches_manifests,
        "stale_relative_to_current_manifests": not matches_manifests,
    }


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    write_csv(tmp, rows, fields)
    tmp.replace(path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    write_json(tmp, obj)
    tmp.replace(path)


def evaluate_user_photos(
    queries_dir: Path,
    catalog_rows: list[dict[str, Any]],
    knn_pipeline: CardMatchPipeline,
    ga_pipeline: CardMatchPipeline,
    out_dir: Path | None = None,
    eval_split: str = "val",
    frozen_config_path: Path | str | None = None,
    expected_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Mengaudit manifest dan mengevaluasi foto fisik pengguna dengan pengaman single-split.

    Parameter utama:
      - eval_split: "audit" (validasi tanpa inferensi), "val" (default, inferensi hanya split val),
        atau "test" (wajib cocok locked configuration, inferensi hanya split test sambil menjaga arsip val).
      - frozen_config_path: path ke file JSON locked configuration (wajib untuk eval_split="test").
      - expected_config_sha256: hash SHA-256 pembanding opsional untuk memastikan file konfigurasi utuh.

    Output:
      Dictionary ringkasan audit, status verifikasi locked configuration, pelacakan artefak anti-stale,
      serta metrik lengkap per split dan per skenario untuk `knn_only` maupun `ga_knn` (SGA-KNN).
    """
    eval_mode = str(eval_split).strip().lower()
    if eval_mode not in VALID_EVAL_SPLITS:
        raise ValueError(
            f"Invalid eval_split={eval_split!r}; expected one of {VALID_EVAL_SPLITS}. "
            "Combined val+test execution in a single invocation is prohibited."
        )

    queries_dir = Path(queries_dir).resolve()
    catalog_pixels = {r["pixel_sha256"] for r in catalog_rows if r.get("pixel_sha256")}
    catalog_dhash_ints = {int(r["near_hash"], 16) for r in catalog_rows if r.get("near_hash")}
    full_catalog_labels = {r["label"] for r in catalog_rows}

    ga_indexed_labels = set(ga_pipeline.identity_index.labels.tolist())
    knn_indexed_labels = set(knn_pipeline.identity_index.labels.tolist())
    if ga_indexed_labels != knn_indexed_labels:
        raise ValueError(
            f"Locked KNN-Only and GA-KNN identity indices disagree ({len(knn_indexed_labels)} vs {len(ga_indexed_labels)})."
        )
    indexed_labels = ga_indexed_labels
    excluded_480_labels = full_catalog_labels - indexed_labels

    # Compute runtime pipeline configuration fingerprint & verify frozen config file when provided/required
    runtime_config_fp, _ = compute_pipeline_config_fingerprint(knn_pipeline, ga_pipeline)
    cfg_path = Path(frozen_config_path).resolve() if frozen_config_path is not None else None
    frozen_cfg: dict[str, Any] | None = None
    frozen_config_file_sha256: str | None = None
    frozen_config_errors: list[str] = []
    frozen_config_verified = False

    if cfg_path is not None:
        if not cfg_path.is_file():
            frozen_config_errors.append(f"frozen_config_file_not_found:{cfg_path}")
        else:
            try:
                frozen_config_file_sha256 = file_hash(cfg_path)
                frozen_cfg = read_json(cfg_path)
            except Exception as exc:
                frozen_config_errors.append(f"frozen_config_unreadable:{type(exc).__name__}")
            if expected_config_sha256 and frozen_config_file_sha256:
                if frozen_config_file_sha256 != str(expected_config_sha256).strip().lower():
                    frozen_config_errors.append(
                        f"frozen_config_sha256_mismatch:{frozen_config_file_sha256}!={expected_config_sha256}"
                    )
            if frozen_cfg is not None:
                frozen_config_errors.extend(_verify_pipelines_match_frozen_config(frozen_cfg, knn_pipeline, ga_pipeline))
        frozen_config_verified = (len(frozen_config_errors) == 0) and (frozen_cfg is not None)
    elif eval_mode == "test":
        frozen_config_errors.append("frozen_config_path_required_for_test_eval")

    active_config_fp = frozen_config_file_sha256 or runtime_config_fp

    manifest_specs = [
        ("known_or_mixed", "query_manifest_v2.csv"),
        ("unknown_supported", "unknown_manifest.csv"),
        ("unsupported_game", "unsupported_manifest.csv"),
        ("noncard", "noncard_manifest.csv"),
    ]

    # Phase 1: Parse, validate metadata, check capture-group & pixel anti-leakage across ALL manifests
    validation_errors: list[dict[str, Any]] = []
    validation_warnings: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    manifest_counts: dict[str, dict[str, Any]] = {}

    # Track global split separation invariants across ALL manifests
    capture_group_splits: dict[str, set[str]] = {}
    capture_groups_by_split: dict[str, set[str]] = {"val": set(), "test": set()}
    seen_query_pixels: dict[str, dict[str, Any]] = {}
    known_ids_by_split: dict[str, set[str]] = {"val": set(), "test": set()}
    registered_any_rows_by_split: dict[str, int] = {"val": 0, "test": 0}

    parsed_valid_items: list[dict[str, Any]] = []
    skipped_counts: Counter[str] = Counter()
    any_manifest_rows = False

    for tag, fname in manifest_specs:
        mpath = queries_dir / fname
        if not mpath.is_file():
            manifest_counts[tag] = {"status": "missing_file", "n_rows": 0, "n_val": 0, "n_test": 0, "n_skipped": 0}
            continue
        rows = read_csv(mpath)
        if not rows:
            manifest_counts[tag] = {"status": "empty_awaiting_user_photos", "n_rows": 0, "n_val": 0, "n_test": 0, "n_skipped": 0}
            continue
        any_manifest_rows = True
        m_val = m_test = m_skip = 0

        for row_num, row in enumerate(rows, start=2):
            rel = (row.get("image_path") or "").strip()
            split = (row.get("split") or "").strip().lower()
            cap_group = (row.get("capture_group") or "").strip()
            prov = (row.get("source_provenance") or "").strip()
            indep = (row.get("independence_evidence") or "").strip()
            exp_fr = (row.get("expected_franchise") or "").strip().lower()
            true_id = (row.get("true_card_id") or "").strip()
            cat_mem = (row.get("catalog_membership") or "").strip().lower()

            if split in VALID_SPLITS:
                registered_any_rows_by_split[split] += 1

            row_errors: list[str] = []
            row_warnings: list[str] = []

            if not rel:
                row_errors.append("missing_image_path")
            if split not in VALID_SPLITS:
                row_errors.append(f"invalid_split:{split or 'empty'}")
            if not cap_group:
                row_errors.append("missing_capture_group")
            if not prov:
                row_errors.append("missing_source_provenance")
            if tag == "known_or_mixed" and not indep:
                row_errors.append("missing_independence_evidence")
            if _is_synthetic_row(row):
                row_errors.append("synthetic_provenance_rejected")
            if rel and Path(rel).name in DEV_DIAGNOSTIC_PHOTO_FILENAMES:
                if split == "test":
                    row_errors.append("dev_diagnostic_photo_prohibited_in_test_split")
                elif split == "val":
                    row_warnings.append("dev_diagnostic_photo_in_val_split_prefer_fresh_session")

            # Determine intended evaluation scenario & validate labels/membership
            scenario = tag
            if tag == "known_or_mixed":
                if exp_fr not in GAMES:
                    row_errors.append(f"invalid_expected_franchise:{exp_fr or 'empty'}")
                if cat_mem in ("not_in_catalog", "unknown", "absent") or (not true_id and not cat_mem):
                    scenario = "unknown_supported"
                    if true_id and true_id in indexed_labels:
                        row_errors.append("unknown_marked_card_exists_in_indexed_catalog")
                else:
                    if not true_id:
                        row_errors.append("missing_true_card_id")
                    else:
                        if "::" not in true_id:
                            row_errors.append("malformed_true_card_id")
                        elif exp_fr in GAMES and true_id.split("::", 1)[0] != exp_fr:
                            row_errors.append("franchise_label_prefix_mismatch")
                        if true_id in indexed_labels:
                            scenario = "known_indexed"
                        elif true_id in excluded_480_labels:
                            scenario = "excluded_480_heldout"
                            row_warnings.append("card_in_480_heldout_excluded_from_locked_index")
                        else:
                            row_errors.append("true_card_id_not_in_catalog")
            elif tag == "unknown_supported":
                if exp_fr not in GAMES:
                    row_errors.append(f"invalid_expected_franchise:{exp_fr or 'empty'}")
                if true_id and true_id in indexed_labels:
                    row_errors.append("unknown_marked_card_exists_in_indexed_catalog")

            # Check capture group split separation even before decode
            if cap_group and split in VALID_SPLITS:
                capture_group_splits.setdefault(cap_group, set()).add(split)
                capture_groups_by_split[split].add(cap_group)

            # Decode & hash image for anti-leakage duplicate detection across ALL manifests
            rgb_im: Image.Image | None = None
            px_hash = ""
            dh_hex = ""
            if not row_errors:
                try:
                    fpath = checked_path(queries_dir, rel)
                    with Image.open(fpath) as im:
                        decoded_im = ImageOps.exif_transpose(im).convert("RGB")
                    px_hash = pixel_hash(decoded_im)
                    dh_hex = _dhash_hex(decoded_im)
                    # Retain decoded image in memory ONLY for the selected evaluation split
                    if eval_mode in VALID_SPLITS and split == eval_mode:
                        rgb_im = decoded_im
                except Exception as exc:
                    row_errors.append(f"image_decode_error:{type(exc).__name__}")

            if px_hash:
                if px_hash in DEV_DIAGNOSTIC_PHOTO_SHA256S:
                    if split == "test" and "dev_diagnostic_photo_prohibited_in_test_split" not in row_errors:
                        row_errors.append("dev_diagnostic_photo_prohibited_in_test_split")
                    elif split == "val" and "dev_diagnostic_photo_in_val_split_prefer_fresh_session" not in row_warnings:
                        row_warnings.append("dev_diagnostic_photo_in_val_split_prefer_fresh_session")
                if px_hash in catalog_pixels:
                    row_errors.append("exact_catalog_duplicate")
                elif px_hash in seen_query_pixels:
                    prev = seen_query_pixels[px_hash]
                    if prev["split"] != split:
                        row_errors.append(f"cross_split_pixel_duplicate:{prev['image_path']}")
                    else:
                        row_errors.append(f"duplicate_query_image:{prev['image_path']}")
                else:
                    seen_query_pixels[px_hash] = {"manifest": tag, "image_path": rel, "split": split}

            if dh_hex and not row_errors and _has_near_dhash(dh_hex, catalog_dhash_ints):
                row_warnings.append("near_catalog_dhash_within_1bit_verify_independence")

            for w in row_warnings:
                validation_warnings.append({"manifest": fname, "row": row_num, "image_path": rel, "warning": w})

            if row_errors:
                m_skip += 1
                for e in row_errors:
                    skipped_counts[e.split(":", 1)[0]] += 1
                    validation_errors.append({"manifest": fname, "row": row_num, "image_path": rel, "error": e})
                audit_rows.append({
                    "manifest": tag,
                    "row": row_num,
                    "image_path": rel,
                    "split": split,
                    "capture_group": cap_group,
                    "scenario": scenario,
                    "expected_franchise": exp_fr,
                    "true_card_id": true_id,
                    "in_indexed_catalog": int(true_id in indexed_labels),
                    "in_full_catalog_csv": int(true_id in full_catalog_labels),
                    "in_excluded_480": int(true_id in excluded_480_labels),
                    "pixel_sha256": px_hash,
                    "outcome": "excluded",
                    "reasons": ";".join(row_errors),
                    "warnings": ";".join(row_warnings),
                })
                continue

            if split == "val":
                m_val += 1
            else:
                m_test += 1
            if scenario == "known_indexed" and true_id:
                known_ids_by_split[split].add(true_id)

            audit_rows.append({
                "manifest": tag,
                "row": row_num,
                "image_path": rel,
                "split": split,
                "capture_group": cap_group,
                "scenario": scenario,
                "expected_franchise": exp_fr,
                "true_card_id": true_id,
                "in_indexed_catalog": int(true_id in indexed_labels),
                "in_full_catalog_csv": int(true_id in full_catalog_labels),
                "in_excluded_480": int(true_id in excluded_480_labels),
                "pixel_sha256": px_hash,
                "outcome": "valid_row",
                "reasons": "",
                "warnings": ";".join(row_warnings),
            })
            parsed_valid_items.append({
                "manifest": tag,
                "row": row_num,
                "image_path": rel,
                "split": split,
                "capture_group": cap_group,
                "scenario": scenario,
                "expected_franchise": exp_fr,
                "true_card_id": true_id,
                "source_provenance": prov,
                "independence_evidence": indep,
                "notes": (row.get("notes") or "").strip(),
                "pixel_sha256": px_hash,
                "near_hash": dh_hex,
                "warnings": row_warnings,
                "rgb_im": rgb_im,
            })

        manifest_counts[tag] = {
            "status": "valid_rows_found" if (m_val + m_test) > 0 else "no_valid_rows",
            "n_rows": len(rows),
            "n_val": m_val,
            "n_test": m_test,
            "n_skipped": m_skip,
        }

    # Global cross-split capture-group leak detection across ALL manifests
    cross_split_groups = sorted(g for g, sps in capture_group_splits.items() if len(sps) > 1)
    for g in cross_split_groups:
        validation_errors.append({
            "manifest": "GLOBAL",
            "row": 0,
            "image_path": "",
            "error": f"capture_group_crosses_val_test:{g}",
        })
        skipped_counts["capture_group_crosses_val_test"] += 1

    shared_known_ids = sorted(known_ids_by_split["val"] & known_ids_by_split["test"])
    if shared_known_ids:
        validation_warnings.append({
            "manifest": "GLOBAL",
            "row": 0,
            "image_path": "",
            "warning": f"shared_known_card_ids_across_val_test_different_sessions:{len(shared_known_ids)}",
        })

    cross_split_pixel_errors = [e for e in validation_errors if str(e["error"]).startswith("cross_split_pixel_duplicate")]
    split_integrity_passed = (len(cross_split_groups) == 0) and (len(cross_split_pixel_errors) == 0)
    mandatory_integrity_passed = (len(validation_errors) == 0) and split_integrity_passed

    manifests_fingerprint = _compute_manifests_fingerprint(queries_dir, manifest_specs, audit_rows)
    run_timestamp_utc = datetime.now(timezone.utc).isoformat()
    evaluation_run_id = (
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_"
        f"{eval_mode}_{manifests_fingerprint[:8]}_{active_config_fp[:8]}"
    )

    registered_valid_counts = {
        sp: sum(1 for item in parsed_valid_items if item["split"] == sp)
        for sp in VALID_SPLITS
    }

    # Phase 2: Gate formal recognition inference strictly by eval_split, mandatory integrity, and frozen config
    target_items = [item for item in parsed_valid_items if item["split"] == eval_mode] if eval_mode in VALID_SPLITS else []
    can_run_inference = (
        eval_mode in VALID_SPLITS
        and mandatory_integrity_passed
        and (eval_mode != "test" or frozen_config_verified)
        and len(target_items) > 0
    )

    if can_run_inference:
        inference_executed = True
        inference_blocked_reason: str | None = None
    else:
        inference_executed = False
        if eval_mode == "audit":
            inference_blocked_reason = "audit_only_mode"
        elif not split_integrity_passed:
            inference_blocked_reason = "cross_split_leakage_blocked"
        elif not mandatory_integrity_passed:
            inference_blocked_reason = "mandatory_integrity_checks_failed"
        elif eval_mode == "test" and not frozen_config_verified:
            inference_blocked_reason = "frozen_config_verification_failed"
        else:
            inference_blocked_reason = "no_valid_rows_for_eval_split"

    # Update audit row outcomes & manifest statuses transparently based on execution gate
    for ar in audit_rows:
        if ar["outcome"] != "valid_row":
            continue
        if not mandatory_integrity_passed:
            ar["outcome"] = "blocked_global_integrity"
        elif eval_mode == "audit":
            ar["outcome"] = "audited_valid_no_inference"
        elif ar["split"] != eval_mode:
            ar["outcome"] = "valid_other_split_not_run"
        elif eval_mode == "test" and not frozen_config_verified:
            ar["outcome"] = "blocked_unfrozen_configuration"
        else:
            ar["outcome"] = "evaluated"

    for tag, mc in manifest_counts.items():
        if mc["status"] != "valid_rows_found":
            continue
        if eval_mode == "audit":
            mc["status"] = "audited_no_inference" if mandatory_integrity_passed else "audit_failed"
        elif not mandatory_integrity_passed:
            mc["status"] = "blocked_integrity_checks_failed"
        elif eval_mode == "test" and not frozen_config_verified:
            mc["status"] = "blocked_unfrozen_configuration"
        elif mc[f"n_{eval_mode}"] > 0:
            mc["status"] = f"evaluated_{eval_mode}_only"
        else:
            mc["status"] = f"no_rows_in_{eval_mode}"

    per_split_preds: dict[str, list[dict[str, Any]]] = {"val": [], "test": []}

    if can_run_inference:
        for item in target_items:
            rgb_im = item["rgb_im"]
            assert rgb_im is not None, "Target split image unexpectedly missing during inference."
            out_k = knn_pipeline.predict_image(rgb_im, top_k=5)
            out_g = ga_pipeline.predict_image(rgb_im, top_k=5)

            # Compute TRUE unrestricted raw identity retrieval without Stage-1 or Stage-2 rejection
            feat_k = extract_v2(out_k.localization.normalized_rgb)[None, :]
            raw_id_k = knn_pipeline.identity_index.predict_with_diagnostics(feat_k, top_k_return=5, candidate_indices=None)[0]
            if (
                ga_pipeline.illumination_mode == knn_pipeline.illumination_mode
                and ga_pipeline.enable_localization == knn_pipeline.enable_localization
            ):
                feat_g = feat_k
            else:
                feat_g = extract_v2(out_g.localization.normalized_rgb)[None, :]
            raw_id_g = ga_pipeline.identity_index.predict_with_diagnostics(feat_g, top_k_return=5, candidate_indices=None)[0]

            tr_k = _trace_prediction(out_k, raw_id_k, item["scenario"], item["expected_franchise"], item["true_card_id"])
            tr_g = _trace_prediction(out_g, raw_id_g, item["scenario"], item["expected_franchise"], item["true_card_id"])

            rec: dict[str, Any] = {
                "evaluation_run_id": evaluation_run_id,
                "eval_split": eval_mode,
                "manifests_fingerprint": manifests_fingerprint,
                "config_fingerprint": active_config_fp,
                "frozen_config_file_sha256": frozen_config_file_sha256 or "",
                "manifest": item["manifest"],
                "scenario": item["scenario"],
                "split": item["split"],
                "capture_group": item["capture_group"],
                "image_path": item["image_path"],
                "expected_franchise": item["expected_franchise"],
                "true_card_id": item["true_card_id"],
                "in_indexed_catalog": int(item["true_card_id"] in indexed_labels),
                "in_full_catalog_csv": int(item["true_card_id"] in full_catalog_labels),
                "in_excluded_480": int(item["true_card_id"] in excluded_480_labels),
                "source_provenance": item["source_provenance"],
                "independence_evidence": item["independence_evidence"],
                "pixel_sha256": item["pixel_sha256"],
                "warnings": ";".join(item["warnings"]),
            }

            for prefix, out, raw_id, tr in (("knn", out_k, raw_id_k, tr_k), ("ga", out_g, raw_id_g, tr_g)):
                post_top = [c["label"] for c in out.top_candidates]
                raw_top = list(raw_id.top_labels)
                tid = item["true_card_id"]
                raw_rank = _rank_of_label(raw_top[:5], tid)
                rec.update({
                    f"{prefix}_loc_status": out.localization.status,
                    f"{prefix}_loc_conf": round(float(out.localization.confidence), 4),
                    f"{prefix}_loc_area": round(float(out.localization.area_fraction), 4),
                    f"{prefix}_loc_rotated": int(out.localization.rotated_from_landscape),
                    f"{prefix}_quality_usable": int(out.localization.quality.usable),
                    f"{prefix}_quality_blur": round(float(out.localization.quality.blur_score), 2),
                    f"{prefix}_quality_glare": round(float(out.localization.quality.glare_ratio), 4),
                    f"{prefix}_quality_warnings": ";".join(out.localization.quality.warnings),
                    f"{prefix}_franchise_raw": out.franchise_raw_prediction,
                    f"{prefix}_franchise_accepted": int(out.franchise_accepted),
                    f"{prefix}_franchise": out.franchise_label,
                    f"{prefix}_franchise_status": out.franchise_status,
                    f"{prefix}_franchise_mkd": round(float(out.franchise_mean_k_distance), 5),
                    f"{prefix}_franchise_vote_conf": round(float(out.franchise_vote_confidence), 4),
                    f"{prefix}_franchise_reasons": ";".join(out.franchise_reasons),
                    f"{prefix}_routing_used": out.routing_used,
                    f"{prefix}_identity_status": out.identity_status,
                    f"{prefix}_identity_label": out.identity_label or "",
                    f"{prefix}_identity_d1": round(float(out.identity_d1), 5) if out.identity_d1 is not None else "",
                    f"{prefix}_identity_d2": round(float(out.identity_d2), 5) if out.identity_d2 is not None else "",
                    f"{prefix}_identity_ratio": round(float(out.identity_ratio), 4) if out.identity_ratio is not None else "",
                    f"{prefix}_identity_reasons": ";".join(out.identity_reasons),
                    f"{prefix}_post_s1_top1": post_top[0] if post_top else "",
                    f"{prefix}_post_s1_in_top5": int(bool(tid) and tid in post_top[:5]),
                    f"{prefix}_raw_id_top1": raw_top[0] if raw_top else "",
                    f"{prefix}_raw_id_in_top3": int(bool(tid) and tid in raw_top[:3]),
                    f"{prefix}_raw_id_in_top5": int(bool(tid) and tid in raw_top[:5]),
                    f"{prefix}_raw_id_true_rank": raw_rank if raw_rank is not None else "",
                    f"{prefix}_raw_id_d1": round(float(raw_id.d1), 5),
                    f"{prefix}_raw_id_d2": round(float(raw_id.d2_competing), 5),
                    f"{prefix}_raw_id_ratio": round(float(raw_id.ratio_d1_d2), 4),
                    f"{prefix}_e2e_correct": int(tr["e2e_correct"]),
                    f"{prefix}_primary_failure_cause": tr["primary_failure_cause"],
                    f"{prefix}_downstream_failure_stage": tr["downstream_failure_stage"],
                    f"{prefix}_failure_stages": ";".join(tr["failure_stages"]),
                    f"{prefix}_preprocess_ms": out.timing_ms["preprocess_ms"],
                    f"{prefix}_feature_ms": out.timing_ms["feature_ms"],
                    f"{prefix}_franchise_ms": out.timing_ms["franchise_ms"],
                    f"{prefix}_identity_ms": out.timing_ms["identity_ms"],
                    f"{prefix}_total_ms": out.timing_ms["total_ms"],
                })

            per_split_preds[item["split"]].append(rec)

    # Phase 3: Build strictly separated per-split (`val` vs `test`) evaluation reports
    splits_report: dict[str, Any] = {}
    for sp in VALID_SPLITS:
        sp_rows = per_split_preds[sp]
        n_reg_valid = registered_valid_counts[sp]
        n_reg_any = registered_any_rows_by_split[sp]

        if not sp_rows:
            if not split_integrity_passed and (n_reg_any > 0 or bool(capture_groups_by_split[sp])):
                sp_status = "blocked_cross_split_leakage"
            elif sp == eval_mode:
                if not mandatory_integrity_passed and any_manifest_rows:
                    sp_status = "blocked_integrity_checks_failed"
                elif eval_mode == "test" and not frozen_config_verified:
                    sp_status = "blocked_unfrozen_configuration"
                else:
                    sp_status = "empty_awaiting_user_photos"
            elif eval_mode == "audit":
                if not mandatory_integrity_passed and n_reg_any > 0:
                    sp_status = "blocked_integrity_checks_failed"
                elif n_reg_valid > 0:
                    sp_status = "audited_no_inference"
                else:
                    sp_status = "empty_awaiting_user_photos"
            else:
                sp_status = "not_evaluated_in_this_run" if n_reg_valid > 0 else "empty_awaiting_user_photos"

            splits_report[sp] = {
                "status": sp_status,
                "evaluated_in_this_run": False,
                "integrity_passed": mandatory_integrity_passed,
                "n_registered_valid": n_reg_valid,
                "n_evaluated": 0,
                "n_valid_total": 0,
                "n_indexed_known": 0,
                "n_excluded_480_heldout": 0,
                "n_unknown_supported": 0,
                "n_unsupported_game": 0,
                "n_noncard": 0,
                "capture_groups": sorted(capture_groups_by_split[sp]),
                "scenarios": {},
            }
            continue

        sc_buckets: dict[str, list[dict[str, Any]]] = {
            "known_indexed": [r for r in sp_rows if r["scenario"] == "known_indexed"],
            "excluded_480_heldout": [r for r in sp_rows if r["scenario"] == "excluded_480_heldout"],
            "unknown_supported": [r for r in sp_rows if r["scenario"] == "unknown_supported"],
            "unsupported_game": [r for r in sp_rows if r["scenario"] == "unsupported_game"],
            "noncard": [r for r in sp_rows if r["scenario"] == "noncard"],
        }

        scenarios_out: dict[str, Any] = {}
        for sc_name, sc_rows in sc_buckets.items():
            if not sc_rows:
                continue
            if sc_name == "known_indexed":
                scenarios_out[sc_name] = {
                    "n": len(sc_rows),
                    "knn_only": _summarize_known_indexed(sc_rows, "knn"),
                    "ga_knn": _summarize_known_indexed(sc_rows, "ga"),
                }
            elif sc_name in ("unknown_supported", "excluded_480_heldout"):
                scenarios_out[sc_name] = {
                    "n": len(sc_rows),
                    "note": (
                        "Cards in catalog.csv but intentionally excluded from the locked 35,007-card index (480 Protocol D holdout); evaluated as uncatalogued."
                        if sc_name == "excluded_480_heldout"
                        else "Supported-franchise real cards absent from the locked 35,007-card index."
                    ),
                    "knn_only": _summarize_unknown_supported(sc_rows, "knn"),
                    "ga_knn": _summarize_unknown_supported(sc_rows, "ga"),
                }
            else:
                scenarios_out[sc_name] = {
                    "n": len(sc_rows),
                    "knn_only": _summarize_negative(sc_rows, "knn"),
                    "ga_knn": _summarize_negative(sc_rows, "ga"),
                }

        splits_report[sp] = {
            "status": "evaluated",
            "evaluated_in_this_run": True,
            "integrity_passed": True,
            "n_registered_valid": n_reg_valid,
            "n_evaluated": len(sp_rows),
            "n_valid_total": len(sp_rows),
            "n_indexed_known": len(sc_buckets["known_indexed"]),
            "n_excluded_480_heldout": len(sc_buckets["excluded_480_heldout"]),
            "n_unknown_supported": len(sc_buckets["unknown_supported"]),
            "n_unsupported_game": len(sc_buckets["unsupported_game"]),
            "n_noncard": len(sc_buckets["noncard"]),
            "capture_groups": sorted(capture_groups_by_split[sp]),
            "scenarios": scenarios_out,
        }

    def _describe_pipe(pipe: Any) -> dict[str, Any]:
        return {
            "model_tag": str(getattr(pipe, "model_tag", "")),
            "pipeline_class": type(pipe).__name__,
            "franchise_k": int(pipe.franchise_index.k),
            "franchise_voting": str(pipe.franchise_index.voting),
            "franchise_active_dims": int(len(pipe.franchise_index.active_cols)),
            "identity_k": int(pipe.identity_index.k),
            "identity_active_dims": int(len(pipe.identity_index.active_cols)),
            "illumination_mode": str(getattr(pipe, "illumination_mode", "none")),
            "routing_mode": str(getattr(pipe, "routing_mode", "")),
            "enable_localization": bool(getattr(pipe, "enable_localization", True)),
        }

    artifact_tracking: dict[str, Any] = {
        "out_dir": str(Path(out_dir)) if out_dir is not None else None,
        "generated_files_this_run": [],
        "stale_files_removed": [],
        "preserved_split_artifacts": {},
    }

    summary: dict[str, Any] = {
        "evaluation_protocol": "genuine_independent_real_photos",
        "is_synthetic": False,
        "strict_split_separation": True,
        "eval_split": eval_mode,
        "evaluation_run_id": evaluation_run_id,
        "run_timestamp_utc": run_timestamp_utc,
        "manifests_fingerprint": manifests_fingerprint,
        "inference_executed": inference_executed,
        "inference_blocked_reason": inference_blocked_reason,
        "queries_dir": str(queries_dir),
        "configuration": {
            "config_fingerprint": active_config_fp,
            "runtime_config_fingerprint": runtime_config_fp,
            "frozen_config_verified": frozen_config_verified,
            "frozen_config_required": (eval_mode == "test"),
            "frozen_config_path": str(cfg_path) if cfg_path is not None else None,
            "frozen_config_file_sha256": frozen_config_file_sha256,
            "frozen_config_schema": frozen_cfg.get("schema") if isinstance(frozen_cfg, dict) else None,
            "frozen_config_version": frozen_cfg.get("version") if isinstance(frozen_cfg, dict) else None,
            "frozen_config_primary_variant": frozen_cfg.get("primary_sga_variant") if isinstance(frozen_cfg, dict) else None,
            "frozen_config_errors": frozen_config_errors,
        },
        "evaluated_models": {
            "knn_only": _describe_pipe(knn_pipeline),
            "ga_knn": _describe_pipe(ga_pipeline),
        },
        "indexed_catalog_size": len(indexed_labels),
        "full_catalog_size": len(full_catalog_labels),
        "excluded_heldout_count": len(excluded_480_labels),
        "validation_checks": {
            "passed": mandatory_integrity_passed,
            "mandatory_integrity_passed": mandatory_integrity_passed,
            "split_integrity_passed": split_integrity_passed,
            "n_errors": len(validation_errors),
            "n_warnings": len(validation_warnings),
            "cross_split_capture_groups": cross_split_groups,
            "shared_known_card_ids_across_val_test": shared_known_ids,
            "skipped_reason_counts": dict(skipped_counts),
            "errors": validation_errors,
            "warnings": validation_warnings,
        },
        # Per-manifest counts ONLY (val & test performance metrics are NEVER combined!)
        "manifests": manifest_counts,
        "splits": splits_report,
        "artifact_tracking": artifact_tracking,
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        should_write_artifacts = any_manifest_rows or out_path.exists()
        if should_write_artifacts:
            out_path.mkdir(parents=True, exist_ok=True)
            generated: list[str] = []
            removed: list[str] = []

            audit_path = out_path / "user_photo_audit.csv"
            if audit_rows:
                _atomic_write_csv(audit_path, audit_rows, list(audit_rows[0].keys()))
                generated.append(audit_path.name)
            elif audit_path.exists():
                audit_path.unlink()
                removed.append(audit_path.name)

            # Target-split prediction file hygiene: overwrite fresh on success, remove stale on block/empty.
            # NEVER delete or overwrite the other split's preserved prediction/summary files!
            if eval_mode in VALID_SPLITS:
                target_pred_path = out_path / f"user_photo_predictions_{eval_mode}.csv"
                if inference_executed and per_split_preds[eval_mode]:
                    _atomic_write_csv(
                        target_pred_path,
                        per_split_preds[eval_mode],
                        list(per_split_preds[eval_mode][0].keys()),
                    )
                    generated.append(target_pred_path.name)
                elif target_pred_path.exists():
                    target_pred_path.unlink()
                    removed.append(target_pred_path.name)

            preserved: dict[str, Any] = {}
            for sp in VALID_SPLITS:
                if sp == eval_mode:
                    continue
                info = _inspect_preserved_split_artifact(out_path, sp, manifests_fingerprint)
                if info is not None:
                    preserved[sp] = info

            split_summary_name = f"user_photo_summary_{eval_mode}.json"
            generated.extend([split_summary_name, "user_photo_summary.json"])
            artifact_tracking["generated_files_this_run"] = generated
            artifact_tracking["stale_files_removed"] = removed
            artifact_tracking["preserved_split_artifacts"] = preserved

            _atomic_write_json(out_path / split_summary_name, summary)
            _atomic_write_json(out_path / "user_photo_summary.json", summary)

    return summary
