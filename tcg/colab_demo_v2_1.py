"""Visualisasi Demo Interaktif dan Diagnostik Lengkap untuk CardMatch v2.1 / v2.2.

Modul aditif yang menjaga `tcg/colab_demo_v2.py` tetap utuh.
Menyediakan render visual panel perbandingan (foto input + kotak kandidat, kartu ternormalisasi
160x224, hasil KNN-Only vs SGA-KNN), cetak diagnostik terstruktur di konsol, perbandingan
empat mode lokalisasi (`auto_v2_1`, `full_image`, `auto_v2`, `manual_corners`), serta opsi
penyimpanan hasil diagnostik ke Drive.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .catalog import thumbnail
from .colab_demo_v2 import _status_banner
from .pipeline_v2_1 import CardMatchOutputV21, CardMatchPipelineV21
from .preprocess import to_rgb_array
from .preprocess_v2_1 import draw_localization_debug_v2_1


def _serialize_output_v2_1(res: CardMatchOutputV21) -> dict[str, Any]:
    """Serialize CardMatchOutputV21 to a clean JSON-safe diagnostic record."""
    return {
        "model_tag": res.model_tag,
        "localization_mode": res.localization_mode,
        "localization": {
            "status": res.localization.status,
            "confidence": round(float(res.localization.confidence), 4),
            "area_fraction": round(float(res.localization.area_fraction), 4),
            "rotated_from_landscape": bool(res.localization.rotated_from_landscape),
            "corners": (
                [[round(float(x), 1), round(float(y), 1)] for x, y in res.localization.corners]
                if res.localization.corners is not None
                else None
            ),
            "quality": res.localization.quality.to_dict(),
            "selection_reason": res.localization.debug_info.get("selection_reason"),
            "candidates": res.localization.debug_info.get("candidates", []),
        },
        "franchise": {
            "accepted": bool(res.franchise_accepted),
            "label": res.franchise_label,
            "status": res.franchise_status,
            "acceptance_tier": res.franchise_acceptance_tier,
            "raw_prediction": res.franchise_raw_prediction,
            "runner_up": res.franchise_runner_up,
            "diagnostic_franchise_candidate": res.diagnostic_franchise_candidate,
            "mean_k_distance": res.franchise_mean_k_distance,
            "winner_mean_k_distance": res.franchise_winner_mean_k_distance,
            "runner_up_mean_k_distance": res.franchise_runner_up_mean_k_distance,
            "competing_ratio": res.franchise_competing_ratio,
            "competing_margin": res.franchise_competing_margin,
            "vote_confidence_not_probability": res.franchise_vote_confidence,
            "neighbor_counts": res.franchise_neighbor_counts,
            "thresholds": res.franchise_thresholds,
            "reasons": res.franchise_reasons,
        },
        "identity": {
            "status": res.identity_status,
            "accepted_label": res.identity_label,
            "accepted_card_name": res.identity_card_name,
            "identity_level": res.identity_level,
            "d1": res.identity_d1,
            "d2": res.identity_d2,
            "ratio": res.identity_ratio,
            "margin": res.identity_margin,
            "routing_used": res.routing_used,
            "thresholds": res.identity_thresholds,
            "reasons": res.identity_reasons,
            "top_candidates": [
                {k: v for k, v in c.items() if k != "row"} for c in res.top_candidates
            ],
            "diagnostic_raw_top5_not_accepted": [
                {k: v for k, v in c.items() if k != "row"} for c in res.diagnostic_top_candidates
            ],
            "diagnostic_id_d1": res.diagnostic_id_d1,
            "diagnostic_id_d2": res.diagnostic_id_d2,
            "diagnostic_id_ratio": res.diagnostic_id_ratio,
        },
        "decision_trace": res.decision_trace,
        "timing_ms": res.timing_ms,
    }


def render_demo_comparison_v2_1(
    image: Image.Image | np.ndarray,
    catalog_dir: Path,
    knn_pipeline: CardMatchPipelineV21,
    ga_pipeline: CardMatchPipelineV21 | None = None,
    title: str = "CardMatch v2.1 Demo",
    top_k: int = 5,
    localization_mode: str = "auto_v2_1",  # "auto_v2_1" | "full_image" | "manual_corners" | "auto_v2"
    manual_corners: np.ndarray | list[list[float]] | None = None,
    save_path: Path | None = None,
    persist_dir: Path | None = None,
    image_stem: str = "uploaded_query",
    show_plot: bool = True,
    knn_label: str = "KNN-Only (v2.1)",
    ga_label: str = "GA-KNN (v2.1)",
) -> dict[str, CardMatchOutputV21]:
    """Menjalankan perbandingan visual dan teks antara KNN-Only dan model GA/SGA-KNN untuk satu foto."""
    rgb = to_rgb_array(image)
    out_knn = knn_pipeline.predict_image(
        rgb, top_k=top_k, manual_corners=manual_corners, localization_mode=localization_mode
    )
    outputs: dict[str, CardMatchOutputV21] = {knn_label: out_knn}
    if ga_pipeline is not None:
        outputs[ga_label] = ga_pipeline.predict_image(
            rgb, top_k=top_k, manual_corners=manual_corners, localization_mode=localization_mode
        )

    n_panels = 2 + len(outputs)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 5.7), layout="constrained")

    # Panel 1: Original input + all localization candidate boundaries (green=selected, red=rejected, orange=suppressed, cyan=runner-up)
    vis_in = draw_localization_debug_v2_1(rgb, out_knn.localization, show_rejected=True)
    axes[0].imshow(vis_in)
    n_cands = len(out_knn.localization.debug_info.get("candidates", []))
    axes[0].set_title(
        f"{title} [{out_knn.localization_mode}]\n"
        f"Loc: {out_knn.localization.status} (conf={out_knn.localization.confidence:.2f}, cands={n_cands})",
        fontsize=8.8,
    )
    axes[0].axis("off")

    # Panel 2: Normalized 160x224 card
    axes[1].imshow(out_knn.localization.normalized_rgb)
    q_warn = ", ".join(out_knn.localization.quality.warnings) or "OK"
    axes[1].set_title(
        f"Normalized 160x224 (rot={out_knn.localization.rotated_from_landscape})\n"
        f"Blur={out_knn.localization.quality.blur_score:.0f} | Glare={out_knn.localization.quality.glare_ratio:.2f} | {q_warn}",
        fontsize=8.5,
    )
    axes[1].axis("off")

    # Panels 3..N: KNN-Only and GA-KNN results
    for ax, (name, res) in zip(axes[2:], outputs.items()):
        if res.identity_status == "known_match" and res.top_candidates:
            top = res.top_candidates[0]
            thumb = thumbnail(catalog_dir, top["row"])
            ax.imshow(thumb)
            ax.set_title(
                f"{name}\nACCEPTED: {res.franchise_label.upper()} ({res.franchise_acceptance_tier})\n"
                f"ID: {top['card_name'][:30]}\n"
                f"d1={res.identity_d1:.3f}, r={res.identity_ratio:.2f} | {res.timing_ms['total_ms']:.0f}ms",
                fontsize=8.3,
                color="#0b6e4f",
            )
        elif res.identity_status == "ambiguous_identity" and res.top_candidates:
            top = res.top_candidates[0]
            thumb = thumbnail(catalog_dir, top["row"])
            ax.imshow(thumb)
            ax.set_title(
                f"{name} [AMBIGUOUS ID]\nFranchise: {res.franchise_label.upper()} (Confirmed)\n"
                f"Top-1?: {top['card_name'][:28]}\n"
                f"d1={res.identity_d1:.3f}, d1/d2={res.identity_ratio:.2f}",
                fontsize=8.3,
                color="#b36b00",
            )
        elif res.franchise_accepted and res.identity_status == "unknown_identity":
            diag_top = res.top_candidates[0]["card_name"][:28] if res.top_candidates else "None"
            banner = _status_banner(
                f"FRANCHISE CONFIRMED:\n{res.franchise_label.upper()}\n\nID: UNKNOWN / NOT ACCEPTED",
                [
                    f"Tier: {res.franchise_acceptance_tier}",
                    f"Franchise d={res.franchise_winner_mean_k_distance:.3f} (ratio={res.franchise_competing_ratio:.3f})",
                    f"Nearest ID d1={res.identity_d1:.3f} (thr={res.identity_thresholds['max_d1']:.3f})",
                    f"Diagnostic Top-1 (NOT accepted):",
                    f"{diag_top}",
                ],
                bg_color="#fff7e6",
                fg_color="#8a4b00",
            )
            ax.imshow(banner)
            ax.set_title(f"{name}\nFranchise Retained, Identity Unknown", fontsize=8.5, color="#8a4b00")
        elif res.franchise_status == "unconfirmed_franchise_candidate":
            diag_top = res.diagnostic_top_candidates[0]["card_name"][:28] if res.diagnostic_top_candidates else "None"
            banner = _status_banner(
                f"UNCONFIRMED CANDIDATE:\n{str(res.diagnostic_franchise_candidate).upper()}\n(NOT ACCEPTED)",
                [
                    f"d_win={res.franchise_winner_mean_k_distance:.3f} vs core {res.franchise_thresholds['core_max_dist']:.3f}",
                    f"Competing ratio={res.franchise_competing_ratio:.3f} | votes={res.franchise_neighbor_counts}",
                    f"Not declared definitive unsupported;",
                    f"Diagnostic Top-1 (NOT accepted):",
                    f"{diag_top}",
                ],
                bg_color="#eef4ff",
                fg_color="#1d4d8c",
            )
            ax.imshow(banner)
            ax.set_title(f"{name}\nUnconfirmed Diagnostic Candidate", fontsize=8.5, color="#1d4d8c")
        else:
            banner = _status_banner(
                f"REJECTED:\n{res.franchise_label.upper()}",
                [
                    f"Status: {res.franchise_status}",
                    f"Raw pred: {res.franchise_raw_prediction} | votes={res.franchise_neighbor_counts}",
                    f"d_win={res.franchise_winner_mean_k_distance:.3f} (core={res.franchise_thresholds['core_max_dist']:.3f})",
                    f"Competing ratio={res.franchise_competing_ratio:.3f}",
                    "Reason: " + (res.franchise_reasons[0][:42] if res.franchise_reasons else "gate"),
                ],
                bg_color="#fdecea",
                fg_color="#8c1d18",
            )
            ax.imshow(banner)
            ax.set_title(f"{name}\nRejected / Unsupported", fontsize=8.5, color="#8c1d18")
        ax.axis("off")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")

    # Optional explicit persistence of uploaded original image + diagnostic figure + JSON
    persisted_dir: Path | None = None
    if persist_dir is not None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in image_stem)[:48] or "query"
        persisted_dir = Path(persist_dir) / f"{ts}_{safe_stem}"
        persisted_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(persisted_dir / "original_uploaded.jpg", quality=92)
        Image.fromarray(out_knn.localization.normalized_rgb).save(persisted_dir / "normalized_160x224.png")
        fig.savefig(persisted_dir / "diagnostic_comparison.png", dpi=130, bbox_inches="tight")
        payload = {
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "title": title,
            "localization_mode": localization_mode,
            "models": {k: _serialize_output_v2_1(v) for k, v in outputs.items()},
        }
        with open(persisted_dir / "diagnostics.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if show_plot:
        from IPython.display import display
        display(fig)
    plt.close(fig)

    # Structured console diagnostic breakdown
    cands = out_knn.localization.debug_info.get("candidates", [])
    print(f"=== LOCALIZATION DIAGNOSTICS ({out_knn.localization_mode}) ===")
    print(
        f"  Selected: status={out_knn.localization.status} | conf={out_knn.localization.confidence:.2f} | "
        f"area={out_knn.localization.area_fraction:.2f} | rot={out_knn.localization.rotated_from_landscape} | "
        f"reason={out_knn.localization.debug_info.get('selection_reason')}"
    )
    if cands:
        for idx, c in enumerate(cands[:5], 1):
            print(
                f"  Cand #{idx} [{c['disposition']:<27}] src={c['source']:<16} sc={c['score']:.3f} "
                f"area={c['area_frac']:.2f} ar={c['ratio']:.2f} edge={c['edge_support']:.2f} "
                f"land={c['is_landscape']} | {c['reason']}"
            )

    for name, res in outputs.items():
        print(f"\n--- {name} ({res.model_tag}) ---")
        print(
            f"  Stage 1 Franchise : {res.franchise_label} [{res.franchise_status} / tier={res.franchise_acceptance_tier}] "
            f"| raw={res.franchise_raw_prediction} vs {res.franchise_runner_up}"
        )
        print(
            f"    Distances       : d_win={res.franchise_winner_mean_k_distance:.4f}, d_run={res.franchise_runner_up_mean_k_distance:.4f}, "
            f"ratio={res.franchise_competing_ratio:.4f}, margin={res.franchise_competing_margin:.4f}"
        )
        print(
            f"    Votes (not prob): vote_frac={res.franchise_vote_confidence:.3f}, counts={res.franchise_neighbor_counts} | "
            f"thr={res.franchise_thresholds}"
        )
        if res.diagnostic_franchise_candidate:
            print(f"    Diagnostic Cand : {res.diagnostic_franchise_candidate} (UNCONFIRMED — NOT ACCEPTED)")
        if res.franchise_reasons:
            print(f"    Stage 1 Notes   : {res.franchise_reasons}")

        print(
            f"  Stage 2 Identity  : {res.identity_label or 'NOT ACCEPTED / UNKNOWN'} [{res.identity_status}] "
            f"(routing={res.routing_used})"
        )
        if res.identity_d1 is not None:
            print(
                f"    Metrics         : card={res.identity_card_name} | level={res.identity_level} | "
                f"d1={res.identity_d1:.4f}, d2={res.identity_d2:.4f}, ratio={res.identity_ratio:.3f}, "
                f"margin={res.identity_margin:.4f} | thr={res.identity_thresholds}"
            )
        if res.identity_reasons:
            print(f"    Stage 2 Notes   : {res.identity_reasons}")

        print(f"  Decision Trace    : {' -> '.join(res.decision_trace)}")
        print(f"  Latency (ms)      : {res.timing_ms}")

        if res.top_candidates:
            hdr = "Top-5 Routed Identity Candidates" if res.identity_status == "known_match" else "Top-5 Routed Candidates (DIAGNOSTIC — NOT ACCEPTED)"
            print(f"  {hdr}:")
            for c in res.top_candidates:
                print(f"    #{c['rank']} [{c['game']}] {c['card_name']} ({c['label']}) | dist={c['distance']:.4f}")
        elif res.diagnostic_top_candidates:
            print(
                f"  [DIAGNOSTIC ONLY — STAGE 1 NOT ACCEPTED] Unrestricted Raw Identity Top-{len(res.diagnostic_top_candidates)} "
                f"(d1={res.diagnostic_id_d1:.4f}, d2={res.diagnostic_id_d2:.4f}, r={res.diagnostic_id_ratio:.3f}):"
            )
            for c in res.diagnostic_top_candidates:
                print(f"    #{c['rank']} [DIAGNOSTIC] [{c['game']}] {c['card_name']} ({c['label']}) | dist={c['distance']:.4f}")

    if persisted_dir is not None:
        print(f"\n[Persisted diagnostic bundle -> {persisted_dir}]")
    return outputs


def compare_localization_modes_v2_1(
    image: Image.Image | np.ndarray,
    catalog_dir: Path,
    knn_pipeline: CardMatchPipelineV21,
    ga_pipeline: CardMatchPipelineV21,
    manual_corners: np.ndarray | list[list[float]] | None = None,
    title: str = "Localization Mode Comparison",
    save_path: Path | None = None,
    show_plot: bool = True,
    knn_label: str = "KNN-Only (v2.1)",
    ga_label: str = "GA-KNN (v2.1)",
) -> dict[str, dict[str, CardMatchOutputV21]]:
    """Easy side-by-side comparison of auto_v2_1 vs full_image (+ auto_v2 / manual_corners)."""
    rgb = to_rgb_array(image)
    modes = [("auto_v2_1", None), ("full_image", None), ("auto_v2", None)]
    if manual_corners is not None:
        modes.append(("manual_corners", manual_corners))

    all_out: dict[str, dict[str, CardMatchOutputV21]] = {}
    fig, axes = plt.subplots(len(modes), 3, figsize=(12.5, 4.3 * len(modes)), layout="constrained")
    if len(modes) == 1:
        axes = axes[None, :]

    for r_i, (m, mc) in enumerate(modes):
        ok = knn_pipeline.predict_image(rgb, top_k=5, manual_corners=mc, localization_mode=m)
        og = ga_pipeline.predict_image(rgb, top_k=5, manual_corners=mc, localization_mode=m)
        all_out[m] = {knn_label: ok, ga_label: og}

        axes[r_i, 0].imshow(draw_localization_debug_v2_1(rgb, ok.localization, show_rejected=(m == "auto_v2_1")))
        axes[r_i, 0].set_title(f"{m} | {ok.localization.status} (conf={ok.localization.confidence:.2f})", fontsize=9)
        axes[r_i, 1].imshow(ok.localization.normalized_rgb)
        axes[r_i, 1].set_title(f"Normalized (rot={ok.localization.rotated_from_landscape})", fontsize=9)

        ga_top = (og.top_candidates or og.diagnostic_top_candidates)
        knn_top = (ok.top_candidates or ok.diagnostic_top_candidates)
        summary_lines = [
            f"{knn_label} Fr: {ok.franchise_label} ({ok.franchise_status})",
            f"  d_win={ok.franchise_winner_mean_k_distance:.3f}, r={ok.franchise_competing_ratio:.3f}",
            f"  ID: {ok.identity_status} | Top1: {(knn_top[0]['label'][:26] if knn_top else 'none')}",
            "",
            f"{ga_label} Fr: {og.franchise_label} ({og.franchise_status})",
            f"  d_win={og.franchise_winner_mean_k_distance:.3f}, r={og.franchise_competing_ratio:.3f}",
            f"  ID: {og.identity_status} | Top1: {(ga_top[0]['label'][:26] if ga_top else 'none')}",
        ]
        banner = _status_banner(f"{title}\nMode: {m}", summary_lines, bg_color="#f7f9fc", fg_color="#1c2b3a")
        axes[r_i, 2].imshow(banner)
        axes[r_i, 2].set_title(f"{knn_label} vs {ga_label} Summary", fontsize=9)
        for c_i in range(3):
            axes[r_i, c_i].axis("off")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    if show_plot:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    return all_out
