"""Interactive & report-grade CardMatch v2 Demo (side-by-side KNN vs GA-KNN + explanations).

Guarantees 100% parity with locked evaluation by taking locked CardMatchPipeline instances
directly (zero mismatch between evaluated models and demo models).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .catalog import thumbnail
from .features_v2 import GROUP_NAMES, GROUP_SPECS
from .pipeline import CardMatchOutput, CardMatchPipeline
from .preprocess import draw_localization_debug, to_rgb_array


def _status_banner(title: str, lines: list[str], bg_color: str = "#f5f5f5", fg_color: str = "#222222") -> np.ndarray:
    """Render a clean text status panel when identity is rejected or unknown."""
    fig, ax = plt.subplots(figsize=(3.2, 4.4), dpi=100)
    ax.set_facecolor(bg_color)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.72, title, ha="center", va="center", fontsize=12, fontweight="bold", color=fg_color, wrap=True)
    ax.text(0.5, 0.42, "\n".join(lines), ha="center", va="center", fontsize=9, color=fg_color, wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#bbbbbb")
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return arr


def render_demo_comparison(
    image: Image.Image | np.ndarray,
    catalog_dir: Path,
    knn_pipeline: CardMatchPipeline,
    ga_pipeline: CardMatchPipeline | None = None,
    title: str = "CardMatch Demo",
    top_k: int = 5,
    manual_corners: np.ndarray | list[list[float]] | None = None,
    save_path: Path | None = None,
    show_plot: bool = True,
) -> dict[str, CardMatchOutput]:
    """Run locked KNN-only and GA-KNN pipelines side-by-side and render full diagnostic visual."""
    rgb = to_rgb_array(image)
    out_knn = knn_pipeline.predict_image(rgb, top_k=top_k, manual_corners=manual_corners)
    outputs: dict[str, CardMatchOutput] = {"KNN-Only": out_knn}
    if ga_pipeline is not None:
        outputs["GA-KNN"] = ga_pipeline.predict_image(rgb, top_k=top_k, manual_corners=manual_corners)

    n_panels = 2 + len(outputs)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.0 * n_panels, 5.4), layout="constrained")

    # Panel 1: Original input + detected corners
    vis_in = draw_localization_debug(rgb, out_knn.localization)
    axes[0].imshow(vis_in)
    axes[0].set_title(
        f"{title}\nLoc: {out_knn.localization.status} (conf={out_knn.localization.confidence:.2f})",
        fontsize=9,
    )
    axes[0].axis("off")

    # Panel 2: Perspective-corrected & illumination-normalized card
    axes[1].imshow(out_knn.localization.normalized_rgb)
    q_warn = ", ".join(out_knn.localization.quality.warnings) or "OK"
    axes[1].set_title(
        f"Normalized 160x224\nBlur={out_knn.localization.quality.blur_score:.0f} | Quality: {q_warn}",
        fontsize=9,
    )
    axes[1].axis("off")

    # Panels 3..N: Model predictions
    for ax, (name, res) in zip(axes[2:], outputs.items()):
        if res.identity_status == "known_match" and res.top_candidates:
            top = res.top_candidates[0]
            thumb = thumbnail(catalog_dir, top["row"])
            ax.imshow(thumb)
            ax.set_title(
                f"{name}\nFranchise: {res.franchise_label.upper()}\n"
                f"Match: {top['card_name'][:28]}\n"
                f"d1={res.identity_d1:.3f}, r={res.identity_ratio:.2f} | {res.timing_ms['total_ms']:.0f}ms",
                fontsize=8.5,
                color="#0b6e4f",
            )
        elif res.identity_status == "ambiguous_identity" and res.top_candidates:
            top = res.top_candidates[0]
            thumb = thumbnail(catalog_dir, top["row"])
            ax.imshow(thumb)
            ax.set_title(
                f"{name} [AMBIGU]\nFranchise: {res.franchise_label.upper()}\n"
                f"Top1?: {top['card_name'][:26]}\n"
                f"d1={res.identity_d1:.3f}, d1/d2={res.identity_ratio:.2f}",
                fontsize=8.5,
                color="#b36b00",
            )
        elif res.franchise_accepted and res.identity_status == "unknown_identity":
            banner = _status_banner(
                f"FRANCHISE: {res.franchise_label.upper()}\nID: UNKNOWN / NOT IN CATALOG",
                [
                    f"Franchise mean-k dist: {res.franchise_mean_k_distance:.3f}",
                    f"Nearest catalog d1: {res.identity_d1:.3f}",
                    f"d1/d2 ratio: {res.identity_ratio:.3f}",
                    "Reason: " + (res.identity_reasons[0][:40] if res.identity_reasons else "threshold"),
                ],
                bg_color="#fff7e6",
                fg_color="#8a4b00",
            )
            ax.imshow(banner)
            ax.set_title(f"{name}\nFranchise Retained, ID Unknown", fontsize=8.5, color="#8a4b00")
        else:
            banner = _status_banner(
                f"REJECTED:\n{res.franchise_label.upper()}",
                [
                    f"Status: {res.franchise_status}",
                    f"Mean-k dist: {res.franchise_mean_k_distance:.3f}",
                    f"Vote conf: {res.franchise_vote_confidence:.2f}",
                    "Reason: " + (res.franchise_reasons[0][:42] if res.franchise_reasons else "gate"),
                ],
                bg_color="#fdecea",
                fg_color="#8c1d18",
            )
            ax.imshow(banner)
            ax.set_title(f"{name}\nUnsupported / Non-Card", fontsize=8.5, color="#8c1d18")
        ax.axis("off")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    if show_plot:
        from IPython.display import display
        display(fig)
    plt.close(fig)

    # Print structured explanation & top-K candidates
    for name, res in outputs.items():
        print(f"\n--- {name} ({res.model_tag}) ---")
        print(
            f"  Localization : {res.localization.status} (conf={res.localization.confidence:.2f}, "
            f"area={res.localization.area_fraction:.2f}, rotated={res.localization.rotated_from_landscape})"
        )
        print(
            f"  Franchise    : {res.franchise_label} [{res.franchise_status}] "
            f"(raw={res.franchise_raw_prediction}, mean_k_d={res.franchise_mean_k_distance:.4f}, "
            f"vote_conf={res.franchise_vote_confidence:.3f})"
        )
        if res.franchise_reasons:
            print(f"    Franchise notes: {res.franchise_reasons}")
        print(
            f"  Identity     : {res.identity_label or 'UNKNOWN / NOT IDENTIFIED'} [{res.identity_status}] "
            f"(routing={res.routing_used})"
        )
        if res.identity_d1 is not None:
            print(
                f"    Card name={res.identity_card_name} | level={res.identity_level} | "
                f"d1={res.identity_d1:.4f}, d2={res.identity_d2:.4f}, ratio={res.identity_ratio:.3f}, "
                f"margin={res.identity_margin:.4f}"
            )
        if res.identity_reasons:
            print(f"    Identity notes: {res.identity_reasons}")
        print(f"  Latency (ms) : {res.timing_ms}")
        if res.top_candidates:
            print(f"  Top-{len(res.top_candidates)} Candidates:")
            for c in res.top_candidates:
                print(
                    f"    #{c['rank']} [{c['game']}] {c['card_name']} ({c['label']}) "
                    f"| level={c['identity_level']} | dist={c['distance']:.4f}"
                )
    return outputs


def plot_ga_group_weights(
    franchise_weights: list[float] | np.ndarray,
    identity_weights: list[float] | np.ndarray,
    save_path: Path | None = None,
    show_plot: bool = False,
) -> None:
    """Visualize learned GA feature-group weights side-by-side for Franchise vs Identity tasks."""
    fw = np.asarray(franchise_weights, dtype=np.float64)
    iw = np.asarray(identity_weights, dtype=np.float64)
    y = np.arange(len(GROUP_NAMES))
    h = 0.38

    fig, ax = plt.subplots(figsize=(9.5, 5.5), layout="constrained")
    ax.barh(y - h / 2, fw, height=h, label="GA Franchise Classifier", color="#1f77b4")
    ax.barh(y + h / 2, iw, height=h, label="GA Identity Retriever", color="#ff7f0e")
    ax.axvline(1.0 / len(GROUP_NAMES), color="#666666", linestyle="--", linewidth=1.2, label="Uniform Baseline (1/12)")
    ax.set_yticks(y, [f"{g.name} ({g.dim}d)" for g in GROUP_SPECS])
    ax.invert_yaxis()
    ax.set_xlabel("Normalized Group Weight (sum = 1.0)")
    ax.set_title("CardMatch GA Feature-Group Weights: Franchise Generalization vs. Card Identity")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    if show_plot:
        from IPython.display import display
        display(fig)
    plt.close(fig)


def render_representative_showcase(
    cases: list[tuple[str, np.ndarray]],
    catalog_dir: Path,
    ga_pipeline: CardMatchPipeline,
    save_path: Path,
) -> list[dict[str, Any]]:
    """Render a multi-row academic visual showcase of input -> localized -> GA-KNN outcome."""
    n = len(cases)
    fig, axes = plt.subplots(n, 3, figsize=(10.2, 3.4 * n), layout="constrained")
    if n == 1:
        axes = axes[None, :]
    records: list[dict[str, Any]] = []

    for row_i, (label_title, rgb) in enumerate(cases):
        out = ga_pipeline.predict_image(rgb, top_k=3)
        records.append({
            "case": label_title,
            "loc_status": out.localization.status,
            "franchise": out.franchise_label,
            "franchise_status": out.franchise_status,
            "identity_status": out.identity_status,
            "identity_label": out.identity_label,
            "identity_d1": out.identity_d1,
            "identity_ratio": out.identity_ratio,
        })
        axes[row_i, 0].imshow(draw_localization_debug(rgb, out.localization))
        axes[row_i, 0].set_title(f"{label_title}\nLoc: {out.localization.status}", fontsize=8.5)
        axes[row_i, 0].axis("off")

        axes[row_i, 1].imshow(out.localization.normalized_rgb)
        axes[row_i, 1].set_title(f"Normalized 160x224\nFranchise: {out.franchise_label.upper()}", fontsize=8.5)
        axes[row_i, 1].axis("off")

        if out.identity_status == "known_match" and out.top_candidates:
            top = out.top_candidates[0]
            axes[row_i, 2].imshow(thumbnail(catalog_dir, top["row"]))
            axes[row_i, 2].set_title(
                f"MATCH: {top['card_name'][:26]}\nd1={out.identity_d1:.3f}, r={out.identity_ratio:.2f}",
                fontsize=8.5, color="#0b6e4f",
            )
        elif out.franchise_accepted:
            banner = _status_banner(
                f"FRANCHISE: {out.franchise_label.upper()}\nIDENTITY: {out.identity_status.upper()}",
                [f"d1={out.identity_d1:.3f}, ratio={out.identity_ratio:.2f}" if out.identity_d1 else ""],
                bg_color="#fff7e6", fg_color="#8a4b00",
            )
            axes[row_i, 2].imshow(banner)
            axes[row_i, 2].set_title("Franchise Retained / ID Unknown", fontsize=8.5, color="#8a4b00")
        else:
            banner = _status_banner(
                f"REJECTED:\n{out.franchise_label.upper()}",
                [f"mean_k_d={out.franchise_mean_k_distance:.3f}", out.franchise_status],
                bg_color="#fdecea", fg_color="#8c1d18",
            )
            axes[row_i, 2].imshow(banner)
            axes[row_i, 2].set_title("Unsupported / Non-Card Rejected", fontsize=8.5, color="#8c1d18")
        axes[row_i, 2].axis("off")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)
    return records

