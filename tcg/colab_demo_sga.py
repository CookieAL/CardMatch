"""Demo Interaktif Side-by-Side CardMatch v2.2 (KNN-Only vs SGA-KNN).

Modul aditif yang menjaga `tcg/colab_demo_v2.py` (v2) dan `tcg/colab_demo_v2_1.py` (v2.1) utuh.

Menampilkan secara berdampingan untuk satu foto kartu input:
- Foto asli beserta kotak kandidat lokalisasi (terpilih, runner-up, ditolak, tertekan).
- Citra hasil normalisasi 160x224 dan telemetri kualitas (blur, glare, orientasi).
- Hasil klasifikasi franchise, status rejection, jarak, competing_ratio, jumlah suara K=5
  (bukan probabilitas terkalibrasi), serta batas ambang aktif.
- Top-5 kandidat identitas (dengan label `[DIAGNOSTIC ONLY]` saat Stage 1 menolak).
- Kromosom biner SGA, feature group terpilih, pengurangan dimensi, bobot dekode KNN, dan latensi.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .colab_demo_v2_1 import compare_localization_modes_v2_1, render_demo_comparison_v2_1
from .features_v2 import GROUP_NAMES, TOTAL_DIM_V2
from .pipeline_v2_1 import CardMatchOutputV21, CardMatchPipelineV21


def format_sga_model_summary(sga_spec: dict[str, Any]) -> str:
    """Memformat ringkasan kromosom biner SGA, grup fitur terpilih, reduksi dimensi, dan bobot KNN.

    Format header dan nama grup dijaga konsisten agar tetap kompatibel dengan `tests/test_sga.py`.
    """
    lines = ["=== CLASSROOM SGA FEATURE GROUPS & DECODED WEIGHTS ==="]
    for stage_key, label in (("franchise", "Stage 1 — Franchise SGA"), ("identity", "Stage 2 — Identity SGA")):
        st = sga_spec.get(stage_key, {})
        rep = st.get("representation", "binary")
        bits = st.get("bits", "")
        raw_ints = st.get("raw_integers", [])
        weights = st.get("weights", [])
        active_dims = st.get("active_dims", sum(1 for w in weights if w > 0))
        red_pct = 100.0 * (1.0 - active_dims / float(TOTAL_DIM_V2)) if isinstance(active_dims, int) and active_dims <= TOTAL_DIM_V2 else 0.0
        active_pairs = [
            f"{name}={w:.3f}" + (f" (q={q})" if raw_ints else "")
            for name, w, q in zip(GROUP_NAMES, weights, raw_ints or [0] * len(GROUP_NAMES))
            if w > 0.0
        ]
        lines.append(f"  {label} [{rep}, k={st.get('k', '?')}, {active_dims}/{TOTAL_DIM_V2} dims (-{red_pct:.1f}%)]:")
        if bits:
            lines.append(f"    Binary Chromosome ({len(bits)}-bit): {bits}")
        lines.append(f"    Selected Groups & Decoded Weights: {', '.join(active_pairs) if active_pairs else 'none'}")
    return "\n".join(lines)


def render_demo_comparison_sga(
    image: Image.Image | np.ndarray,
    catalog_dir: Path,
    knn_pipeline: CardMatchPipelineV21,
    sga_pipeline: CardMatchPipelineV21,
    sga_config_spec: dict[str, Any] | None = None,
    title: str = "CardMatch v2.2 (KNN-Only vs SGA-KNN)",
    top_k: int = 5,
    localization_mode: str = "auto_v2_1",
    manual_corners: np.ndarray | list[list[float]] | None = None,
    save_path: Path | None = None,
    persist_dir: Path | None = None,
    image_stem: str = "uploaded_query",
    show_plot: bool = True,
    knn_label: str = "KNN-Only (v2.2)",
    sga_label: str = "SGA-KNN (v2.2)",
) -> dict[str, CardMatchOutputV21]:
    """Menjalankan demo perbandingan KNN-Only (v2.2) vs SGA-KNN (v2.2) beserta ringkasan bobot SGA."""
    outputs = render_demo_comparison_v2_1(
        image=image,
        catalog_dir=catalog_dir,
        knn_pipeline=knn_pipeline,
        ga_pipeline=sga_pipeline,
        title=title,
        top_k=top_k,
        localization_mode=localization_mode,
        manual_corners=manual_corners,
        save_path=save_path,
        persist_dir=persist_dir,
        image_stem=image_stem,
        show_plot=show_plot,
        knn_label=knn_label,
        ga_label=sga_label,
    )
    if sga_config_spec is not None:
        print("\n" + format_sga_model_summary(sga_config_spec))
    else:
        exp = sga_pipeline.explain_weights()
        fr_active = {k: v for k, v in exp["franchise_weights"].items() if v > 0}
        id_active = {k: v for k, v in exp["identity_weights"].items() if v > 0}
        print("\n=== SGA DECODED ACTIVE FEATURE WEIGHTS ===")
        print("  Franchise active weights:", fr_active)
        print("  Identity  active weights:", id_active)
    return outputs


def compare_localization_modes_sga(
    image: Image.Image | np.ndarray,
    catalog_dir: Path,
    knn_pipeline: CardMatchPipelineV21,
    sga_pipeline: CardMatchPipelineV21,
    manual_corners: np.ndarray | list[list[float]] | None = None,
    title: str = "Localization Mode Comparison (CardMatch v2.2)",
    save_path: Path | None = None,
    show_plot: bool = True,
) -> dict[str, dict[str, CardMatchOutputV21]]:
    """Perbandingan empat mode lokalisasi dengan label konsisten KNN-Only (v2.2) vs SGA-KNN (v2.2)."""
    return compare_localization_modes_v2_1(
        image=image,
        catalog_dir=catalog_dir,
        knn_pipeline=knn_pipeline,
        ga_pipeline=sga_pipeline,
        manual_corners=manual_corners,
        title=title,
        save_path=save_path,
        show_plot=show_plot,
        knn_label="KNN-Only (v2.2)",
        ga_label="SGA-KNN (v2.2)",
    )


__all__ = [
    "compare_localization_modes_sga",
    "compare_localization_modes_v2_1",
    "format_sga_model_summary",
    "render_demo_comparison_sga",
]
