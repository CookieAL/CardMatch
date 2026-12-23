"""Comprehensive unit & acceptance tests for CardMatch v2 modules (isolated, zero real data mutated)."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from tcg.features_v2 import GROUP_SPECS, TOTAL_DIM_V2, extract_v2, extract_v2_groups, group_weights_to_col_scale
from tcg.ga_v2 import GAConfig, run_ga_search, run_matched_random_search
from tcg.knn_v2 import PrecomputedGroupDistances, UNIFORM_GROUP_WEIGHTS, WeightedKNNIndex, verify_knn_v2_parity
from tcg.pipeline import CardMatchPipeline
from tcg.preprocess import assess_quality, localize_card, normalize_illumination, preprocess_card
from tcg.protocols import build_franchise_splits, build_leakage_groups, build_master_protocol_manifests
from tcg.rejection import calibrate_franchise_rejection, calibrate_identity_rejection
from tcg.synthetic import polygon_iou, simulate_photo


def _make_card_image(game: str, seed: int) -> np.ndarray:
    """Create a structured synthetic card-like 320x448 image for fast unit tests."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (320, 448), (245, 205, 45) if game == "pokemon" else (65, 65, 72))
    draw = ImageDraw.Draw(img)
    if game == "pokemon":
        # Yellow border, upper artwork box, lower attack text bars
        body_col = tuple(int(c) for c in rng.integers(120, 240, 3))
        draw.rectangle((18, 18, 302, 430), fill=body_col, outline=(40, 40, 40), width=3)
        draw.rectangle((28, 24, 210, 46), fill=(30, 30, 30))  # Name
        draw.ellipse((260, 22, 294, 52), fill=(220, 40, 40))  # Energy orb
        art_col = tuple(int(c) for c in rng.integers(20, 235, 3))
        draw.rectangle((28, 60, 292, 230), fill=art_col, outline=(220, 220, 220), width=4)
        for _ in range(5):
            x0, y0 = int(rng.integers(35, 220)), int(rng.integers(68, 180))
            col = tuple(int(c) for c in rng.integers(0, 255, 3))
            draw.ellipse((x0, y0, x0 + 50, y0 + 40), fill=col)
        for y in (260, 295, 340, 385):
            draw.rectangle((32, y, 285, y + 14), fill=(35, 35, 45))
    else:
        # Dark bevel border, tan/teal frame, square artwork, bottom bordered text box
        frame = (195, 145, 85) if seed % 2 == 0 else (40, 155, 140)
        draw.rectangle((14, 14, 306, 434), fill=frame, outline=(30, 30, 35), width=3)
        draw.rectangle((24, 24, 296, 56), fill=(220, 210, 190), outline=(50, 45, 40), width=3)
        for s in range(5):
            draw.ellipse((265 - s * 22, 62, 282 - s * 22, 79), fill=(230, 75, 25))
        art_col = tuple(int(c) for c in rng.integers(20, 235, 3))
        draw.rectangle((36, 86, 284, 298), fill=art_col, outline=(70, 70, 75), width=5)
        for _ in range(5):
            x0, y0 = int(rng.integers(45, 220)), int(rng.integers(95, 240))
            col = tuple(int(c) for c in rng.integers(0, 255, 3))
            draw.polygon([(x0, y0), (x0 + 45, y0 + 15), (x0 + 18, y0 + 48)], fill=col)
        draw.rectangle((26, 315, 294, 418), fill=(235, 225, 200), outline=(140, 90, 45), width=3)
        for y in (328, 346, 364, 382):
            draw.rectangle((36, y, 282, y + 7), fill=(40, 40, 40))
    return np.asarray(img, dtype=np.uint8)


class CardMatchV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tcg_v2_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_quality_and_degenerate_rejection(self):
        blank = np.zeros((224, 160, 3), dtype=np.uint8)
        q_blank = assess_quality(blank)
        self.assertFalse(q_blank.usable)
        self.assertIn("degenerate_uniform_image", q_blank.warnings)

        tiny = np.random.default_rng(1).integers(0, 255, (24, 24, 3), dtype=np.uint8)
        q_tiny = assess_quality(tiny)
        self.assertFalse(q_tiny.usable)
        self.assertIn("resolution_too_low", q_tiny.warnings)

        card = _make_card_image("pokemon", 1)
        q_card = assess_quality(card)
        self.assertTrue(q_card.usable)

    def test_localization_preserves_tight_scans_and_detects_photos(self):
        card = _make_card_image("yugioh", 7)
        loc_tight = localize_card(card)
        self.assertEqual(loc_tight.status, "already_cropped")
        self.assertEqual(loc_tight.normalized_rgb.shape, (224, 160, 3))

        # Simulated photo on background
        photo = simulate_photo(card, seed=42, severity="mild", include_background=True)
        loc_photo = localize_card(photo.rgb)
        self.assertIn(loc_photo.status, ("detected_homography", "detected_minrect"))
        self.assertIsNotNone(loc_photo.corners)
        iou = polygon_iou(loc_photo.corners, photo.gt_corners, photo.rgb.shape[:2])
        self.assertGreater(iou, 0.70, f"Expected localization IoU > 0.70, got {iou:.3f}")

        # Manual crop override
        loc_manual = localize_card(photo.rgb, manual_corners=photo.gt_corners)
        self.assertEqual(loc_manual.status, "manual_crop")

    def test_features_v2_normalization_and_weights(self):
        card = _make_card_image("pokemon", 3)
        vec = extract_v2(cv2.resize(card, (160, 224)))
        self.assertEqual(vec.shape, (TOTAL_DIM_V2,))
        self.assertTrue(np.all(np.isfinite(vec)))
        groups = extract_v2_groups(cv2.resize(card, (160, 224)))
        for spec in GROUP_SPECS:
            g = groups[spec.name]
            self.assertEqual(g.shape, (spec.dim,))
            self.assertAlmostEqual(float(np.linalg.norm(g)), 1.0, places=4)
        scale = group_weights_to_col_scale(UNIFORM_GROUP_WEIGHTS)
        self.assertEqual(scale.shape, (TOTAL_DIM_V2,))

    def test_knn_v2_parity_and_metrics(self):
        res = verify_knn_v2_parity(device="cpu")
        self.assertEqual(res["scipy_parity"], "passed")
        self.assertEqual(res["precomputed_group_parity"], "passed")

    def test_ga_v2_checkpoint_resume_determinism_and_random_control(self):
        rng = np.random.default_rng(123)
        ref = rng.normal(size=(40, TOTAL_DIM_V2)).astype(np.float32)
        q = rng.normal(size=(16, TOTAL_DIM_V2)).astype(np.float32)
        for spec in GROUP_SPECS:
            ref[:, spec.start:spec.end] /= (np.linalg.norm(ref[:, spec.start:spec.end], axis=1, keepdims=True) + 1e-8)
            q[:, spec.start:spec.end] /= (np.linalg.norm(q[:, spec.start:spec.end], axis=1, keepdims=True) + 1e-8)
        ref_lbl = ["pokemon"] * 20 + ["yugioh"] * 20
        q_lbl = ["pokemon"] * 8 + ["yugioh"] * 8
        # Inject strong signal into group 1 (header_hog)
        s = GROUP_SPECS[1]
        ref[:20, s.start:s.end] = 1.0 / np.sqrt(s.dim)
        ref[20:, s.start:s.end] = -1.0 / np.sqrt(s.dim)
        q[:8, s.start:s.end] = 1.0 / np.sqrt(s.dim)
        q[8:, s.start:s.end] = -1.0 / np.sqrt(s.dim)

        pgd = PrecomputedGroupDistances(ref, ref_lbl, q, q_lbl, device="cpu")
        eval_fn = lambda w, k, v: pgd.evaluate_classification(w, k=k, voting=v)
        cfg = GAConfig(mode="joint_weights_knn", population=8, generations=5, seeds=(11, 22), penalty=0.01)

        ckpt = self.tmp / "ga_ckpt.json"
        paused = run_ga_search(eval_fn, "macro_f1", cfg, checkpoint_path=ckpt, fingerprint="fp1", stop_after_gens=3)
        self.assertEqual(paused["status"], "paused")
        resumed = run_ga_search(eval_fn, "macro_f1", cfg, checkpoint_path=ckpt, fingerprint="fp1")
        fresh = run_ga_search(eval_fn, "macro_f1", cfg, checkpoint_path=self.tmp / "fresh.json", fingerprint="fp1")
        self.assertEqual(resumed["winner"], fresh["winner"])
        self.assertEqual(resumed["history"], fresh["history"])
        self.assertGreaterEqual(resumed["winner"]["primary_metric"], 0.99)

        # Incompatible fingerprint rejected
        with self.assertRaises(ValueError):
            run_ga_search(eval_fn, "macro_f1", cfg, checkpoint_path=ckpt, fingerprint="WRONG_FP")

        # Matched random search control runs cleanly
        rnd = run_matched_random_search(eval_fn, "macro_f1", cfg, budget_per_seed=16)
        self.assertIn("winner", rnd)

    def test_protocol_leakage_guards_and_end_to_end_pipeline(self):
        # Build synthetic catalog rows with repeated names and near-hash duplicates
        rows = []
        for i in range(30):
            game = "pokemon" if i < 15 else "yugioh"
            # Force rows 0 & 1 to share normalized card_name -> must stay in same split!
            name = "Pikachu" if i in (0, 1) else f"Card {game} {i}"
            # Force rows 15 & 16 to share near_hash -> must stay in same split!
            dhash = "00000000000000ff" if i in (15, 16) else f"{i+100:016x}"
            rows.append({
                "row_id": f"r{i:03d}",
                "game": game,
                "label": f"{game}::id_{i:03d}",
                "card_name": name,
                "pixel_sha256": f"px_{i:03d}",
                "near_hash": dhash,
                "near_review": "",
                "identity_level": "printing" if game == "pokemon" else "card",
                "set_code": "demo",
            })
        row_to_split, _ = build_franchise_splits(rows, seed=2026)
        self.assertEqual(row_to_split["r000"], row_to_split["r001"])
        self.assertEqual(row_to_split["r015"], row_to_split["r016"])

        summary = build_master_protocol_manifests(
            rows, self.tmp / "manifests", seed=2026,
            n_unknown_val_per_game=2, n_unknown_test_per_game=2,
            n_known_val_per_game=2, n_known_test_per_game=2,
        )
        self.assertEqual(summary["total_audited_cards"], 30)
        self.assertLess(summary["identity_catalog_size"], 30)

        # Quick end-to-end pipeline sanity check
        cards_p = [_make_card_image("pokemon", s) for s in range(10)]
        cards_y = [_make_card_image("yugioh", s + 100) for s in range(10)]
        feats = np.stack([extract_v2(preprocess_card(c, enable_localization=False).normalized_rgb) for c in cards_p + cards_y])
        f_idx = WeightedKNNIndex(feats, ["pokemon"] * 10 + ["yugioh"] * 10, k=3, device="cpu")
        i_idx = WeightedKNNIndex(feats, [f"pokemon::p{i}" for i in range(10)] + [f"yugioh::y{i}" for i in range(10)], k=1, device="cpu")
        f_diags = f_idx.predict_with_diagnostics(feats)
        blank_feat = extract_v2(np.zeros((224, 160, 3), dtype=np.uint8))[None, :]
        neg_diags = f_idx.predict_with_diagnostics(blank_feat)
        f_cfg = calibrate_franchise_rejection(f_diags, neg_diags, target_supported_tpr=1.0)
        i_diags = i_idx.predict_with_diagnostics(feats[:6])
        i_cfg = calibrate_identity_rejection(i_diags, [True] * 6, neg_diags)
        pipe = CardMatchPipeline(f_idx, i_idx, f_cfg, i_cfg, enable_localization=True, model_tag="test")
        out_known = pipe.predict_image(cards_p[0])
        self.assertEqual(out_known.franchise_label, "pokemon")
        self.assertEqual(out_known.identity_label, "pokemon::p0")
        out_blank = pipe.predict_image(np.zeros((224, 160, 3), dtype=np.uint8))
        self.assertFalse(out_blank.franchise_accepted)
        self.assertEqual(out_blank.identity_status, "not_identified")

    def test_legacy_region_evaluator_and_random_control(self):
        from tcg.legacy_eval import LegacyRegionEvaluator, run_legacy_ga_and_random_control
        rng = np.random.default_rng(7)
        ref = rng.uniform(0, 1, size=(20, 256)).astype(np.float32)
        val = rng.uniform(0, 1, size=(8, 256)).astype(np.float32)
        ref_lbl = ["pokemon"] * 10 + ["yugioh"] * 10
        val_lbl = ["pokemon"] * 4 + ["yugioh"] * 4
        # Strong signal in region 0
        ref[:10, :16] = 1.0
        ref[10:, :16] = 0.0
        val[:4, :16] = 1.0
        val[4:, :16] = 0.0
        ev = LegacyRegionEvaluator(ref, ref_lbl, val, val_lbl, device="cpu")
        res = run_legacy_ga_and_random_control(ev, k=3, seeds=(11,), population_size=6, generations=4)
        self.assertGreaterEqual(res["ga_winner"]["validation_macro_f1"], 0.99)
        self.assertIn("random_control_winner", res)


if __name__ == "__main__":
    unittest.main()
