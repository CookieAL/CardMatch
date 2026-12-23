"""Unit test fixture terisolasi untuk evaluator formal foto fisik (`tcg.eval_user_queries`).

Memakai fixture sintetik kecil di direktori sementara khusus untuk menguji logika evaluator:
single-split guard (`audit | val | test`), verifikasi locked configuration, anti-leakage lintas split,
pemblokiran 5 foto diagnostik di test, pemisahan metrik raw vs end-to-end, serta pelacakan gagal.
Tidak menyentuh data asli dan bukan bukti penerimaan foto fisik nyata (AT-13).
"""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tcg.common import file_hash, read_csv, read_json, write_csv, write_json
from tcg.eval_user_queries import evaluate_user_photos
from tcg.features import pixel_hash
from tcg.features_v2 import extract_v2
from tcg.knn_v2 import UNIFORM_GROUP_WEIGHTS, WeightedKNNIndex
from tcg.pipeline import CardMatchPipeline
from tcg.preprocess import preprocess_card
from tcg.rejection import FranchiseRejectionConfig, IdentityRejectionConfig


def _draw_fixture_card(game: str, seed: int, tint: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = (245, 205, 45) if game == "pokemon" else (65, 65, 72)
    img = Image.new("RGB", (320, 448), base)
    draw = ImageDraw.Draw(img)
    if game == "pokemon":
        body = tuple(int(np.clip(c + tint, 0, 255)) for c in rng.integers(120, 220, 3))
        draw.rectangle((18, 18, 302, 430), fill=body, outline=(30, 30, 30), width=3)
        draw.rectangle((28, 24, 210, 48), fill=(30, 30, 30))
        draw.ellipse((258, 22, 294, 54), fill=(215, 40, 40))
        art = tuple(int(np.clip(c + tint, 0, 255)) for c in rng.integers(30, 220, 3))
        draw.rectangle((28, 60, 292, 232), fill=art, outline=(220, 220, 220), width=4)
        for _ in range(6):
            x0, y0 = int(rng.integers(35, 220)), int(rng.integers(68, 180))
            col = tuple(int(np.clip(c + tint, 0, 255)) for c in rng.integers(10, 240, 3))
            draw.ellipse((x0, y0, x0 + 52, y0 + 42), fill=col)
        for y in (260, 298, 342, 385):
            draw.rectangle((32, y, 285, y + 14), fill=(35, 35, 45))
    else:
        frame = (195, 145, 85) if seed % 2 == 0 else (40, 155, 140)
        draw.rectangle((14, 14, 306, 434), fill=frame, outline=(30, 30, 35), width=3)
        draw.rectangle((24, 24, 296, 56), fill=(220, 210, 190), outline=(50, 45, 40), width=3)
        for s in range(5):
            draw.ellipse((265 - s * 22, 62, 282 - s * 22, 79), fill=(230, 75, 25))
        art = tuple(int(np.clip(c + tint, 0, 255)) for c in rng.integers(30, 220, 3))
        draw.rectangle((36, 86, 284, 298), fill=art, outline=(70, 70, 75), width=5)
        for _ in range(6):
            x0, y0 = int(rng.integers(45, 220)), int(rng.integers(95, 240))
            col = tuple(int(np.clip(c + tint, 0, 255)) for c in rng.integers(10, 240, 3))
            draw.polygon([(x0, y0), (x0 + 45, y0 + 15), (x0 + 18, y0 + 48)], fill=col)
        draw.rectangle((26, 315, 294, 418), fill=(235, 225, 200), outline=(140, 90, 45), width=3)
        for y in (328, 346, 364, 382):
            draw.rectangle((36, y, 282, y + 7), fill=(40, 40, 40))
    return img


def _perturb_query(img: Image.Image, delta: int = 8) -> Image.Image:
    """Create a distinct non-duplicate pixel image (still same card) for isolated unit testing."""
    arr = np.asarray(img, dtype=np.int16)
    arr = np.clip(arr + delta, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _make_noncard(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(300, 400, 3), dtype=np.uint8)
    return Image.fromarray(arr)


class TestEvalUserQueries(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tcg_user_eval_test_"))
        self.queries_dir = self.tmp / "queries"
        (self.queries_dir / "photos").mkdir(parents=True)
        self.out_dir = self.tmp / "out"

        # Build 12 catalog cards: 10 indexed (5 pkm + 5 ygo), 2 held-out excluded (simulating 480 holdout)
        self.cards: dict[str, Image.Image] = {}
        self.catalog_rows: list[dict] = []
        indexed_feats = []
        indexed_labels = []
        indexed_games = []
        indexed_meta = []

        for game, base_seed in (("pokemon", 10), ("yugioh", 200)):
            for i in range(6):
                lbl = f"{game}::card_{i}"
                im = _draw_fixture_card(game, base_seed + i)
                self.cards[lbl] = im
                row = {
                    "row_id": f"rid_{game}_{i}",
                    "game": game,
                    "label": lbl,
                    "card_name": f"Card {game} {i}",
                    "identity_level": "printing" if game == "pokemon" else "card",
                    "set_code": "fixture",
                    "pixel_sha256": pixel_hash(im),
                    "near_hash": "0000000000000000",
                }
                self.catalog_rows.append(row)
                if i < 5:  # i == 5 simulates the 480 held-out excluded identities
                    feat = extract_v2(preprocess_card(im, enable_localization=False, illumination_mode="none").normalized_rgb)
                    indexed_feats.append(feat)
                    indexed_labels.append(lbl)
                    indexed_games.append(game)
                    indexed_meta.append(row)

        x_idx = np.stack(indexed_feats, axis=0)
        self.x_idx = x_idx
        self.indexed_games = indexed_games
        f_idx_knn = WeightedKNNIndex(x_idx, indexed_games, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=1, voting="uniform", device="cpu")
        i_idx_knn = WeightedKNNIndex(x_idx, indexed_labels, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=1, device="cpu", meta_rows=indexed_meta)

        # GA pipeline uses same index for fixture, with intentionally tighter Stage-1 threshold to test Stage-1 skip vs raw retrieval!
        f_idx_ga = WeightedKNNIndex(x_idx, indexed_games, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=1, voting="distance", device="cpu")
        i_idx_ga = WeightedKNNIndex(x_idx, indexed_labels, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=1, device="cpu", meta_rows=indexed_meta)

        self.knn_pipe = CardMatchPipeline(
            franchise_index=f_idx_knn,
            identity_index=i_idx_knn,
            franchise_rejection=FranchiseRejectionConfig(0.55, 0.6, {}, {}),
            identity_rejection=IdentityRejectionConfig(0.45, 0.86, 0.91, {}),
            illumination_mode="none",
            enable_localization=True,
            routing_mode="franchise_first",
            model_tag="Fixture-KNN-Only",
        )
        self.ga_pipe = CardMatchPipeline(
            franchise_index=f_idx_ga,
            identity_index=i_idx_ga,
            franchise_rejection=FranchiseRejectionConfig(0.55, 0.6, {}, {}),
            identity_rejection=IdentityRejectionConfig(0.45, 0.88, 0.93, {}),
            illumination_mode="none",
            enable_localization=True,
            routing_mode="franchise_first",
            model_tag="Fixture-GA-KNN",
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_empty_manifests(self):
        write_csv(self.queries_dir / "query_manifest_v2.csv", [], [
            "image_path", "expected_franchise", "true_card_id", "catalog_membership",
            "category", "capture_group", "source_provenance", "split", "independence_evidence", "notes",
        ])
        write_csv(self.queries_dir / "unknown_manifest.csv", [], [
            "image_path", "expected_franchise", "card_name_note", "capture_group", "source_provenance", "split", "notes",
        ])
        write_csv(self.queries_dir / "unsupported_manifest.csv", [], [
            "image_path", "actual_game_note", "capture_group", "source_provenance", "split", "notes",
        ])
        write_csv(self.queries_dir / "noncard_manifest.csv", [], [
            "image_path", "object_description", "capture_group", "source_provenance", "split", "notes",
        ])

    def _write_fixture_frozen_config(self, knn_pipe=None, ga_pipe=None, name: str = "locked_config_fixture.json") -> Path:
        kp = knn_pipe or self.knn_pipe
        gp = ga_pipe or self.ga_pipe

        def _spec(pipe):
            return {
                "franchise": {
                    "k": int(pipe.franchise_index.k),
                    "voting": str(pipe.franchise_index.voting),
                    "class_balanced": bool(getattr(pipe.franchise_index, "class_balanced", False)),
                    "weights": pipe.franchise_index.group_weights.tolist(),
                    "active_dims": int(len(pipe.franchise_index.active_cols)),
                },
                "identity": {
                    "k": int(pipe.identity_index.k),
                    "voting": str(pipe.identity_index.voting),
                    "weights": pipe.identity_index.group_weights.tolist(),
                    "active_dims": int(len(pipe.identity_index.active_cols)),
                },
                "franchise_rejection": pipe.franchise_rejection.to_dict(),
                "identity_rejection": pipe.identity_rejection.to_dict(),
            }

        cfg = {
            "schema": "cardmatch_locked_v2_2_sga",
            "version": "2.2.0-fixture",
            "primary_sga_variant": "fixture_12bit",
            "illumination_mode": kp.illumination_mode,
            "enable_localization": kp.enable_localization,
            "routing_mode": kp.routing_mode,
            "knn_only": _spec(kp),
            "sga_knn": _spec(gp),
        }
        p = self.tmp / name
        write_json(p, cfg)
        return p

    def _populate_clean_val_and_test_manifests(self) -> dict[str, set[str]]:
        self._write_empty_manifests()
        p_val = _perturb_query(self.cards["pokemon::card_0"], delta=6)
        y_val = _perturb_query(self.cards["yugioh::card_0"], delta=6)
        p_test = _perturb_query(self.cards["pokemon::card_1"], delta=7)
        p_excl = _perturb_query(self.cards["pokemon::card_5"], delta=5)  # In catalog.csv but excluded from locked index!
        nc_test = _make_noncard(999)

        p_val.save(self.queries_dir / "photos/p_val.png")
        y_val.save(self.queries_dir / "photos/y_val.png")
        p_test.save(self.queries_dir / "photos/p_test.png")
        p_excl.save(self.queries_dir / "photos/p_excl.png")
        nc_test.save(self.queries_dir / "photos/nc_test.png")

        write_csv(self.queries_dir / "query_manifest_v2.csv", [
            {
                "image_path": "photos/p_val.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_0", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "session_val_01",
                "source_provenance": "fixture_camera_test", "split": "val",
                "independence_evidence": "Independent fixture capture", "notes": "",
            },
            {
                "image_path": "photos/y_val.png", "expected_franchise": "yugioh",
                "true_card_id": "yugioh::card_0", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "session_val_01",
                "source_provenance": "fixture_camera_test", "split": "val",
                "independence_evidence": "Independent fixture capture", "notes": "",
            },
            {
                "image_path": "photos/p_test.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_1", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "session_test_02",
                "source_provenance": "fixture_camera_test", "split": "test",
                "independence_evidence": "Independent fixture capture", "notes": "",
            },
            {
                "image_path": "photos/p_excl.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_5", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "session_test_02",
                "source_provenance": "fixture_camera_test", "split": "test",
                "independence_evidence": "Independent fixture capture", "notes": "Held-out excluded card",
            },
        ], [
            "image_path", "expected_franchise", "true_card_id", "catalog_membership",
            "category", "capture_group", "source_provenance", "split", "independence_evidence", "notes",
        ])
        write_csv(self.queries_dir / "noncard_manifest.csv", [
            {
                "image_path": "photos/nc_test.png", "object_description": "desk clutter",
                "capture_group": "session_test_03", "source_provenance": "fixture_camera_test",
                "split": "test", "notes": "",
            },
        ], ["image_path", "object_description", "capture_group", "source_provenance", "split", "notes"])

        return {
            "val": {pixel_hash(p_val), pixel_hash(y_val)},
            "test": {pixel_hash(p_test), pixel_hash(p_excl), pixel_hash(nc_test)},
        }

    def test_empty_manifests_return_clean_awaiting_status(self):
        self._write_empty_manifests()
        res = evaluate_user_photos(self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe, out_dir=self.out_dir)
        self.assertEqual(res["eval_split"], "val")
        self.assertFalse(res["inference_executed"])
        self.assertTrue(res["validation_checks"]["passed"])
        self.assertEqual(res["splits"]["val"]["status"], "empty_awaiting_user_photos")
        self.assertEqual(res["splits"]["test"]["status"], "empty_awaiting_user_photos")
        self.assertEqual(res["indexed_catalog_size"], 10)
        self.assertEqual(res["excluded_heldout_count"], 2)
        self.assertFalse(self.out_dir.exists())  # Must not write empty output files!

    def test_strict_val_test_separation_and_480_excluded_handling(self):
        self._populate_clean_val_and_test_manifests()
        frozen_cfg_path = self._write_fixture_frozen_config()

        # Step 1: Validation-only run (default eval_split="val")
        res_val = evaluate_user_photos(
            self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
            out_dir=self.out_dir, frozen_config_path=frozen_cfg_path,
        )
        self.assertEqual(res_val["eval_split"], "val")
        self.assertTrue(res_val["inference_executed"])
        self.assertTrue(res_val["validation_checks"]["passed"])
        self.assertTrue(res_val["validation_checks"]["split_integrity_passed"])
        self.assertEqual(res_val["splits"]["val"]["status"], "evaluated")
        self.assertEqual(res_val["splits"]["val"]["n_indexed_known"], 2)
        self.assertEqual(res_val["splits"]["test"]["status"], "not_evaluated_in_this_run")
        self.assertEqual(res_val["splits"]["test"]["n_evaluated"], 0)
        self.assertEqual(res_val["splits"]["test"]["n_registered_valid"], 3)
        self.assertTrue((self.out_dir / "user_photo_predictions_val.csv").is_file())
        self.assertTrue((self.out_dir / "user_photo_summary_val.json").is_file())
        self.assertFalse((self.out_dir / "user_photo_predictions_test.csv").exists())

        # Excluded card MUST emit warning even during validation-only full-manifest audit
        warns = [w["warning"] for w in res_val["validation_checks"]["warnings"]]
        self.assertIn("card_in_480_heldout_excluded_from_locked_index", warns)

        # Step 2: Test-only run using final frozen configuration
        res_test = evaluate_user_photos(
            self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
            out_dir=self.out_dir, eval_split="test", frozen_config_path=frozen_cfg_path,
        )
        self.assertEqual(res_test["eval_split"], "test")
        self.assertTrue(res_test["inference_executed"])
        self.assertTrue(res_test["configuration"]["frozen_config_verified"])
        self.assertEqual(res_test["configuration"]["frozen_config_file_sha256"], file_hash(frozen_cfg_path))
        self.assertEqual(res_test["splits"]["val"]["status"], "not_evaluated_in_this_run")
        self.assertEqual(res_test["splits"]["test"]["status"], "evaluated")
        self.assertEqual(res_test["splits"]["test"]["n_indexed_known"], 1)
        self.assertEqual(res_test["splits"]["test"]["n_excluded_480_heldout"], 1)
        self.assertEqual(res_test["splits"]["test"]["n_noncard"], 1)

        # Both per-split prediction CSVs & summaries preserved separately
        self.assertTrue((self.out_dir / "user_photo_predictions_val.csv").is_file())
        self.assertTrue((self.out_dir / "user_photo_predictions_test.csv").is_file())
        self.assertTrue((self.out_dir / "user_photo_summary_val.json").is_file())
        self.assertTrue((self.out_dir / "user_photo_summary_test.json").is_file())
        self.assertTrue((self.out_dir / "user_photo_audit.csv").is_file())
        self.assertTrue((self.out_dir / "user_photo_summary.json").is_file())
        self.assertEqual(len(read_csv(self.out_dir / "user_photo_predictions_val.csv")), 2)
        self.assertEqual(len(read_csv(self.out_dir / "user_photo_predictions_test.csv")), 3)

        # Symmetric KNN-Only & GA-KNN schemas present on each evaluated split
        for sp, res_sp in (("val", res_val), ("test", res_test)):
            known_sec = res_sp["splits"][sp]["scenarios"]["known_indexed"]
            for model_key in ("knn_only", "ga_knn"):
                m = known_sec[model_key]
                for req_field in (
                    "raw_franchise", "raw_identity_unrejected", "post_stage1_routed_retrieval",
                    "end_to_end", "localization", "latency_ms", "failure_trace_counts",
                ):
                    self.assertIn(req_field, m)
                self.assertTrue(m["raw_identity_unrejected"]["evaluated_without_rejection"])
                self.assertEqual(m["end_to_end"]["correct_accept_rate"], 1.0)
                self.assertEqual(m["end_to_end"]["incorrect_accept_rate"], 0.0)

    def test_validation_catches_leakage_duplicates_invalid_splits_and_synthetic(self):
        self._write_empty_manifests()
        # 1. Exact catalog duplicate
        self.cards["pokemon::card_0"].save(self.queries_dir / "photos/exact_dup.png")
        # 2. Cross-split pixel duplicate & shared capture_group
        shared_im = _perturb_query(self.cards["pokemon::card_1"], delta=9)
        shared_im.save(self.queries_dir / "photos/dup_val.png")
        shared_im.save(self.queries_dir / "photos/dup_test.png")
        # 3. Valid distinct image in test but sharing capture_group with val!
        leak_im = _perturb_query(self.cards["yugioh::card_1"], delta=9)
        leak_im.save(self.queries_dir / "photos/leak_group.png")
        # 4. Invalid split + synthetic provenance + prefix mismatch
        bad_im = _perturb_query(self.cards["pokemon::card_2"], delta=9)
        bad_im.save(self.queries_dir / "photos/bad.png")

        write_csv(self.queries_dir / "query_manifest_v2.csv", [
            {
                "image_path": "photos/exact_dup.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_0", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "g_val",
                "source_provenance": "phone_cam", "split": "val",
                "independence_evidence": "photo", "notes": "",
            },
            {
                "image_path": "photos/dup_val.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_1", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "g_shared_leak",
                "source_provenance": "phone_cam", "split": "val",
                "independence_evidence": "photo", "notes": "",
            },
            {
                "image_path": "photos/dup_test.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_1", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "g_test_other",
                "source_provenance": "phone_cam", "split": "test",
                "independence_evidence": "photo", "notes": "",
            },
            {
                "image_path": "photos/leak_group.png", "expected_franchise": "yugioh",
                "true_card_id": "yugioh::card_1", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "g_shared_leak",
                "source_provenance": "phone_cam", "split": "test",
                "independence_evidence": "photo", "notes": "",
            },
            {
                "image_path": "photos/bad.png", "expected_franchise": "yugioh",
                "true_card_id": "pokemon::card_2", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "",
                "source_provenance": "synthetic_sim", "split": "train",
                "independence_evidence": "", "notes": "",
            },
        ], [
            "image_path", "expected_franchise", "true_card_id", "catalog_membership",
            "category", "capture_group", "source_provenance", "split", "independence_evidence", "notes",
        ])

        knn_calls = 0
        ga_calls = 0
        orig_knn = self.knn_pipe.predict_image
        orig_ga = self.ga_pipe.predict_image

        def spy_knn(*a, **kw):
            nonlocal knn_calls
            knn_calls += 1
            return orig_knn(*a, **kw)

        def spy_ga(*a, **kw):
            nonlocal ga_calls
            ga_calls += 1
            return orig_ga(*a, **kw)

        self.knn_pipe.predict_image = spy_knn
        self.ga_pipe.predict_image = spy_ga
        try:
            res = evaluate_user_photos(self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe, out_dir=self.out_dir)
        finally:
            self.knn_pipe.predict_image = orig_knn
            self.ga_pipe.predict_image = orig_ga

        vc = res["validation_checks"]
        self.assertFalse(vc["passed"])
        self.assertFalse(vc["split_integrity_passed"])
        self.assertFalse(res["inference_executed"])
        self.assertEqual(knn_calls, 0)
        self.assertEqual(ga_calls, 0)
        self.assertFalse((self.out_dir / "user_photo_predictions_val.csv").exists())
        self.assertFalse((self.out_dir / "user_photo_predictions_test.csv").exists())
        self.assertIn("g_shared_leak", vc["cross_split_capture_groups"])
        err_prefixes = {e["error"].split(":", 1)[0] for e in vc["errors"]}
        for expected_err in (
            "exact_catalog_duplicate",
            "cross_split_pixel_duplicate",
            "capture_group_crosses_val_test",
            "invalid_split",
            "missing_capture_group",
            "missing_independence_evidence",
            "synthetic_provenance_rejected",
            "franchise_label_prefix_mismatch",
        ):
            self.assertIn(expected_err, err_prefixes)
        self.assertEqual(res["splits"]["val"]["status"], "blocked_cross_split_leakage")
        self.assertEqual(res["splits"]["test"]["status"], "blocked_cross_split_leakage")

    def test_raw_identity_unrejected_not_zeroed_when_stage1_rejects_and_failure_tracing(self):
        """Crucial scientific check: Stage-1 rejection must NOT falsely zero raw identity retrieval!"""
        self._write_empty_manifests()
        # Tight Stage-1 threshold on GA-KNN forces Stage-1 rejection on perturbed query while KNN-Only accepts
        self.ga_pipe.franchise_rejection = FranchiseRejectionConfig(0.0001, 0.6, {}, {})
        # Also test Stage-2 distance rejection on KNN-Only via tight max_d1
        self.knn_pipe.identity_rejection = IdentityRejectionConfig(0.0001, 0.86, 0.91, {})

        q_im = _perturb_query(self.cards["pokemon::card_0"], delta=20)
        q_im.save(self.queries_dir / "photos/q_stage1_rej.png")

        write_csv(self.queries_dir / "query_manifest_v2.csv", [
            {
                "image_path": "photos/q_stage1_rej.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_0", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "s_val_diag",
                "source_provenance": "phone_cam", "split": "val",
                "independence_evidence": "Owned card photo", "notes": "",
            },
        ], [
            "image_path", "expected_franchise", "true_card_id", "catalog_membership",
            "category", "capture_group", "source_provenance", "split", "independence_evidence", "notes",
        ])

        res = evaluate_user_photos(self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe)
        known = res["splits"]["val"]["scenarios"]["known_indexed"]

        # GA-KNN: rejected at Stage 1, YET raw_identity_unrejected MUST still report Top-1 = 1.0!
        ga = known["ga_knn"]
        self.assertEqual(ga["raw_identity_unrejected"]["top1"], 1.0)
        self.assertEqual(ga["raw_identity_unrejected"]["recall_at_5"], 1.0)
        self.assertEqual(ga["raw_identity_unrejected"]["mrr"], 1.0)
        self.assertEqual(ga["post_stage1_routed_retrieval"]["stage2_skipped_due_to_stage1_rate"], 1.0)
        self.assertEqual(ga["post_stage1_routed_retrieval"]["post_stage1_top1_rate"], 0.0)
        self.assertEqual(ga["end_to_end"]["false_reject_breakdown"]["stage1_franchise_reject_rate"], 1.0)
        self.assertEqual(ga["failure_trace_counts"].get("stage1_rejection"), 1)

        # KNN-Only: passed Stage 1, ranked true card #1, rejected by Stage-2 distance threshold!
        knn = known["knn_only"]
        self.assertEqual(knn["raw_identity_unrejected"]["top1"], 1.0)
        self.assertEqual(knn["post_stage1_routed_retrieval"]["post_stage1_top1_rate"], 1.0)
        self.assertEqual(knn["end_to_end"]["false_reject_breakdown"]["stage2_distance_unknown_reject_rate"], 1.0)
        self.assertEqual(knn["failure_trace_counts"].get("stage2_distance_rejection"), 1)

    def test_ambiguity_localization_incorrect_accept_and_unknown_tracing(self):
        """Verify ambiguity rejection, localization fallback tracing, incorrect accept, and unknown/unsupported metrics."""
        self._write_empty_manifests()

        # 1. Ambiguity rejection: force max_ratio_confident super tight (0.01) while max_ratio_ambiguous = 0.99
        self.ga_pipe.identity_rejection = IdentityRejectionConfig(1.5, 0.01, 0.99, {})
        # 2. Incorrect acceptance: query image of pokemon::card_0 labeled as pokemon::card_1 -> accepted wrong label!
        q_ambig = _perturb_query(self.cards["pokemon::card_2"], delta=10)
        q_wrong = _perturb_query(self.cards["pokemon::card_0"], delta=5)
        # 3. Localization fallback: wide landscape image with noisy background & no valid card quad
        q_loc_fail = Image.fromarray(np.random.default_rng(77).integers(30, 220, (300, 500, 3), dtype=np.uint8))
        # 4. Uncatalogued supported & unsupported game
        q_unk = _perturb_query(self.cards["yugioh::card_5"], delta=5)  # not in indexed catalog
        q_unsup = _make_noncard(1234)

        q_ambig.save(self.queries_dir / "photos/q_ambig.png")
        q_wrong.save(self.queries_dir / "photos/q_wrong.png")
        q_loc_fail.save(self.queries_dir / "photos/q_loc_fail.png")
        q_unk.save(self.queries_dir / "photos/q_unk.png")
        q_unsup.save(self.queries_dir / "photos/q_unsup.png")

        write_csv(self.queries_dir / "query_manifest_v2.csv", [
            {
                "image_path": "photos/q_ambig.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_2", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "s_test_a",
                "source_provenance": "phone_cam", "split": "test",
                "independence_evidence": "Owned card photo", "notes": "",
            },
            {
                "image_path": "photos/q_wrong.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_1", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "s_test_a",
                "source_provenance": "phone_cam", "split": "test",
                "independence_evidence": "Owned card photo", "notes": "Tests wrong accept trace",
            },
            {
                "image_path": "photos/q_loc_fail.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_3", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "s_test_a",
                "source_provenance": "phone_cam", "split": "test",
                "independence_evidence": "Owned card photo", "notes": "Tests localization fallback trace",
            },
        ], [
            "image_path", "expected_franchise", "true_card_id", "catalog_membership",
            "category", "capture_group", "source_provenance", "split", "independence_evidence", "notes",
        ])
        write_csv(self.queries_dir / "unknown_manifest.csv", [
            {
                "image_path": "photos/q_unk.png", "expected_franchise": "yugioh",
                "card_name_note": "Heldout YGO", "capture_group": "s_test_b",
                "source_provenance": "phone_cam", "split": "test", "notes": "",
            },
        ], ["image_path", "expected_franchise", "card_name_note", "capture_group", "source_provenance", "split", "notes"])
        write_csv(self.queries_dir / "unsupported_manifest.csv", [
            {
                "image_path": "photos/q_unsup.png", "actual_game_note": "Other TCG",
                "capture_group": "s_test_c", "source_provenance": "phone_cam", "split": "test", "notes": "",
            },
        ], ["image_path", "actual_game_note", "capture_group", "source_provenance", "split", "notes"])

        frozen_cfg_path = self._write_fixture_frozen_config(name="locked_config_ambig.json")
        res = evaluate_user_photos(
            self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
            eval_split="test", frozen_config_path=frozen_cfg_path,
        )
        self.assertTrue(res["inference_executed"])
        sc = res["splits"]["test"]["scenarios"]
        knn_k = sc["known_indexed"]["knn_only"]
        ga_k = sc["known_indexed"]["ga_knn"]

        # KNN-Only accepted q_wrong as pokemon::card_0 while ground truth was pokemon::card_1 -> incorrect_accept!
        self.assertGreater(knn_k["end_to_end"]["incorrect_accept_rate"], 0.0)
        self.assertGreaterEqual(knn_k["failure_trace_counts"].get("incorrect_identity_ranking_accepted", 0), 1)
        # Localization fallback traced on q_loc_fail!
        self.assertGreater(knn_k["localization"]["fallback_full_rate"], 0.0)
        self.assertGreaterEqual(knn_k["failure_trace_counts"].get("localization_failure", 0), 1)
        # GA-KNN flagged q_ambig as ambiguous_identity -> ambiguity_rejection!
        self.assertGreater(ga_k["end_to_end"]["ambiguous_id_rate"], 0.0)
        self.assertGreaterEqual(ga_k["failure_trace_counts"].get("ambiguity_rejection", 0), 1)
        # Unknown & Unsupported symmetric metrics present for both models
        for sc_name in ("unknown_supported", "unsupported_game"):
            self.assertIn("knn_only", sc[sc_name])
            self.assertIn("ga_knn", sc[sc_name])

    def test_dev_diagnostic_photo_blocked_in_test_and_v22_pipeline_metadata(self) -> None:
        from tcg.pipeline_v2_1 import CardMatchPipelineV21
        from tcg.rejection_v2_1 import FranchiseRejectionConfigV21

        # Build a v2.2-compatible CardMatchPipelineV21 with Franchise k=5, Identity k=1, illumination_mode="none"
        f_idx5 = WeightedKNNIndex(
            self.x_idx,
            self.indexed_games,
            metric="group_weighted_l2",
            group_weights=UNIFORM_GROUP_WEIGHTS,
            k=5,
            voting="distance",
            class_balanced=True,
            device="cpu",
        )
        i_idx1 = self.knn_pipe.identity_index
        f_cfg21 = FranchiseRejectionConfigV21(
            mode="hybrid_margin",
            k_neighbors=5,
            voting="distance",
            class_balanced=True,
            global_max_dist=1.5,
            per_franchise_core_max_dist={"pokemon": 1.5, "yugioh": 1.5},
            per_franchise_shift_max_dist={"pokemon": 1.8, "yugioh": 1.8},
            per_franchise_shift_max_ratio={"pokemon": 0.95, "yugioh": 0.95},
            per_franchise_borderline_max_dist={"pokemon": 2.0, "yugioh": 2.0},
            min_vote_confidence=0.6,
            shift_min_vote_confidence=0.8,
            borderline_max_ratio=0.95,
        )
        pipe_v22 = CardMatchPipelineV21(
            f_idx5,
            i_idx1,
            f_cfg21,
            self.knn_pipe.identity_rejection,
            illumination_mode="none",
            routing_mode="franchise_first",
            model_tag="CardMatch-v2.2-SGA-KNN (unified_candA_12bit)",
        )

        # Register one clean test photo + one prohibited dev-diagnostic filename in split=test
        _perturb_query(self.cards["pokemon::card_0"], delta=12).save(self.queries_dir / "photos" / "p_clean.png")
        _perturb_query(self.cards["pokemon::card_1"], delta=15).save(
            self.queries_dir / "photos" / "WhatsApp Image 2026-12-14 at 10.35.21 PM.jpeg"
        )
        write_csv(self.queries_dir / "query_manifest_v2.csv", [
            {
                "image_path": "photos/p_clean.png", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_0", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "fresh-test-01",
                "source_provenance": "phone_cam", "split": "test",
                "independence_evidence": "Owned card", "notes": "",
            },
            {
                "image_path": "photos/WhatsApp Image 2026-12-14 at 10.35.21 PM.jpeg", "expected_franchise": "pokemon",
                "true_card_id": "pokemon::card_1", "catalog_membership": "in_catalog",
                "category": "known_card", "capture_group": "fresh-test-02",
                "source_provenance": "phone_cam", "split": "test",
                "independence_evidence": "Accidental dev photo", "notes": "",
            },
        ], [
            "image_path", "expected_franchise", "true_card_id", "catalog_membership",
            "category", "capture_group", "source_provenance", "split", "independence_evidence", "notes",
        ])

        frozen_v22_path = self._write_fixture_frozen_config(pipe_v22, pipe_v22, name="locked_config_v22_fixture.json")
        res = evaluate_user_photos(
            self.queries_dir, self.catalog_rows, pipe_v22, pipe_v22,
            eval_split="test", frozen_config_path=frozen_v22_path,
        )
        self.assertFalse(res["validation_checks"]["passed"])
        self.assertFalse(res["inference_executed"])
        self.assertEqual(res["inference_blocked_reason"], "mandatory_integrity_checks_failed")
        err_msgs = [e["error"] for e in res["validation_checks"]["errors"]]
        self.assertIn("dev_diagnostic_photo_prohibited_in_test_split", err_msgs)
        em = res["evaluated_models"]["ga_knn"]
        self.assertEqual(em["pipeline_class"], "CardMatchPipelineV21")
        self.assertEqual(em["franchise_k"], 5)
        self.assertEqual(em["identity_k"], 1)
        self.assertEqual(em["illumination_mode"], "none")
        self.assertEqual(res["splits"]["test"]["status"], "blocked_integrity_checks_failed")
        self.assertEqual(res["splits"]["test"]["n_registered_valid"], 1)
        self.assertEqual(res["splits"]["test"]["n_evaluated"], 0)

    def test_validation_only_default_never_executes_inference_on_test_samples(self) -> None:
        hashes = self._populate_clean_val_and_test_manifests()
        seen_knn: set[str] = set()
        seen_ga: set[str] = set()
        orig_knn = self.knn_pipe.predict_image
        orig_ga = self.ga_pipe.predict_image

        def spy_knn(img, *a, **kw):
            seen_knn.add(pixel_hash(img))
            return orig_knn(img, *a, **kw)

        def spy_ga(img, *a, **kw):
            seen_ga.add(pixel_hash(img))
            return orig_ga(img, *a, **kw)

        self.knn_pipe.predict_image = spy_knn
        self.ga_pipe.predict_image = spy_ga
        try:
            # Default eval_split MUST be "val"
            res = evaluate_user_photos(
                self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe, out_dir=self.out_dir
            )
        finally:
            self.knn_pipe.predict_image = orig_knn
            self.ga_pipe.predict_image = orig_ga

        self.assertEqual(res["eval_split"], "val")
        self.assertTrue(res["inference_executed"])
        self.assertEqual(seen_knn, hashes["val"])
        self.assertEqual(seen_ga, hashes["val"])
        self.assertTrue(seen_knn.isdisjoint(hashes["test"]))
        self.assertTrue(seen_ga.isdisjoint(hashes["test"]))
        self.assertEqual(res["splits"]["val"]["status"], "evaluated")
        self.assertEqual(res["splits"]["test"]["status"], "not_evaluated_in_this_run")
        self.assertEqual(res["splits"]["test"]["n_evaluated"], 0)
        self.assertTrue((self.out_dir / "user_photo_predictions_val.csv").is_file())
        self.assertTrue((self.out_dir / "user_photo_summary_val.json").is_file())
        self.assertFalse((self.out_dir / "user_photo_predictions_test.csv").exists())
        self.assertFalse((self.out_dir / "user_photo_summary_test.json").exists())

    def test_audit_only_validates_all_manifests_with_zero_inference(self) -> None:
        self._populate_clean_val_and_test_manifests()
        knn_calls = 0
        ga_calls = 0
        orig_knn = self.knn_pipe.predict_image
        orig_ga = self.ga_pipe.predict_image

        def spy_knn(*a, **kw):
            nonlocal knn_calls
            knn_calls += 1
            return orig_knn(*a, **kw)

        def spy_ga(*a, **kw):
            nonlocal ga_calls
            ga_calls += 1
            return orig_ga(*a, **kw)

        self.knn_pipe.predict_image = spy_knn
        self.ga_pipe.predict_image = spy_ga
        try:
            res = evaluate_user_photos(
                self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
                out_dir=self.out_dir, eval_split="audit",
            )
        finally:
            self.knn_pipe.predict_image = orig_knn
            self.ga_pipe.predict_image = orig_ga

        self.assertEqual(res["eval_split"], "audit")
        self.assertFalse(res["inference_executed"])
        self.assertEqual(res["inference_blocked_reason"], "audit_only_mode")
        self.assertEqual(knn_calls, 0)
        self.assertEqual(ga_calls, 0)
        self.assertTrue(res["validation_checks"]["passed"])
        self.assertEqual(res["splits"]["val"]["status"], "audited_no_inference")
        self.assertEqual(res["splits"]["val"]["n_registered_valid"], 2)
        self.assertEqual(res["splits"]["test"]["status"], "audited_no_inference")
        self.assertEqual(res["splits"]["test"]["n_registered_valid"], 3)
        self.assertTrue((self.out_dir / "user_photo_audit.csv").is_file())
        self.assertTrue((self.out_dir / "user_photo_summary_audit.json").is_file())
        self.assertFalse((self.out_dir / "user_photo_predictions_val.csv").exists())
        self.assertFalse((self.out_dir / "user_photo_predictions_test.csv").exists())

    def test_test_only_evaluates_only_test_requires_frozen_config_and_preserves_val(self) -> None:
        hashes = self._populate_clean_val_and_test_manifests()
        frozen_cfg_path = self._write_fixture_frozen_config()

        # 1. Run validation-only first and snapshot exact bytes of val artifacts
        evaluate_user_photos(
            self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
            out_dir=self.out_dir, eval_split="val", frozen_config_path=frozen_cfg_path,
        )
        val_pred_bytes = (self.out_dir / "user_photo_predictions_val.csv").read_bytes()
        val_sum_bytes = (self.out_dir / "user_photo_summary_val.json").read_bytes()

        # 2. Test-only WITHOUT frozen_config_path must be blocked with zero inference
        seen_unfrozen: list[str] = []
        orig_knn = self.knn_pipe.predict_image
        orig_ga = self.ga_pipe.predict_image

        def spy_knn(img, *a, **kw):
            seen_unfrozen.append(pixel_hash(img))
            return orig_knn(img, *a, **kw)

        def spy_ga(img, *a, **kw):
            seen_unfrozen.append(pixel_hash(img))
            return orig_ga(img, *a, **kw)

        self.knn_pipe.predict_image = spy_knn
        self.ga_pipe.predict_image = spy_ga
        try:
            res_no_cfg = evaluate_user_photos(
                self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
                out_dir=self.out_dir, eval_split="test",
            )
            self.assertFalse(res_no_cfg["inference_executed"])
            self.assertEqual(res_no_cfg["inference_blocked_reason"], "frozen_config_verification_failed")
            self.assertEqual(res_no_cfg["splits"]["test"]["status"], "blocked_unfrozen_configuration")
            self.assertEqual(len(seen_unfrozen), 0)
            self.assertFalse((self.out_dir / "user_photo_predictions_test.csv").exists())

            # 3. Test-only WITH frozen_config_path AFTER mutating a live threshold must ALSO be blocked
            old_d1 = self.ga_pipe.identity_rejection.max_d1
            self.ga_pipe.identity_rejection.max_d1 = old_d1 + 0.25
            try:
                res_mutated = evaluate_user_photos(
                    self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
                    out_dir=self.out_dir, eval_split="test", frozen_config_path=frozen_cfg_path,
                )
            finally:
                self.ga_pipe.identity_rejection.max_d1 = old_d1
            self.assertFalse(res_mutated["inference_executed"])
            self.assertFalse(res_mutated["configuration"]["frozen_config_verified"])
            self.assertTrue(any("identity_rejection.max_d1" in e for e in res_mutated["configuration"]["frozen_config_errors"]))
            self.assertEqual(len(seen_unfrozen), 0)
            self.assertFalse((self.out_dir / "user_photo_predictions_test.csv").exists())

            # 4. Test-only WITH verified frozen config runs inference ONLY on test samples
            seen_test_knn: set[str] = set()
            seen_test_ga: set[str] = set()
            self.knn_pipe.predict_image = lambda img, *a, **kw: (seen_test_knn.add(pixel_hash(img)), orig_knn(img, *a, **kw))[1]
            self.ga_pipe.predict_image = lambda img, *a, **kw: (seen_test_ga.add(pixel_hash(img)), orig_ga(img, *a, **kw))[1]

            res_test = evaluate_user_photos(
                self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
                out_dir=self.out_dir, eval_split="test", frozen_config_path=frozen_cfg_path,
            )
        finally:
            self.knn_pipe.predict_image = orig_knn
            self.ga_pipe.predict_image = orig_ga

        self.assertTrue(res_test["inference_executed"])
        self.assertTrue(res_test["configuration"]["frozen_config_verified"])
        expected_sha = file_hash(frozen_cfg_path)
        self.assertEqual(res_test["configuration"]["frozen_config_file_sha256"], expected_sha)
        self.assertEqual(res_test["configuration"]["config_fingerprint"], expected_sha)
        self.assertTrue(len(res_test["configuration"]["runtime_config_fingerprint"]) == 64)
        self.assertEqual(seen_test_knn, hashes["test"])
        self.assertEqual(seen_test_ga, hashes["test"])
        self.assertTrue(seen_test_knn.isdisjoint(hashes["val"]))
        self.assertTrue(seen_test_ga.isdisjoint(hashes["val"]))

        # Verify prediction CSV stamps config fingerprint & run_id
        test_csv_rows = read_csv(self.out_dir / "user_photo_predictions_test.csv")
        self.assertEqual(len(test_csv_rows), 3)
        for row in test_csv_rows:
            self.assertEqual(row["eval_split"], "test")
            self.assertEqual(row["evaluation_run_id"], res_test["evaluation_run_id"])
            self.assertEqual(row["frozen_config_file_sha256"], expected_sha)

        # Verify previously saved val artifacts remain byte-for-byte preserved
        self.assertEqual((self.out_dir / "user_photo_predictions_val.csv").read_bytes(), val_pred_bytes)
        self.assertEqual((self.out_dir / "user_photo_summary_val.json").read_bytes(), val_sum_bytes)
        preserved_val = res_test["artifact_tracking"]["preserved_split_artifacts"]["val"]
        self.assertFalse(preserved_val["from_current_run"])
        self.assertTrue(preserved_val["matches_current_manifests"])
        self.assertFalse(preserved_val["stale_relative_to_current_manifests"])

    def test_invalid_integrity_blocks_inference_and_clears_stale_target_predictions(self) -> None:
        self._populate_clean_val_and_test_manifests()
        frozen_cfg_path = self._write_fixture_frozen_config()

        # Produce valid val & test prediction files first
        evaluate_user_photos(
            self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
            out_dir=self.out_dir, eval_split="val", frozen_config_path=frozen_cfg_path,
        )
        evaluate_user_photos(
            self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
            out_dir=self.out_dir, eval_split="test", frozen_config_path=frozen_cfg_path,
        )
        self.assertTrue((self.out_dir / "user_photo_predictions_val.csv").is_file())
        self.assertTrue((self.out_dir / "user_photo_predictions_test.csv").is_file())

        # Now inject a mandatory integrity violation (exact catalog duplicate) into query_manifest_v2.csv
        self.cards["pokemon::card_2"].save(self.queries_dir / "photos/dup_cat.png")
        rows = read_csv(self.queries_dir / "query_manifest_v2.csv")
        rows.append({
            "image_path": "photos/dup_cat.png", "expected_franchise": "pokemon",
            "true_card_id": "pokemon::card_2", "catalog_membership": "in_catalog",
            "category": "known_card", "capture_group": "session_val_99",
            "source_provenance": "fixture_camera_test", "split": "val",
            "independence_evidence": "Duplicate catalog scan", "notes": "",
        })
        write_csv(self.queries_dir / "query_manifest_v2.csv", rows, list(rows[0].keys()))

        calls = 0
        orig_knn = self.knn_pipe.predict_image
        orig_ga = self.ga_pipe.predict_image
        self.knn_pipe.predict_image = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Inference must be blocked!"))
        self.ga_pipe.predict_image = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Inference must be blocked!"))
        try:
            # Re-run val -> blocked, stale val predictions removed, old test file flagged stale vs current manifests
            res_val_bad = evaluate_user_photos(
                self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
                out_dir=self.out_dir, eval_split="val", frozen_config_path=frozen_cfg_path,
            )
            self.assertFalse(res_val_bad["inference_executed"])
            self.assertEqual(res_val_bad["inference_blocked_reason"], "mandatory_integrity_checks_failed")
            self.assertFalse((self.out_dir / "user_photo_predictions_val.csv").exists())
            self.assertIn("user_photo_predictions_val.csv", res_val_bad["artifact_tracking"]["stale_files_removed"])
            self.assertTrue((self.out_dir / "user_photo_predictions_test.csv").is_file())
            self.assertTrue(
                res_val_bad["artifact_tracking"]["preserved_split_artifacts"]["test"]["stale_relative_to_current_manifests"]
            )

            # Re-run test -> blocked, stale test predictions removed as well
            res_test_bad = evaluate_user_photos(
                self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe,
                out_dir=self.out_dir, eval_split="test", frozen_config_path=frozen_cfg_path,
            )
            self.assertFalse(res_test_bad["inference_executed"])
            self.assertFalse((self.out_dir / "user_photo_predictions_test.csv").exists())
            self.assertIn("user_photo_predictions_test.csv", res_test_bad["artifact_tracking"]["stale_files_removed"])
        finally:
            self.knn_pipe.predict_image = orig_knn
            self.ga_pipe.predict_image = orig_ga
        self.assertEqual(calls, 0)

    def test_invalid_eval_split_raises_value_error(self) -> None:
        self._write_empty_manifests()
        for bad_split in ("both", "all", "train", "", "val_and_test"):
            with self.assertRaises(ValueError):
                evaluate_user_photos(
                    self.queries_dir, self.catalog_rows, self.knn_pipe, self.ga_pipe, eval_split=bad_split
                )


if __name__ == "__main__":
    unittest.main()
