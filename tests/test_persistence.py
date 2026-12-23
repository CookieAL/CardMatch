"""Isolated unit & recovery tests for tcg.persistence (zero real data touched)."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from tcg.persistence import (
    ARCHIVE_META,
    EXTRACT_MARKER,
    acquire_persistent,
    build_persistent_archive,
    check_storage,
    load_project_into_work,
    restore_archive_to_local,
    sanitize_log,
    sync_source_zip,
    sync_url_cache,
    validate_zip_members,
    verify_extracted_dir,
    verify_persistent_archive,
)


def _make_fake_dataset(root: Path, n_files: int = 4) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "sub").mkdir(exist_ok=True)
    for i in range(n_files):
        (root / "sub" / f"card_{i}.jpg").write_bytes(f"fake-jpeg-data-{i}".encode() * 20)
    (root / "meta.csv").write_text("id,name\n1,Test\n", encoding="utf-8")
    return root


class PersistenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tcg_persist_test_"))
        self.work = self.tmp / "work"
        self.raw_cache = self.tmp / "drive_raw_cache"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sanitize_log_strips_urls_and_tokens(self):
        msg = "Failed GET https://storage.googleapis.com/secret?token=abc123\nsecond line"
        cleaned = sanitize_log(msg)
        self.assertNotIn("googleapis", cleaned)
        self.assertNotIn("abc123", cleaned)
        self.assertIn("[URL]", cleaned)
        msg2 = "Error KAGGLE_API_TOKEN=supersecret123 failed"
        self.assertNotIn("supersecret123", sanitize_log(msg2))

    def test_zip_slip_and_absolute_member_rejected(self):
        bad_zip = self.tmp / "evil.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../escape.txt", "pwned")
        with zipfile.ZipFile(bad_zip, "r") as zf:
            with self.assertRaises(ValueError):
                validate_zip_members(zf, self.tmp / "dest")

        abs_zip = self.tmp / "abs.zip"
        with zipfile.ZipFile(abs_zip, "w") as zf:
            zf.writestr("/etc/passwd", "x")
        with zipfile.ZipFile(abs_zip, "r") as zf:
            with self.assertRaises(ValueError):
                validate_zip_members(zf, self.tmp / "dest")

    def test_acquire_cache_hit_restore_and_corruption_recovery(self):
        fake_dl_root = self.tmp / "kaggle_fake"
        calls = []

        def fake_download(dl_handle: str) -> str:
            calls.append(dl_handle)
            game = "pokemon" if "pokemon" in dl_handle else "yugioh"
            ver = "9" if game == "pokemon" else "2"
            d = fake_dl_root / game / "versions" / ver
            _make_fake_dataset(d, n_files=5 if game == "pokemon" else 3)
            return str(d)

        # 1. Cold start: downloads both, archives both, writes local markers
        roots1, sources1, statuses1 = acquire_persistent(
            self.work, self.raw_cache, download_fn=fake_download
        )
        self.assertEqual(statuses1["yugioh"], "downloaded_and_archived")
        self.assertEqual(statuses1["pokemon"], "downloaded_and_archived")
        self.assertEqual(len(calls), 2)
        self.assertTrue((roots1["pokemon"] / EXTRACT_MARKER).is_file())

        # 2. Warm start: reuses validated local cache without downloading or restoring
        roots2, _, statuses2 = acquire_persistent(
            self.work, self.raw_cache, download_fn=fake_download
        )
        self.assertEqual(statuses2["yugioh"], "local_cache_hit")
        self.assertEqual(statuses2["pokemon"], "local_cache_hit")
        self.assertEqual(len(calls), 2)

        # 3. Fresh runtime simulation: wipe local work only -> restores from Drive archive!
        shutil.rmtree(self.work)
        roots3, _, statuses3 = acquire_persistent(
            self.work, self.raw_cache, download_fn=fake_download
        )
        self.assertEqual(statuses3["yugioh"], "restored_from_drive_archive")
        self.assertEqual(statuses3["pokemon"], "restored_from_drive_archive")
        self.assertEqual(len(calls), 2)
        self.assertTrue(verify_extracted_dir(roots3["yugioh"])[0])

        # 4. Corrupt one Drive archive + wipe local -> quarantines ONLY corrupted source and re-downloads ONLY that one!
        shutil.rmtree(self.work)
        ygo_arch_dir = self.raw_cache / "yugioh" / "v2"
        meta = json.loads((ygo_arch_dir / ARCHIVE_META).read_text())
        arch_file = ygo_arch_dir / meta["archive_file"]
        raw_bytes = bytearray(arch_file.read_bytes())
        raw_bytes[-10] ^= 0xFF  # Flip one byte to simulate corruption
        arch_file.write_bytes(bytes(raw_bytes))

        roots4, _, statuses4 = acquire_persistent(
            self.work, self.raw_cache, download_fn=fake_download
        )
        self.assertEqual(statuses4["pokemon"], "restored_from_drive_archive")
        self.assertEqual(statuses4["yugioh"], "downloaded_and_archived")
        self.assertEqual(len(calls), 3)
        self.assertIn("/versions/2", calls[-1])  # Pinned version respected!

    def test_partial_failure_preserves_completed_source(self):
        fake_dl_root = self.tmp / "kaggle_partial"
        fail_pokemon = {"flag": True}

        def flaky_download(dl_handle: str) -> str:
            if "pokemon" in dl_handle and fail_pokemon["flag"]:
                raise RuntimeError("Simulated interrupted download https://signed.url/secret?token=xyz")
            game = "pokemon" if "pokemon" in dl_handle else "yugioh"
            ver = "9" if game == "pokemon" else "2"
            d = fake_dl_root / game / "versions" / ver
            _make_fake_dataset(d, n_files=3)
            return str(d)

        with self.assertRaises(RuntimeError) as ctx:
            acquire_persistent(self.work, self.raw_cache, download_fn=flaky_download)
        self.assertNotIn("signed.url", str(ctx.exception))
        # Yu-Gi-Oh! archive MUST already be persisted in Drive!
        ok, _, _ = verify_persistent_archive(self.raw_cache / "yugioh" / "v2")
        self.assertTrue(ok)

        # Retry after failure resolved: yugioh is cache hit, only pokemon downloads!
        fail_pokemon["flag"] = False
        _, _, statuses = acquire_persistent(self.work, self.raw_cache, download_fn=flaky_download)
        self.assertEqual(statuses["yugioh"], "local_cache_hit")
        self.assertEqual(statuses["pokemon"], "downloaded_and_archived")

    def test_version_substitution_blocked(self):
        fake_dl_root = self.tmp / "kaggle_ver"

        def dl_v2(dl_handle: str) -> str:
            game = "pokemon" if "pokemon" in dl_handle else "yugioh"
            d = fake_dl_root / game / "versions" / "2"
            _make_fake_dataset(d, n_files=2)
            return str(d)

        acquire_persistent(self.work, self.raw_cache, games=("yugioh",), download_fn=dl_v2)
        # Wipe local & Drive archive so it tries to download pinned v2, but downloader returns v3!
        shutil.rmtree(self.work)
        shutil.rmtree(self.raw_cache / "yugioh" / "v2")

        def dl_wrong_version(dl_handle: str) -> str:
            d = fake_dl_root / "yugioh" / "versions" / "3"
            _make_fake_dataset(d, n_files=2)
            return str(d)

        with self.assertRaises(RuntimeError) as ctx:
            acquire_persistent(self.work, self.raw_cache, games=("yugioh",), download_fn=dl_wrong_version)
        self.assertIn("Version mismatch", str(ctx.exception))

    def test_url_cache_and_source_sync(self):
        lc = self.tmp / "local_url"
        dc = self.tmp / "drive_url"
        lc.mkdir()
        (lc / "abc").write_bytes(b"img1")
        res1 = sync_url_cache(lc, dc)
        self.assertEqual(res1, {"restored": 0, "persisted": 1})
        shutil.rmtree(lc)
        res2 = sync_url_cache(lc, dc)
        self.assertEqual(res2, {"restored": 1, "persisted": 0})
        self.assertEqual((lc / "abc").read_bytes(), b"img1")

        # Source sync & priority of canonical project/ over stale zip
        home = self.tmp / "home"
        proj = home / "project"
        (proj / "tcg").mkdir(parents=True)
        (proj / "tcg" / "catalog.py").write_text("# v2", encoding="utf-8")
        sync_source_zip(proj, home / "tcg_colab_source.zip")
        # Edit project without re-zipping -> load_project_into_work must still prefer project/!
        (proj / "tcg" / "catalog.py").write_text("# v3", encoding="utf-8")
        loaded = load_project_into_work(home, self.work)
        self.assertEqual((loaded / "tcg" / "catalog.py").read_text(), "# v3")

        storage = check_storage(self.work, home)
        self.assertIn("local", storage)
        self.assertIn("drive", storage)


if __name__ == "__main__":
    unittest.main()
