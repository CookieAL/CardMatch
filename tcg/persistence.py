"""Manajemen Persistensi Arsip Dataset Mentah, Validasi Integritas, Pemulihan, dan Sinkronisasi Kode.

Tujuan utama modul ini:
- Menyimpan unduhan dataset Kaggle sebagai arsip ZIP berversi tunggal di Google Drive
  (`ZIP_STORED` untuk gambar terkompresi, `ZIP_DEFLATED` untuk CSV/JSON) agar tahan terhadap
  reset runtime Colab tanpa membebani Drive FUSE dengan 35.000+ file kecil.
- Menyimpan tiap sumber secara independen agar gangguan pada satu sumber tidak menghapus sumber lain.
- Memvalidasi keamanan path arsip (proteksi zip-slip), SHA-256, jumlah file, dan penanda ekstrak.
- Mengunci versi dataset di `pinned_versions.json` agar tidak berubah diam-diam.
- Menyinkronkan folder kode kanonik `project/tcg` dengan `tcg_colab_source.zip` dan `source_manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .common import digest, file_hash, read_json, write_json
from .sources import HANDLES

COMPRESSED_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".avif", ".gif", ".gz", ".zip", ".bz2", ".xz", ".7z", ".mp4",
}
ARCHIVE_SCHEMA_VERSION = 1
EXTRACT_MARKER = "_EXTRACTED_OK.json"
ARCHIVE_META = "archive_meta.json"
PINNED_FILE = "pinned_versions.json"


def sanitize_log(text: Any) -> str:
    """Strip URLs and potential auth tokens from log/error messages."""
    s = str(text)
    s = re.sub(r"https?://\S+", "[URL]", s)
    s = re.sub(r"(?i)(token|key|password|secret|authorization|bearer)\s*[:=]\s*\S+", r"\1=[REDACTED]", s)
    return s.splitlines()[0] if s else ""


def check_storage(local_dir: Path, drive_dir: Path | None = None) -> dict[str, Any]:
    """Report observable local and Drive storage capacity with Drive FUSE caveat."""
    local_dir.mkdir(parents=True, exist_ok=True)
    lu = shutil.disk_usage(local_dir)
    info: dict[str, Any] = {
        "local": {
            "path": str(local_dir),
            "total_gb": round(lu.total / 1e9, 2),
            "used_gb": round(lu.used / 1e9, 2),
            "free_gb": round(lu.free / 1e9, 2),
        },
        "drive": None,
        "notes": [],
    }
    if drive_dir is not None and drive_dir.exists():
        du = shutil.disk_usage(drive_dir)
        info["drive"] = {
            "path": str(drive_dir),
            "total_gb": round(du.total / 1e9, 2),
            "used_gb": round(du.used / 1e9, 2),
            "free_gb": round(du.free / 1e9, 2),
        }
        if du.total == lu.total:
            info["notes"].append(
                "Drive FUSE reports total capacity equal to local VM disk; true server-side "
                "Google Drive ceiling cannot be independently confirmed via statvfs."
            )
    else:
        info["notes"].append("Drive directory not available for storage inspection.")
    return info


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    write_json(tmp, obj)
    tmp.replace(path)


def _slug(handle: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", handle).strip("_")


def validate_zip_members(zf: zipfile.ZipFile, dest_dir: Path) -> list[zipfile.ZipInfo]:
    """Validate every member path to prevent zip-slip, absolute paths, and symlinks."""
    dest_resolved = dest_dir.resolve()
    valid: list[zipfile.ZipInfo] = []
    for member in zf.infolist():
        name = member.filename
        if not name or name.startswith("/") or name.startswith("\\"):
            raise ValueError(f"Unsafe absolute archive member path: {name}")
        # Check Windows drive letter or parent traversal
        pure_parts = Path(name.replace("\\", "/")).parts
        if any(part == ".." for part in pure_parts) or (len(name) >= 2 and name[1] == ":"):
            raise ValueError(f"Unsafe traversal/drive archive member path: {name}")
        # Reject symlinks (Unix S_IFLNK = 0o120000 in upper 16 bits of external_attr)
        mode = member.external_attr >> 16
        if (mode & 0o170000) == 0o120000:
            raise ValueError(f"Symlink archive member rejected: {name}")
        # Lexical containment check against resolved destination (avoids tens of thousands of Drive FUSE lstat calls)
        target = Path(os.path.normpath(str(dest_resolved / Path(*pure_parts))))
        if not target.is_relative_to(dest_resolved):
            raise ValueError(f"Archive member escapes destination: {name}")
        valid.append(member)
    return valid


def _count_files_and_bytes(root: Path) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    for p in root.rglob("*"):
        if p.is_file() and p.name != EXTRACT_MARKER:
            count += 1
            total_bytes += p.stat().st_size
    return count, total_bytes


def _sample_file_manifest(root: Path, max_samples: int = 32) -> list[dict[str, Any]]:
    """Deterministic sample of relative paths + sizes + sha256 for fast integrity verification."""
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.name != EXTRACT_MARKER
    )
    if not files:
        return []
    if len(files) <= max_samples:
        chosen = files
    else:
        idxs = sorted({int(round(i * (len(files) - 1) / (max_samples - 1))) for i in range(max_samples)})
        chosen = [files[i] for i in idxs]
    return [
        {
            "rel": p.relative_to(root).as_posix(),
            "size": p.stat().st_size,
            "sha256": file_hash(p),
        }
        for p in chosen
    ]


def verify_extracted_dir(local_root: Path, expected_meta: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Check whether a local extracted dataset directory is complete and valid."""
    marker_path = local_root / EXTRACT_MARKER
    if not local_root.is_dir() or not marker_path.is_file():
        return False, "missing directory or extraction marker"
    try:
        marker = read_json(marker_path)
    except (OSError, ValueError) as exc:
        return False, f"unreadable extraction marker: {sanitize_log(exc)}"
    if marker.get("schema_version") != ARCHIVE_SCHEMA_VERSION:
        return False, "schema version mismatch"
    if expected_meta:
        for key in ("game", "handle", "version", "archive_sha256", "file_count"):
            if expected_meta.get(key) is not None and marker.get(key) != expected_meta.get(key):
                return False, f"marker {key} mismatch ({marker.get(key)} != {expected_meta.get(key)})"
    actual_count, actual_bytes = _count_files_and_bytes(local_root)
    if actual_count != marker.get("file_count") or actual_bytes != marker.get("uncompressed_bytes"):
        return False, (
            f"file count/bytes mismatch: got ({actual_count}, {actual_bytes}), "
            f"expected ({marker.get('file_count')}, {marker.get('uncompressed_bytes')})"
        )
    for item in marker.get("sample_files", []):
        p = local_root / item["rel"]
        if not p.is_file() or p.stat().st_size != item["size"] or file_hash(p) != item["sha256"]:
            return False, f"sample file check failed: {item['rel']}"
    return True, "ok"


def build_persistent_archive(
    source_dir: Path,
    archive_dir: Path,
    game: str,
    handle: str,
    version: str,
    source_info: dict[str, Any],
) -> dict[str, Any]:
    """Create a single-file validated ZIP archive in archive_dir atomically."""
    source_dir = Path(source_dir).resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"{_slug(handle)}_v{version}.zip"
    archive_path = archive_dir / archive_name
    part_path = archive_dir / (archive_name + ".part")
    meta_path = archive_dir / ARCHIVE_META

    # Clean stale partial file if present
    if part_path.exists():
        part_path.unlink()

    files = sorted(p for p in source_dir.rglob("*") if p.is_file() and p.name != EXTRACT_MARKER)
    if not files:
        raise ValueError(f"No files found in source directory: {source_dir}")

    uncompressed_bytes = 0
    # Build locally in /tmp if archive_dir is on Drive? No, streaming sequentially to Drive
    # works well, OR building locally and copying once avoids partial FUSE seeks.
    # Better: build in a local temp dir if archive_dir is under /content/drive to avoid ZIP central-dir seeks on FUSE!
    use_local_stage = str(archive_dir.resolve()).startswith("/content/drive")
    if use_local_stage:
        stage_root = Path(tempfile.mkdtemp(prefix=f"tcg_archive_{game}_", dir="/content/tcg-work" if Path("/content/tcg-work").exists() else "/tmp"))
        zip_target = stage_root / archive_name
    else:
        stage_root = None
        zip_target = part_path

    try:
        with zipfile.ZipFile(zip_target, "w", allowZip64=True) as zf:
            for idx, fpath in enumerate(files):
                rel = fpath.relative_to(source_dir).as_posix()
                uncompressed_bytes += fpath.stat().st_size
                comp = zipfile.ZIP_STORED if fpath.suffix.lower() in COMPRESSED_EXTS else zipfile.ZIP_DEFLATED
                zf.write(fpath, arcname=rel, compress_type=comp)
                if (idx + 1) % 5000 == 0:
                    print(f"[{game}] Archived {idx + 1}/{len(files)} files...", flush=True)

        archive_sha = file_hash(zip_target)
        archive_bytes = zip_target.stat().st_size

        if use_local_stage:
            print(f"[{game}] Copying archive ({archive_bytes / 1e9:.2f} GB) to Drive...", flush=True)
            shutil.copyfile(zip_target, part_path)
            if file_hash(part_path) != archive_sha:
                part_path.unlink(missing_ok=True)
                raise IOError(f"Drive copy SHA-256 verification failed for {archive_name}")
            part_path.replace(archive_path)
        else:
            zip_target.replace(archive_path)

        meta = {
            "schema_version": ARCHIVE_SCHEMA_VERSION,
            "game": game,
            "handle": handle,
            "version": str(version),
            "archive_file": archive_name,
            "archive_sha256": archive_sha,
            "archive_bytes": archive_bytes,
            "file_count": len(files),
            "uncompressed_bytes": uncompressed_bytes,
            "sample_files": _sample_file_manifest(source_dir),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_info": source_info,
        }
        _atomic_json(meta_path, meta)
        return meta
    finally:
        if stage_root is not None:
            shutil.rmtree(stage_root, ignore_errors=True)
        if part_path.exists():
            part_path.unlink(missing_ok=True)


def verify_persistent_archive(archive_dir: Path, verify_sha256: bool = True) -> tuple[bool, dict[str, Any] | None, str]:
    """Validate persistent archive metadata and optionally full SHA-256 checksum."""
    meta_path = archive_dir / ARCHIVE_META
    if not meta_path.is_file():
        return False, None, "archive_meta.json missing"
    try:
        meta = read_json(meta_path)
    except (OSError, ValueError) as exc:
        return False, None, f"corrupt archive_meta.json: {sanitize_log(exc)}"
    if meta.get("schema_version") != ARCHIVE_SCHEMA_VERSION:
        return False, meta, "unsupported archive schema version"
    archive_path = archive_dir / meta.get("archive_file", "")
    if not archive_path.is_file():
        return False, meta, "archive zip missing"
    if archive_path.stat().st_size != meta.get("archive_bytes"):
        return False, meta, f"archive size mismatch ({archive_path.stat().st_size} != {meta.get('archive_bytes')})"
    if verify_sha256:
        actual = file_hash(archive_path)
        if actual != meta.get("archive_sha256"):
            return False, meta, "archive SHA-256 mismatch (corrupt or truncated)"
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            members = validate_zip_members(zf, archive_dir / "_probe")
            file_members = [m for m in members if not m.is_dir()]
            if len(file_members) != meta.get("file_count"):
                return False, meta, f"zip member count mismatch ({len(file_members)} != {meta.get('file_count')})"
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        return False, meta, f"invalid zip archive: {sanitize_log(exc)}"
    return True, meta, "ok"


def restore_archive_to_local(archive_dir: Path, local_dest: Path, verify_sha256: bool = True) -> tuple[Path, dict[str, Any]]:
    """Safely extract a validated archive into local_dest atomically and write completion marker."""
    ok, meta, reason = verify_persistent_archive(archive_dir, verify_sha256=verify_sha256)
    if not ok or meta is None:
        raise ValueError(f"Persistent archive invalid in {archive_dir}: {reason}")

    # Reuse if already extracted and verified
    if verify_extracted_dir(local_dest, expected_meta=meta)[0]:
        return local_dest, meta

    archive_path = archive_dir / meta["archive_file"]
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".extract_{meta['game']}_", dir=local_dest.parent))
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            members = validate_zip_members(zf, stage_dir)
            for idx, m in enumerate(members):
                zf.extract(m, path=stage_dir)
                if (idx + 1) % 5000 == 0:
                    print(f"[{meta['game']}] Restored {idx + 1}/{len(members)} entries...", flush=True)
        marker = {
            "schema_version": ARCHIVE_SCHEMA_VERSION,
            "game": meta["game"],
            "handle": meta["handle"],
            "version": meta["version"],
            "archive_sha256": meta["archive_sha256"],
            "file_count": meta["file_count"],
            "uncompressed_bytes": meta["uncompressed_bytes"],
            "sample_files": meta["sample_files"],
            "restored_utc": datetime.now(timezone.utc).isoformat(),
            "source_info": meta["source_info"],
        }
        _atomic_json(stage_dir / EXTRACT_MARKER, marker)
        valid, msg = verify_extracted_dir(stage_dir, expected_meta=meta)
        if not valid:
            raise ValueError(f"Post-extraction verification failed: {msg}")
        if local_dest.exists():
            shutil.rmtree(local_dest)
        stage_dir.replace(local_dest)
        return local_dest, meta
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def _fetch_kaggle_metadata(handle: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "handle": handle,
        "url": "https://www.kaggle.com/datasets/" + handle,
        "retrieved": datetime.now(timezone.utc).date().isoformat(),
        "license": None,
    }
    try:
        resp = requests.get("https://api.kaggle.com/v1/datasets/view/" + handle, timeout=15)
        resp.raise_for_status()
        md = resp.json()
        info["license"] = md.get("licenseName")
        info["latest_version_at_retrieval"] = md.get("currentVersionNumber")
        info["total_bytes_reported"] = md.get("totalBytes")
    except (ValueError, requests.RequestException) as err:
        info["metadata_status"] = type(err).__name__
    return info


def _find_best_archive_dir(raw_cache_dir: Path, game: str, pinned_version: str | None) -> Path | None:
    game_dir = raw_cache_dir / game
    if not game_dir.is_dir():
        return None
    if pinned_version:
        candidate = game_dir / f"v{pinned_version}"
        if (candidate / ARCHIVE_META).is_file():
            return candidate
        return None
    # Pick highest version dir containing archive_meta.json
    candidates = sorted(
        (d for d in game_dir.iterdir() if d.is_dir() and (d / ARCHIVE_META).is_file()),
        key=lambda p: p.name,
    )
    return candidates[-1] if candidates else None


def _quarantine_corrupt(archive_dir: Path, reason: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bad = archive_dir.with_name(f"{archive_dir.name}.corrupt_{stamp}")
    try:
        archive_dir.rename(bad)
        write_json(bad / "corruption_report.json", {"reason": reason, "timestamp_utc": stamp})
    except OSError:
        pass


def acquire_persistent(
    work_dir: Path,
    raw_cache_dir: Path,
    local_dirs: dict[str, str | Path] | None = None,
    games: tuple[str, ...] = ("yugioh", "pokemon"),
    allow_version_update: bool = False,
    verify_archive_sha256: bool = True,
    download_fn: Any = None,
) -> tuple[dict[str, Path], dict[str, dict[str, Any]], dict[str, str]]:
    """Acquire both raw datasets with persistent Drive archives and validated local extraction.

    Order per game:
    1. Explicit local_dirs override.
    2. Valid local extracted cache in work_dir/raw/<game>/v<ver>.
    3. Valid persistent Drive archive in raw_cache_dir/<game>/v<ver> -> restored locally.
    4. Download missing/invalid game only (pinned to existing version unless allow_version_update),
       immediately persist archive to Drive, then prepare validated local working tree.

    Each source is persisted independently so an interruption in one does not discard the other.
    """
    work_dir = Path(work_dir)
    raw_cache_dir = Path(raw_cache_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_dir.mkdir(parents=True, exist_ok=True)

    pinned_path = raw_cache_dir / PINNED_FILE
    pinned: dict[str, dict[str, Any]] = read_json(pinned_path) if pinned_path.is_file() else {}

    roots: dict[str, Path] = {}
    sources: dict[str, dict[str, Any]] = {}
    statuses: dict[str, str] = {}
    failures: dict[str, str] = {}

    for game in games:
        handle = HANDLES[game]
        try:
            # 1. Explicit local override
            supplied = (local_dirs or {}).get(game)
            if supplied:
                root = Path(supplied)
                if not root.is_dir():
                    raise ValueError(f"Local override folder missing: {root}")
                info = _fetch_kaggle_metadata(handle)
                info["version"] = root.name if root.parent.name == "versions" else "local"
                info["local"] = True
                roots[game] = root
                sources[game] = info
                statuses[game] = "local_override"
                print(f"[{game}] Using explicit LOCAL_DIRS override: {root}", flush=True)
                continue

            pin_entry = pinned.get(game)
            pinned_version = str(pin_entry["version"]) if (pin_entry and not allow_version_update) else None
            archive_dir = _find_best_archive_dir(raw_cache_dir, game, pinned_version)

            # 2. Check existing Drive archive metadata & local extraction hit
            if archive_dir is not None:
                ok_meta, meta, reason = verify_persistent_archive(archive_dir, verify_sha256=False)
                if ok_meta and meta is not None:
                    local_dest = work_dir / "raw" / game / f"v{meta['version']}"
                    local_ok, _ = verify_extracted_dir(local_dest, expected_meta=meta)
                    if local_ok:
                        roots[game] = local_dest
                        sources[game] = meta["source_info"]
                        statuses[game] = "local_cache_hit"
                        print(f"[{game}] Reused validated local cache: {local_dest} ({meta['file_count']} files)", flush=True)
                        continue
                    # 3. Restore from Drive archive (full SHA-256 verification)
                    ok_full, meta_full, full_reason = verify_persistent_archive(archive_dir, verify_sha256=verify_archive_sha256)
                    if ok_full and meta_full is not None:
                        print(f"[{game}] Restoring persistent Drive archive v{meta_full['version']} to local disk...", flush=True)
                        restored, meta_restored = restore_archive_to_local(archive_dir, local_dest, verify_sha256=False)
                        roots[game] = restored
                        sources[game] = meta_restored["source_info"]
                        statuses[game] = "restored_from_drive_archive"
                        print(f"[{game}] Restored {meta_restored['file_count']} files -> {restored}", flush=True)
                        continue
                    else:
                        print(f"[{game}] Corrupt Drive archive detected ({full_reason}); quarantining and re-acquiring.", flush=True)
                        _quarantine_corrupt(archive_dir, full_reason)
                else:
                    print(f"[{game}] Invalid Drive archive metadata ({reason}); quarantining and re-acquiring.", flush=True)
                    _quarantine_corrupt(archive_dir, reason)

            # 4. Download missing/invalid source from Kaggle (respecting pinned version!)
            dl_handle = f"{handle}/versions/{pinned_version}" if pinned_version else handle
            print(f"[{game}] Downloading from Kaggle ({dl_handle})...", flush=True)
            if download_fn is not None:
                dl_root = Path(download_fn(dl_handle))
            else:
                import kagglehub
                dl_root = Path(kagglehub.dataset_download(dl_handle))
            if not dl_root.is_dir():
                raise ValueError(f"Download did not produce directory: {dl_root}")

            detected_version = dl_root.name if dl_root.parent.name == "versions" else (pinned_version or "unknown")
            if pinned_version and detected_version != pinned_version:
                raise ValueError(
                    f"Version mismatch for {game}: pinned v{pinned_version}, got v{detected_version}. "
                    "Refusing silent substitution."
                )

            info = _fetch_kaggle_metadata(handle)
            info["version"] = detected_version
            info["local"] = False

            target_archive_dir = raw_cache_dir / game / f"v{detected_version}"
            print(f"[{game}] Persisting versioned archive to {target_archive_dir}...", flush=True)
            meta = build_persistent_archive(
                source_dir=dl_root,
                archive_dir=target_archive_dir,
                game=game,
                handle=handle,
                version=detected_version,
                source_info=info,
            )

            # Update pinned version registry atomically immediately after this single source succeeds
            pinned[game] = {
                "handle": handle,
                "version": detected_version,
                "archive_sha256": meta["archive_sha256"],
                "file_count": meta["file_count"],
                "pinned_utc": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_json(pinned_path, pinned)

            # Mirror/mark local working directory cleanly in work_dir/raw/<game>/v<ver>
            local_dest = work_dir / "raw" / game / f"v{detected_version}"
            if local_dest.exists():
                shutil.rmtree(local_dest)
            local_dest.parent.mkdir(parents=True, exist_ok=True)
            # Move or copytree from kagglehub cache so we don't keep two 3.5GB copies on local disk
            try:
                shutil.copytree(dl_root, local_dest)
            except OSError:
                local_dest = dl_root
            marker = {
                "schema_version": ARCHIVE_SCHEMA_VERSION,
                "game": game,
                "handle": handle,
                "version": detected_version,
                "archive_sha256": meta["archive_sha256"],
                "file_count": meta["file_count"],
                "uncompressed_bytes": meta["uncompressed_bytes"],
                "sample_files": meta["sample_files"],
                "restored_utc": datetime.now(timezone.utc).isoformat(),
                "source_info": info,
            }
            _atomic_json(local_dest / EXTRACT_MARKER, marker)
            valid, msg = verify_extracted_dir(local_dest, expected_meta=meta)
            if not valid:
                raise ValueError(f"Local marker validation failed for {game}: {msg}")

            roots[game] = local_dest
            sources[game] = info
            statuses[game] = "downloaded_and_archived"
            print(f"[{game}] Complete! {meta['file_count']} files persisted ({meta['archive_bytes']/1e9:.2f} GB).", flush=True)
        except Exception as err:
            failures[game] = f"{type(err).__name__}: {sanitize_log(err)}"
            print(f"[{game}] FAILED: {failures[game]}", flush=True)

    if failures:
        done = [g for g in games if g in roots]
        raise RuntimeError(
            f"Akuisisi gagal untuk {list(failures)}. Sumber selesai tetap tersimpan: {done}. Detail: {failures}"
        )
    return roots, sources, statuses


def sync_url_cache(local_cache: Path, drive_cache: Path) -> dict[str, int]:
    """Bidirectional safe sync for verified URL image cache (atomic copies, no overwrite of valid files)."""
    local_cache.mkdir(parents=True, exist_ok=True)
    drive_cache.mkdir(parents=True, exist_ok=True)
    restored = 0
    persisted = 0
    for p in drive_cache.iterdir():
        if p.is_file() and not p.name.endswith(".part"):
            target = local_cache / p.name
            if not target.exists():
                tmp = target.with_suffix(".part")
                shutil.copyfile(p, tmp)
                tmp.replace(target)
                restored += 1
    for p in local_cache.iterdir():
        if p.is_file() and not p.name.endswith(".part"):
            target = drive_cache / p.name
            if not target.exists():
                tmp = target.with_suffix(".part")
                shutil.copyfile(p, tmp)
                tmp.replace(target)
                persisted += 1
    return {"restored": restored, "persisted": persisted}


def sync_source_zip(project_dir: Path, zip_path: Path) -> dict[str, Any]:
    """Synchronize canonical project_dir/tcg into zip_path atomically, excluding caches."""
    project_dir = Path(project_dir).resolve()
    pkg_dir = project_dir / "tcg"
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"Package directory missing: {pkg_dir}")
    files = sorted(
        p for p in pkg_dir.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    part = zip_path.with_suffix(".zip.part")
    manifest: dict[str, str] = {}
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            rel = p.relative_to(project_dir).as_posix()
            zf.write(p, arcname=rel)
            manifest[rel] = file_hash(p)
    part.replace(zip_path)
    zip_sha = file_hash(zip_path)
    meta = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "zip_path": str(zip_path),
        "zip_sha256": zip_sha,
        "file_count": len(files),
        "files": manifest,
    }
    _atomic_json(project_dir / "source_manifest.json", meta)
    return meta


def load_project_into_work(home_dir: Path, work_dir: Path, repo_url: str = "") -> Path:
    """Safely load canonical source into work_dir/source without stale files or overwriting edits.

    Priority:
    1. REPO_URL if explicitly provided.
    2. HOME_DIR/project/tcg (canonical editable source — preferred over ZIP so edits never vanish!).
    3. HOME_DIR/tcg_colab_source.zip (fallback if project/ is absent).
    """
    home_dir = Path(home_dir)
    work_dir = Path(work_dir)
    if repo_url:
        import subprocess
        dest = work_dir / "repo"
        if not dest.exists():
            subprocess.run(["git", "clone", "--depth", "1", repo_url, str(dest)], check=True)
        return dest

    canonical = home_dir / "project"
    dest = work_dir / "source"
    stage = work_dir / ".source_stage"
    if stage.exists():
        shutil.rmtree(stage)

    if (canonical / "tcg" / "catalog.py").is_file():
        shutil.copytree(
            canonical / "tcg",
            stage / "tcg",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.tmp", "*.part"),
        )
    elif (home_dir / "tcg_colab_source.zip").is_file():
        stage.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(home_dir / "tcg_colab_source.zip", "r") as zf:
            validate_zip_members(zf, stage)
            zf.extractall(stage)
    else:
        raise FileNotFoundError(
            f"Sumber kode tidak ditemukan di {canonical / 'tcg'} maupun {home_dir / 'tcg_colab_source.zip'}."
        )

    if dest.exists():
        shutil.rmtree(dest)
    stage.replace(dest)
    return dest
