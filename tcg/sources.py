"""Parser untuk dua snapshot Kaggle. Lokasi unduhan berasal dari kagglehub."""
import csv
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests

HANDLES = {"pokemon": "ellimaaac/pokemon-tcg-all-image-cards", "yugioh": "faresbbch/all-yu-gi-oh-cards"}
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif"}


def acquire(local=None):
    import kagglehub
    roots, sources, failures = {}, {}, {}
    for game, handle in HANDLES.items():
        try:
            supplied = (local or {}).get(game)
            root = Path(supplied or kagglehub.dataset_download(handle))
            if not root.is_dir():
                raise ValueError(f"Folder hilang: {root}")
            roots[game] = root
            version = root.name if root.parent.name == "versions" else None
            info = dict(handle=handle, url="https://www.kaggle.com/datasets/"+handle,
                        version=version, retrieved=datetime.now(timezone.utc).date().isoformat(),
                        license=None, local=bool(supplied))
            try:
                response = requests.get("https://api.kaggle.com/v1/datasets/view/"+handle, timeout=15)
                response.raise_for_status()
                metadata = response.json()
                info["license"] = metadata.get("licenseName")
                info["latest_version_at_retrieval"] = metadata.get("currentVersionNumber")
            except (ValueError, requests.RequestException) as err:
                info["metadata_status"] = type(err).__name__
            sources[game] = info
            print(game, root, info)
        except Exception as err:
            # Avoid signed download URLs and authentication headers in notebook logs.
            message = re.sub(r"https?://\S+", "[URL]", str(err)).splitlines()[0]
            failures[game] = f"{type(err).__name__}: {message}"
    if failures:
        raise RuntimeError(f"Cache unduhan yang berhasil tetap tersimpan. {failures}")
    return roots, sources


def inspect_tree(root):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    def sample(items):
        if not items:
            return []
        return [str(items[i].relative_to(root)) for i in sorted({0, len(items)//3, len(items)//2, len(items)-1})]
    print(root, Counter(p.suffix.lower() for p in files), sample(files))
    for path in [p for p in files if p.suffix.lower() in {".json", ".csv"}][:8]:
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                print(path.name, next(csv.reader(stream), []))
        else:
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
            print(path.name, list(obj)[:12] if isinstance(obj, dict) else list(obj[0])[:12] if obj else [])
    return files


def record(game, path, identity, name="", level="card", **extra):
    label = game+"::"+identity if identity else ""
    return dict(game=game, label=label, card_name=name, identity_level=level, source_path=path,
                dataset=HANDLES[game], group_id="catalog:"+label, provenance="unknown capture",
                **extra)


def pokemon_records(root, files):
    for p in files:
        if p.suffix.lower() not in IMAGES:
            continue
        rel = p.relative_to(root)
        set_name = p.parent.name if len(rel.parts)>1 else ""
        stem = p.stem.strip()
        # A set directory with a source scan identifier supports a local artwork ID.
        # Only explicitly structured card-list numbers are treated as collector numbers.
        numbered = re.search(r"card[-_ ]list[-_ ](\d+)(?:[-_ ]|$)", stem, re.I)
        number, name, code = (numbered[1] if numbered else ""), "", set_name
        modern = re.fullmatch(r"(.+?)_en_([A-Za-z]*\d+[A-Za-z]?)(?:_std)?(?:-(.+))?",stem,re.I)
        named = re.fullmatch(r"en_US-([^-]+)-([A-Za-z]*\d+[A-Za-z]?)-(.+)",stem,re.I)
        legacy = re.fullmatch(r"(.+?)-"+re.escape(set_name)+r"(?:-([a-z][a-z0-9]*))?-(\d+)",stem,re.I)
        match = modern or named
        if match:
            code, number, name = match.groups()
        elif legacy:
            name, code, number = legacy.groups()
        identity = f"{set_name}/{number or stem}"
        if named:
            # Classic Collection reuses the same number even within the same set prefix.
            identity = f"{set_name}/{code}/{number}/{name}"
        if not name and "+" in stem:
            words = [w for w in stem.split("+") if w.lower() not in {"30c","30th","celebration"} and not w.isdigit()]
            name = " ".join(words)
        yield record("pokemon", rel.as_posix(), identity, (name or "").replace("_"," ").replace("-"," "),
                     level="printing" if number else "artwork",
                     set_code=code or set_name, collector_number=number, artwork_id="" if number else stem,
                     source_record=rel.as_posix())


def fetch_supplied(url, cache):
    if urlsplit(url).scheme not in ("https", "http"):
        raise ValueError("Skema URL gambar tidak didukung.")
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache/hashlib.sha256(url.encode()).hexdigest()
    if not dest.exists():
        time.sleep(0.6)
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        from .features import decode
        decode(resp.content)
        temp = dest.with_suffix(".part")
        temp.write_bytes(resp.content)
        temp.replace(dest)
    return dest


def yugioh_records(root, files, cache):
    table = next((p for p in files if p.name == "all_ygo_cards.csv"), None)
    if not table:
        raise ValueError("all_ygo_cards.csv tidak ditemukan; tinjau skema unduhan.")
    indexed = {}
    for p in files:
        if p.suffix.lower() in IMAGES:
            indexed.setdefault(p.stem, []).append(p)
    with table.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "name"}.issubset(reader.fieldnames or []):
            raise ValueError("Skema CSV Yu-Gi-Oh! berubah.")
        for item in reader:
            ident = item["id"].strip()
            images = indexed.pop(ident, [])
            for path in images or [None]:
                rel = path.relative_to(root).as_posix() if path else ""
                r = record("yugioh", rel, ident, item["name"], source_record=ident)
                if not path:
                    url = item.get("image_url") or ""
                    if url:
                        r["source_path"] = url
                        try:
                            r["_local"] = fetch_supplied(url, cache)
                        except (ValueError, OSError, requests.RequestException) as err:
                            r["reason"] = "Gagal mengambil URL: "+type(err).__name__
                    else:
                        r["reason"] = "Gambar ID tidak ditemukan."
                yield r
    for paths in indexed.values():
        for p in paths:
            rel = p.relative_to(root)
            # The bundled extractor writes images_file/<card.id>.jpg even if CSV lookup failed.
            if p.stem.isdecimal() and "images_file" in rel.parts:
                yield record("yugioh",rel.as_posix(),p.stem,source_record=rel.as_posix())
            else:
                yield record("yugioh",rel.as_posix(),"",reason="ID gambar tidak dapat ditautkan.",
                             source_record=rel.as_posix())

