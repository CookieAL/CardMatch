"""Katalog portabel. Arsip thumbnail dan matriks fitur mengikuti row_id yang sama."""
import io
import json
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler

from .common import FEATURES, digest, file_hash, read_csv, read_json, write_csv, write_json
from .features import decode, extract, pixel_hash
from .sources import inspect_tree, pokemon_records, yugioh_records

FIELDS = ["game","label","card_name","identity_level","set_code","collector_number","artwork_id",
          "dataset","source_record","source_path","group_id","provenance","image_role","width","height",
          "pixel_sha256","near_hash","near_review","row_id","outcome","reason"]
FILES = ["catalog.csv","audit.csv","features.npz","thumbnails.zip"]


def signature():
    import cv2
    import PIL
    code = {n:file_hash(Path(__file__).with_name(n)) for n in ("catalog.py","sources.py","features.py")}
    return dict(features=FEATURES, opencv=cv2.__version__, pillow=PIL.__version__, code=code)


def inspect_image(task):
    root, row = task
    if row.get("reason"):
        return row, None, None
    try:
        path = row.pop("_local", None) or root/row["source_path"]
        image = decode(path.read_bytes())
        w,h = image.size
        token = "/"+row["source_path"].lower()+"/"
        import re
        role = "full_front"
        for pattern, value in [(r"(?:^|[/_-])(?:cardback|card-back|backs?)(?:[./_-]|$)", "back"),
                               (r"(?:[/_-])(?:cropped|artwork)(?:[./_-]|$)", "artwork"),
                               (r"(?:[/_-])(?:thumbs?|thumbnails?|small)(?:[./_-]|$)", "thumbnail")]:
            if re.search(pattern, token):
                role = value
                break
        if role == "full_front" and (w < 100 or h < 140):
            role = "thumbnail"
        if role == "full_front" and not 0.62 <= w/h <= 0.82:
            role = "uncertain_crop"
        row.update(image_role=role, width=w, height=h)
        if role != "full_front":
            row["reason"] = "Perlu gambar depan utuh: "+role
            return row, None, None
        key = pixel_hash(image)
        row["pixel_sha256"] = key
        row["row_id"] = digest((row["game"]+"|"+row["source_path"]+"|"+key).encode())
        gray = np.asarray(image.convert("L").resize((9,8), Image.Resampling.LANCZOS))
        row["near_hash"] = np.packbits(gray[:,1:] > gray[:,:-1]).tobytes().hex()
        vector = extract(image).astype(np.float32)
        image.thumbnail((160,224))
        thumb = io.BytesIO()
        image.save(thumb, "JPEG", quality=78)
        return row, vector, thumb.getvalue()
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as err:
        row.update(image_role="unreadable", reason=str(err))
        return row, None, None


def build(roots, sources, store, work, kind="REAL"):
    setup = signature()
    work.mkdir(parents=True, exist_ok=True)
    store.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        stage = Path(temporary)
        todo = []
        for game, root in roots.items():
            files = inspect_tree(root)
            records = pokemon_records(root, files) if game=="pokemon" else yugioh_records(root, files, work/"url-cache")
            todo.extend((root, row) for row in records)
        audit, vec, exact, near = [], {}, defaultdict(list), defaultdict(list)
        # CPU batches bound outstanding decoded images; intensive writes stay local.
        with ThreadPoolExecutor(4) as pool, zipfile.ZipFile(stage/"thumbnails.zip","w") as thumbs:
            for start in range(0,len(todo),128):
                if start % 4096 == 0:
                    print("Audit dan ekstraksi",start,"/",len(todo),flush=True)
                for r,x,jpeg in pool.map(inspect_image,todo[start:start+128]):
                    audit.append(r)
                    r["outcome"] = "excluded"
                    if x is None:
                        continue
                    key = r["pixel_sha256"]
                    if key not in exact:
                        vec[key] = x
                        thumbs.writestr(key+".jpg",jpeg)
                        near[r["near_hash"]].append(key)
                    exact[key].append(r)
        # Three disjoint bit bands find every pair within two dHash bit flips.
        bands = defaultdict(list)
        similar = {}
        for value in near:
            number = int(value,16)
            for band, shift, width in [(0,0,21),(1,21,21),(2,42,22)]:
                bucket = bands[band,(number>>shift) & ((1<<width)-1)]
                for old in bucket:
                    if (old ^ number).bit_count() <= 2:
                        similar[value] = f"{old:016x}"
                        similar[f"{old:016x}"] = value
                bucket.append(number)
        kept = []
        for key, copies in exact.items():
            if len({r["label"] for r in copies}) != 1:
                for r in copies:
                    r["reason"] = "Konflik ID pada piksel identik; tinjau label."
                continue
            first, *duplicates = sorted(copies,key=lambda r:r["source_path"])
            for r in duplicates:
                r["reason"] = "Salinan piksel: "+first["source_path"]
            if len(near[first["near_hash"]]) > 1:
                first["near_review"] = "dHash sama, piksel berbeda; tinjau sumber."
            elif first["near_hash"] in similar:
                first["near_review"] = "Tinjau dHash dekat: "+similar[first["near_hash"]]
            first.update(outcome="included",reason="")
            kept.append(first)
        kept.sort(key=lambda r:(r["label"],r["row_id"]))
        if {r["game"] for r in kept} != {"pokemon","yugioh"}:
            raise ValueError("Katalog perlu gambar layak dari kedua game.")
        x = np.stack([vec[r["pixel_sha256"]] for r in kept])
        scaler = StandardScaler().fit(x)
        np.savez_compressed(stage/"features.npz", x=x, ids=[r["row_id"] for r in kept],
                            labels=[r["label"] for r in kept], mean=scaler.mean_,scale=scaler.scale_)
        write_csv(stage/"catalog.csv",kept,FIELDS)
        write_csv(stage/"audit.csv",audit,FIELDS)
        hashes = {n:file_hash(stage/n) for n in FILES}
        if signature() != setup:
            raise ValueError("Kode berubah selama persiapan. Jalankan ulang.")
        meta = dict(kind=kind, signature=setup,sources=sources,hashes=hashes)
        fp = digest(json.dumps(meta,sort_keys=True).encode())
        counts = {}
        for game in roots:
            rows = [r for r in audit if r["game"]==game]
            freq = Counter(r["label"] for r in kept if r["game"]==game)
            counts[game] = dict(source_records=len({r["source_record"] for r in rows}),
                                usable=sum(freq.values()),ids=len(freq),excluded=sum(r["outcome"]=="excluded" for r in rows),
                                images_per_id=dict(Counter(freq.values())),near_review=sum(bool(r.get("near_review")) for r in rows))
        meta.update(fingerprint=fp, counts=counts, meets_100_real=(kind=="REAL" and len(kept)>=100),
                    capture_provenance="Tidak ada bukti sesi dalam sumber. Default katalog referensi k=1.",
                    role_limitation="Filter nama, rasio, resolusi dan pemeriksaan contoh; gambar ambigu perlu tinjauan.")
        write_json(stage/"run_info.json",meta)
        dest = store/fp
        dest.mkdir(exist_ok=True)
        for name in FILES+["run_info.json"]:
            tmp = dest/(name+".part")
            shutil.copyfile(stage/name,tmp)
            tmp.replace(dest/name)
        pointer = store/"current.part"
        pointer.write_text(fp,encoding="ascii")
        pointer.replace(store/"current")
    return load(store)


def load(store):
    directory = store/(store/"current").read_text(encoding="ascii").strip()
    info = read_json(directory/"run_info.json")
    if info["signature"] != signature():
        raise ValueError("Ekstraktor/parser berubah. Siapkan snapshot baru.")
    for name in FILES:
        if file_hash(directory/name) != info["hashes"][name]:
            raise ValueError(f"Artefak berubah: {name}")
    rows = read_csv(directory/"catalog.csv")
    with np.load(directory/"features.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"],[r["row_id"] for r in rows])
        np.testing.assert_array_equal(data["labels"],[r["label"] for r in rows])
        return directory, info, rows, data["x"], (data["mean"],data["scale"])


def thumbnail(directory,row):
    with zipfile.ZipFile(directory/"thumbnails.zip") as archive:
        return decode(archive.read(row["pixel_sha256"]+".jpg"))

