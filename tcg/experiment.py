from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .common import checked_path, file_hash, protocol, read_csv, read_json, write_csv, write_json
from .features import decode, extract
from .genetic import FULL, search
from .model import Model
from .report import report
from .splitting import verify


def checked_info(run):
    info = read_json(run/"run_info.json")
    if info["protocol"] != protocol():
        raise ValueError("Versi atau protokol berubah. Buat run baru.")
    return info


@contextmanager
def run_stage(run, expected):
    # O_EXCL mencegah dua penulis. Hapus lock hanya jika kita pemiliknya.
    lock = run/".writing"
    with lock.open("x"):
        pass
    try:
        info = checked_info(run)
        if info["phase"] != expected:
            raise ValueError(f"Tahap saat ini {info['phase']}; perlu {expected}. {info['blockers']}")
        manifest = Path(info["manifest"])
        source_path = Path(info["source_path"])
        if (file_hash(manifest) != info["manifest_hash"] or
            file_hash(run/"split_manifest.csv") != info["split_hash"] or
            file_hash(run/"audit.csv") != info["audit_hash"] or
            (read_json(source_path) if source_path.exists() else {}) != info["source"]):
            raise ValueError("Manifest, audit, split, atau sumber berubah. Audit ulang di run baru.")
        rows = read_csv(run/"split_manifest.csv")
        verify(rows)
        yield info, rows
        pending = run/"run_info.tmp"
        write_json(pending, info)
        pending.replace(run/"run_info.json")
    finally:
        lock.unlink()


def load_data(run, info, rows, splits):
    root = Path(info["manifest"]).parent
    selected = [r for r in rows if r["split"] in splits]
    x, y = [], []
    ids = {label: i for i, label in enumerate(info["labels"])}
    for r in selected:
        path = checked_path(root, r["path"])
        feature = run/"features"/(r["pixel_sha256"]+".npy")
        if file_hash(path) != r["file_sha256"] or file_hash(feature) != r["feature_sha256"]:
            raise ValueError(f"Gambar atau cache berubah: {path}. Buat run baru.")
        x.append(np.load(feature, allow_pickle=False))
        y.append(ids[r["label"]])
    return np.stack(x), np.array(y), selected


def train(run):
    with run_stage(run, "audited") as (info, rows):
        x, y, _ = load_data(run, info, rows, ["train"])
        val, truth, _ = load_data(run, info, rows, ["val"])
        winner, finalists, history, traces, baseline, pilot = search(
            x, y, val, truth, np.arange(len(info["labels"])), info["kind"])
        write_csv(run/"ga_history.csv", history, history[0].keys())
        finalists = [dict(**r, chosen=(r == winner)) for r in finalists]
        write_csv(run/"selected_regions.csv", finalists, finalists[0].keys())
        write_json(run/"ga_trace.json", dict(kind=info["kind"], examples=traces))
        selection = dict(kind=info["kind"], stage="validation", labels=info["labels"], winner=winner,
                         baseline=baseline, protocol=info["protocol"], split_hash=info["split_hash"])
        write_json(run/"selection.json", selection)
        info.update(phase="selected", chosen_seed=winner["seed"], chosen_mask=winner["mask"],
                    selection_hash=file_hash(run/"selection.json"), pilot=pilot)
        print(f"{info['kind']} | validasi | seed {winner['seed']} | mask {winner['mask']}")


def evaluate(run):
    with run_stage(run, "selected") as (info, rows):
        if file_hash(run/"selection.json") != info["selection_hash"]:
            raise ValueError("Hasil seleksi berubah.")
        choice = read_json(run/"selection.json")["winner"]
        # File yang dahulu dikecualikan juga dapat berubah menjadi data layak.
        root = Path(info["manifest"]).parent
        for row in read_csv(run/"audit.csv"):
            if row["outcome"] != "accepted":
                path = checked_path(root, row["path"])
                try:
                    current = file_hash(path)
                except OSError:
                    current = ""
                if current != row["file_sha256"]:
                    raise ValueError(f"Data audit berubah: {path}. Buat run baru.")
        masks = {"baseline": FULL, "ga": choice["mask"]}
        x, y, fitted = load_data(run, info, rows, ["train", "val"])
        models = {name: Model.fit(x, y, [r["path"] for r in fitted], info["labels"], mask)
                  for name, mask in masks.items()}
        test, truth, held_out = load_data(run, info, rows, ["test"])
        predictions = {name: model.predict(test) for name, model in models.items()}
        report(run, info["kind"], info["labels"], held_out, truth, predictions, masks)
        info["models"] = {}
        for name, model in models.items():
            path = run/f"model_{name}.npz"
            model.save(path)
            np.testing.assert_array_equal(Model.load(path).predict(test), predictions[name])
            info["models"][name] = dict(file=path.name, sha256=file_hash(path), fit="train+val",
                                        mask=masks[name], samples=len(y), kind=info["kind"])
        info["phase"] = "evaluated"
        print(f"{info['kind']} | evaluasi test selesai | {run/'test_summary.csv'}")


def predict(run, image, method="ga"):
    info = checked_info(run)
    if info["phase"] != "evaluated":
        raise ValueError("Evaluasi dan fitting final belum selesai.")
    meta = info["models"][method]
    path = run/meta["file"]
    if file_hash(path) != meta["sha256"]:
        raise ValueError("Sidik jari model tidak cocok.")
    model = Model.load(path)
    x = extract(decode(image.read_bytes()))[None, :]
    label = str(model.labels[model.predict(x)[0]])
    return dict(kind=info["kind"], method=method, predicted_id=label, game=label.split("::", 1)[0],
                neighbors=model.trace(x))
