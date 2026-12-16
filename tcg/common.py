import csv
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

GAMES = ("pokemon", "yugioh")
SPLITS = ("train", "val", "test")
SMOKE = "SMOKE TEST"
FEATURES = dict(version=1, orientation="EXIF", color="RGB to OpenCV HSV uint8",
                width=160, height=224, resize="bilinear", grid=[4, 4],
                bins=[8, 4, 4], upper_bounds=[180, 256, 256], normalize="per channel")
GA = dict(population=20, generations=30, tournament=3, crossover=0.8,
          mutation=1/16, elites=1, penalty=0.02, seeds=[11, 22, 33])
KNN = dict(k=3, metric="euclidean", weights="uniform", scaler="StandardScaler")
SPLIT_SEED = 2026


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protocol():
    names = ["numpy", "Pillow", "opencv-python-headless", "scikit-learn", "scipy", "matplotlib"]
    modules = ["features.py", "splitting.py", "data.py", "model.py", "genetic.py"]
    return dict(features=FEATURES, knn=KNN, ga=GA, split_seed=SPLIT_SEED,
                versions={name: version(name) for name in names},
                implementation={name: file_hash(Path(__file__).with_name(name)) for name in modules},
                python=sys.version.split()[0])


def machine():
    return dict(system=platform.platform(), cpu=platform.processor() or platform.machine())


def checked_path(root, relative):
    path = Path(relative)
    result = (root / path).resolve()
    if not relative or path.is_absolute() or path.drive or not result.is_relative_to(root):
        raise ValueError(f"Path harus relatif di dalam folder data: {relative}")
    return result
