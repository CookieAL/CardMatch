from pathlib import Path
from random import Random
from tempfile import mkdtemp

import numpy as np
from PIL import Image, ImageDraw

from .common import GAMES, SMOKE, read_csv, read_json, write_csv, write_json
from .data import INPUT, audit, template
from .experiment import evaluate, predict, train
from .features import columns, decode, extract
from .model import vote
from .report import report
from .splitting import verify


def generate(data):
    palette = [(220, 60, 40), (30, 170, 80), (60, 70, 190), (220, 165, 30)]
    rng = Random(491)
    for i, color in enumerate(palette):
        # Nomor cetakan sengaja dipakai ulang lintas game.
        directory = data/"raw"/GAMES[i//2]/f"DEMO-{1+i%2:03}"
        directory.mkdir(parents=True)
        for session in range(10):
            image = Image.new("RGB", (112, 160), tuple(rng.randrange(20, 60) for _ in range(3)))
            draw = ImageDraw.Draw(image)
            x, y = rng.randrange(5, 18), rng.randrange(10, 28)
            draw.rectangle((x, y, 101, 144), fill=color)
            draw.ellipse((x+10, y+10, x+43+i*5, y+51), fill=(225, 228, 201))
            image.save(directory/f"session-{session:02}.png")
    original = data/"raw/pokemon/DEMO-001/session-00.png"
    (original.parent/"copy.png").write_bytes(original.read_bytes())
    (original.parent/"broken.png").write_bytes(b"SMOKE TEST unreadable")
    template(data)
    rows = read_csv(data/"manifest.csv")
    for row in rows:
        stem = Path(row["path"]).stem
        row["group_id"] = stem
        if stem == "copy" or (stem == "session-00" and row["game"] == "yugioh"):
            row["group_id"] = "alias-session-00"
    fields = ["kind", *INPUT]
    rows = [dict(kind=SMOKE, **r) for r in rows]
    write_csv(data/"manifest.csv", rows, fields)
    source = dict(kind=SMOKE, datasets={g: dict(grouping_evidence="Sesi generator independen.",
                  url=None, version="fixture-1", uploader=None, license=None) for g in GAMES},
                  limitations="Geometri sintetis. Tidak mewakili kartu atau kinerja pada data nyata.")
    write_json(data/"source.json", source)
    return rows


def smoke(root):
    root.mkdir(parents=True, exist_ok=True)
    base = Path(mkdtemp(prefix="SMOKE-TEST-", dir=root)).resolve()
    data, run = base/"data", base/"run"
    rows = generate(data)
    info = audit(data/"manifest.csv", data/"source.json", run, SMOKE)
    assert info["usable_real"] == 0 and info["minimum_100_real_met"] is False
    assert info["audit_counts"] == {"accepted": 40, "duplicate": 1, "unreadable": 1}
    split = read_csv(run/"split_manifest.csv")
    verify(split)
    assert len({r["group_id"] for r in split}) == 10
    assert len({r["pixel_sha256"] for r in split}) == 40
    assert {r["group_id"] for r in split if "00.png" in r["path"] or "copy.png" in r["path"]} == {"alias-session-00"}
    first = split[0]
    vector = extract(decode((data/first["path"]).read_bytes()))
    assert vector.shape == (256,)
    cells = vector.reshape(16, 16)
    for lo, hi in ((0, 8), (8, 12), (12, 16)):
        np.testing.assert_allclose(cells[:, lo:hi].sum(axis=1), 1)
    mask = "0100000000100000"
    np.testing.assert_array_equal(vector[columns(mask)], cells[[1, 10]].flatten())
    np.testing.assert_array_equal(vote(np.array([[2, 1, 0], [0, 2, 2]])), [0, 2])
    train(run)
    assert not (run/"test_summary.csv").exists()
    assert len(read_csv(run/"ga_history.csv")) == 3*30
    evaluate(run)
    predictions = read_csv(run/"test_predictions.csv")
    for r in predictions:
        for name in ("baseline", "ga"):
            result = predict(run, data/r["path"], name)
            assert result["predicted_id"] == r[name+"_prediction"] and len(result["neighbors"]) == 3
            assert result["game"] == result["predicted_id"].split("::")[0]
    trace = predict(run, data/predictions[0]["path"])
    write_json(run/"prediction_example.json", dict(image=predictions[0]["path"], **trace))

    # Simulasikan satu asal per ID dengan beberapa berkas untuk setiap asal.
    def fixture(name, items, blocked=False):
        manifest = data/(name+".csv")
        write_csv(manifest, items, ["kind", *INPUT])
        dest = base/name
        try:
            audit(manifest, data/"source.json", dest, SMOKE)
        except ValueError:
            if not blocked:
                raise
            assert read_json(dest/"run_info.json")["phase"] == "blocked"
        else:
            assert not blocked
        return dest

    one = [dict(r, group_id=r["game"]+"-"+r["card_id"]) for r in rows]
    failed = fixture("one-original", one, blocked=True)
    assert all(c["status"] == "excluded" for c in read_csv(failed/"catalog.csv"))
    small = [r for r in rows if Path(r["path"]).stem.startswith("session-")]
    small = [dict(r, group_id=Path(r["path"]).stem) for r in small]
    official = [dict(r, split=("test" if r["group_id"].endswith("09") else "train")) for r in small]
    partial = read_csv(fixture("fixed-test", official)/"split_manifest.csv")
    assert {r["path"] for r in partial if r["split"] == "test"} == {r["path"] for r in official if r["split"] == "test"}
    official = [dict(r, split="val") if r["group_id"].endswith("08") else r for r in official]
    full = read_csv(fixture("official", official)/"split_manifest.csv")
    assert {r["path"]: r["split"] for r in full} == {r["path"]: r["split"] for r in official}
    fixture("unknown-group", [dict(small[0], group_id=""), *small[1:]], blocked=True)
    fixture("label-conflict", [*small, dict(small[0], card_id="CONFLICT")], blocked=True)
    fixture("split-conflict", [*official, dict(official[0], split="test")], blocked=True)
    mixed = [r for r in small if r["game"] == "pokemon" or r["card_id"] == "DEMO-001"
             or r["group_id"] == "session-00"]
    coverage = read_json(fixture("unequal-catalog", mixed)/"run_info.json")["ids_by_game"]
    assert coverage["pokemon"]["included"] == 2 and coverage["yugioh"]["included"] == 1
    assert coverage["yugioh"]["excluded"] == 1

    # Uji laporan katalog besar dengan satu salah-game dan satu salah-ID dalam game.
    dest = base/"large-report"
    dest.mkdir()
    labels = [f"pokemon::DEMO-{i:02}" for i in range(20)] + ["yugioh::DEMO-00"]
    cases = [dict(path=f"example-{i}", game=label.split("::")[0], label=label, group_id="demo")
             for i, label in enumerate(labels)]
    truth = np.arange(21)
    wrong = truth.copy()
    wrong[[0, 20]] = [1, 0]
    report(dest, SMOKE, labels, cases, truth, {"baseline": wrong, "ga": truth},
           {"baseline": "1"*16, "ga": mask})
    by_game = read_csv(dest/"per_game.csv")
    assert float(by_game[0]["exact_id_accuracy"]) == 19/20
    assert float(by_game[1]["macro_f1"]) == 0
    assert sum(int(r["count"]) for r in read_csv(dest/"confusion_baseline.csv")) == 21
    print(f"{SMOKE} | PASS | {run}")
