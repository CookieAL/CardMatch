"""Jalankan: python -m tcg.colab_smoke. Semua data di runs/smoke."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageDraw

from .catalog import build,load
from .colab_demo import Demo
from .colab_experiment import final_test,pilot,plan,select
from .colab_knn import check_backend
from .common import SMOKE, read_csv,read_json,write_csv
from .features import columns,extract
from .genetic import FULL


def picture(n,session):
    rng = np.random.default_rng(n*1000+session)
    canvas = Image.new("RGB",(160,224),tuple(int(v) for v in rng.integers(15,150,3)))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((10+n*5,20,140,190),fill=["red","blue","green","orange"][n])
    draw.ellipse((20+session,40,95,100),fill="white")
    return canvas


def main():
    torch.set_num_threads(1)
    parent = Path("runs/smoke")
    parent.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="COLAB-SMOKE-TEST-",dir=parent)).resolve()
    roots = {g:work/g for g in ("pokemon","yugioh")}
    p = roots["pokemon"]/"demo"/"demo"
    y = roots["yugioh"]/"images_file"/"images_file"
    p.mkdir(parents=True)
    y.mkdir(parents=True)
    ids = ["pokemon::demo/1","pokemon::demo/2","yugioh::101","yugioh::102"]
    for n,path in enumerate([p/"Card-List-1-Rare.jpg",p/"Card-List-2-Rare.jpg",y/"101.jpg",y/"102.jpg"]):
        picture(n,0).save(path)
    write_csv(roots["yugioh"]/"all_ygo_cards.csv",
              [dict(id=str(101+i),name="Demo "+str(i),card_sets="A | B") for i in range(2)],["id","name","card_sets"])
    print(SMOKE,check_backend())
    pack = build(roots,{g:{"kind":SMOKE} for g in roots},work/"store",work/"tmp",SMOKE)
    folder,info,rows,x,_ = pack
    assert x.shape==(4,256) and columns("10"*8).sum()==128 and not info["meets_100_real"]
    assert [r["label"] for r in rows]==ids
    demo = Demo(load(work/"store"))
    for n,r in enumerate(rows):
        assert r["game"]==ids[n].split("::")[0] and demo.index.predict(x[n:n+1])[0][0]==ids[n]
    inputs = work/"queries"
    inputs.mkdir()
    examples = []
    for session,split in enumerate(("val","test"),1):
        for n in (0,2):
            name = f"q-{n}-{session}.png"
            picture(n,session).save(inputs/name)
            examples.append(dict(image_path=name,true_card_id=ids[n],group_id=f"shoot-{session}",split=split))
    path = inputs/"query_manifest.csv"
    fields = list(examples[0])
    write_csv(path,[dict(r,group_id="shared") for r in examples],fields)
    try:
        plan(pack,inputs)
    except ValueError as err:
        assert "dua split" in str(err)
    else:
        raise AssertionError("Grup bocor.")
    write_csv(path,examples,fields)
    exp = plan(pack,inputs)
    print(SMOKE,pilot(exp))
    assert select(exp,stop_after=7) is None
    resumed = select(plan(load(work/"store"),inputs))
    state = read_json(exp["run"]/"checkpoint.json")
    # Direktori percobaan pembanding bersih dengan input dan konfigurasi identik.
    other = dict(exp,run=work/"continuous")
    other["run"].mkdir()
    assert select(other)==resumed
    assert read_json(other["run"]/"checkpoint.json")==state
    select(exp)
    assert len(state["history"])==90
    compared = Demo(pack)
    assert len(compared.masks)==2 and set(compared.index.labels)==set(ids)
    assert len(final_test(exp))==2
    checks = read_csv(exp["run"]/"per_class.csv")
    assert {r["label"] for r in checks}=={ids[0],ids[2]}
    fresh = subprocess.check_output([sys.executable,"-m","tcg.colab_smoke","reload",str(work)],text=True)
    assert json.loads(fresh.strip())==[r["id"] for r in Demo(pack).identify(picture(0,2))]
    supervised = []
    for s in range(5):
        for n in (0,2):
            name = f"supervised-{n}-{s}.png"
            picture(n,s+8).save(inputs/name)
            supervised.append(dict(image_path=name,true_card_id=ids[n],group_id=f"burst-{s}",
                                   split=["train","train","train","val","test"][s],evidence=SMOKE))
    write_csv(inputs/"verified_groups.csv",supervised,supervised[0].keys())
    other = plan(pack,inputs)
    assert other["info"]["k"]==3
    select(other)
    final_test(other)
    assert read_json(other["run"]/"run_info.json")["candidate_rows"]==8
    print(SMOKE,"PASS",work)


if __name__=="__main__":
    if len(sys.argv)>1:
        demo = Demo(load(Path(sys.argv[2])/"store"))
        print(json.dumps([r["id"] for r in demo.identify(picture(0,2))]))
    else:
        main()

