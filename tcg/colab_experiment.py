"""Rencana data, seleksi validasi dengan checkpoint, evaluasi test tersendiri."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score

from .colab_knn import Index
from .common import GA, checked_path, digest, file_hash, read_csv, read_json, write_csv, write_json
from .data import eligibility, split_mode
from .features import decode, extract, pixel_hash, regions
from .genetic import FULL, breed, ranking, repair
from .report import report
from .splitting import partition, verify


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    write_json(temp, obj)
    temp.replace(path)


def plan(pack, inputs, device=None):
    directory, meta, catalog, x, scaler = pack
    inputs.mkdir(parents=True, exist_ok=True)
    query_file = inputs/"query_manifest.csv"
    if not query_file.exists():
        write_csv(query_file,[],["image_path","true_card_id","group_id","split"])
    grouped = inputs/"verified_groups.csv"
    supervised = grouped.exists()
    source = grouped if supervised else query_file
    items = read_csv(source)
    if not items:
        return None
    labels = {r["label"] for r in catalog}
    known = {r["row_id"]:i for i,r in enumerate(catalog)}
    ref_groups = {r["group_id"] for r in catalog}
    hashes = {r["pixel_sha256"] for r in catalog} if not supervised else set()
    samples, groups = [], {}
    for item in items:
        label, group = item["true_card_id"].strip(), item["group_id"].strip()
        split = item.get("split","").strip()
        if label not in labels or not group or group in ref_groups:
            raise ValueError(f"Label atau asal query tidak valid: {label} / {group}")
        if groups.setdefault(group,split) != split:
            raise ValueError(f"Grup di dua split: {group}")
        row_id = item.get("row_id","").strip()
        if supervised and not item.get("evidence","").strip():
            raise ValueError("Isi bukti asal independen setiap baris verified_groups.csv.")
        if row_id:
            if not supervised or row_id not in known or catalog[known[row_id]]["label"] != label:
                raise ValueError("row_id tidak sesuai dengan katalog dan label.")
            ref = catalog[known[row_id]]
            path, identity = ref["source_path"], ref["pixel_sha256"]
            content_hash = identity
        else:
            path = item["image_path"]
            file = checked_path(inputs.resolve(),path)
            # Hanya sidik jari berkas test sebelum mask dikunci.
            content_hash = file_hash(file)
            identity = (content_hash if split=="test" and not supervised
                        else pixel_hash(decode(file.read_bytes())))
        if identity in hashes:
            raise ValueError(f"Duplikat query/referensi: {path}")
        hashes.add(identity)
        samples.append(dict(path=path,label=label,game=label.split("::",1)[0],group_id=group,
                            split=split,official_split=split,row_id=row_id,pixel_sha256=identity,
                            content_hash=content_hash,evidence=item.get("evidence","")))
    if supervised:
        mode = split_mode(samples)
        by_class = defaultdict(list)
        for r in samples:
            by_class[r["label"]].append(r)
        samples = [r for rs in by_class.values() if not eligibility(rs,mode) for r in rs]
        if {r["game"] for r in samples} != {"pokemon","yugioh"}:
            raise ValueError("Grup independen belum cukup di kedua game untuk eksperimen k=3.")
        partition(samples,mode)
        verify(samples)
    elif set(groups.values()) - {"val","test"} or "val" not in groups.values():
        raise ValueError("Gunakan val dan/atau test; seleksi memerlukan val.")
    signature = dict(snapshot=meta["fingerprint"], manifest=file_hash(source), rows=samples,
                     ga=GA, k=3 if supervised else 1, torch=str(torch.__version__),
                     backend=str(device or ("cuda" if torch.cuda.is_available() else "cpu")),
                     code={n:file_hash(Path(__file__).with_name(n)) for n in
                           ("colab_experiment.py","colab_knn.py","genetic.py","report.py")})
    fingerprint = digest(json.dumps(signature,sort_keys=True).encode())
    run = directory/"experiments"/fingerprint
    run.mkdir(parents=True,exist_ok=True)
    write_csv(run/("split_manifest.csv" if supervised else "query_manifest.csv"),samples,samples[0].keys())
    info = dict(kind=meta["kind"],fingerprint=fingerprint,catalog=meta["fingerprint"],
                sources=meta["sources"],device=signature["backend"], ga=GA,
                k=signature["k"], catalog_ids=len(labels), counts_by_split=dict(Counter(r["split"] for r in samples)),
                ids_by_split={s:len({r["label"] for r in samples if r["split"]==s}) for s in ("train","val","test")},
                metric="Macro-F1 atas ID dalam ground truth subset; salah game tetap salah.",
                protocol="supervised" if supervised else "reference")
    if not (run/"run_info.json").exists():
        atomic_json(run/"run_info.json",info)

    def dataset(splits):
        rows = [r for r in samples if r["split"] in splits]
        features = []
        for r in rows:
            if r["row_id"]:
                features.append(x[known[r["row_id"]]])
            else:
                data = checked_path(inputs.resolve(),r["path"]).read_bytes()
                if digest(data) != r["content_hash"]:
                    raise ValueError("Isi query berubah. Muat kembali manifest.")
                features.append(extract(decode(data)).astype(np.float32))
        return rows, np.asarray(features)

    def index(final=False):
        if supervised:
            rows, matrix = dataset(["train","val"] if final else ["train"])
            return Index(matrix,rows,3,device)
        return Index(x,catalog,1,device,scaler)
    val, vx = dataset(["val"])
    return dict(run=run, info=info, index=index, dataset=dataset, val=vx, truth=[r["label"] for r in val],
                samples=samples, pack=pack, inputs=inputs)


def population(rng):
    return [FULL]+[repair("".join(rng.choice("01") for _ in range(16)),rng) for _ in range(GA["population"]-1)]


def score(exp, index, mask, cache):
    if mask not in cache:
        pred = index.predict(exp["val"],mask)[0]
        truth = exp["truth"]
        f1 = float(f1_score(truth,pred,labels=np.unique(truth),average="macro",zero_division=0))
        n = mask.count("1")
        cache[mask] = dict(mask=mask,fitness=f1-GA["penalty"]*n/16,region_count=n,feature_count=n*16,
                           validation_macro_f1=f1,active_regions=" ".join(regions(mask)))
    return cache[mask]


def pilot(exp):
    index = exp["index"]()
    start = perf_counter()
    cache = {}
    for mask in population(Random(GA["seeds"][0])):
        score(exp,index,mask,cache)
    duration = perf_counter()-start
    result = dict(generation_seconds=duration,estimated_total_seconds=duration*len(GA["seeds"])*GA["generations"],
                  candidates=len(index.rows),validation_queries=len(exp["val"]),device=str(index.device))
    atomic_json(exp["run"]/"pilot.json",result)
    return result


def select(exp, stop_after=None):
    run, info = exp["run"],exp["info"]
    check = run/"checkpoint.json"
    state = read_json(check) if check.exists() else dict(fingerprint=info["fingerprint"],history=[],scores={},traces=[])
    if state["fingerprint"] != info["fingerprint"]:
        raise ValueError("Checkpoint tidak kompatibel.")
    index = exp["index"]()
    history, cache = state["history"],state["scores"]
    total = len(GA["seeds"])*GA["generations"]
    while len(history) < total:
        si, gi = divmod(len(history),GA["generations"])
        seed = GA["seeds"][si]
        rng = Random(seed)
        if gi == 0:
            pop = population(rng)
        else:
            ver, data, gaussian = state["rng"]
            rng.setstate((ver,tuple(data),gaussian))
            pop = state["population"]
        best = min((score(exp,index,m,cache) for m in pop),key=ranking)
        history.append(dict(kind=info["kind"],seed=seed,generation=gi+1,**best))
        if gi+1 < GA["generations"]:
            pop,trace = breed(pop,cache,rng)
            if gi==0 and trace:
                state["traces"].append(trace)
        state.update(population=pop,rng=rng.getstate(),best_mask=best["mask"],seed=seed,generation=gi+1)
        atomic_json(check,state)
        if stop_after and len(history)==stop_after:
            return None
    finalists = [r for r in history if r["generation"]==GA["generations"]]
    winner = min(finalists,key=ranking)
    write_csv(run/"ga_history.csv",history,history[0].keys())
    write_csv(run/"selected_regions.csv",[dict(**r,chosen=r==winner) for r in finalists],[*winner,"chosen"])
    atomic_json(run/"winner.json",dict(**winner,fingerprint=info["fingerprint"]))
    fig, ax = plt.subplots()
    for seed in GA["seeds"]:
        h = [r for r in history if r["seed"]==seed]
        ax.plot([r["generation"] for r in h],[r["fitness"] for r in h],label=str(seed))
    ax.set(xlabel="Generasi",ylabel="Fitness validasi",title=info["kind"])
    ax.legend()
    fig.savefig(run/"fitness.png",bbox_inches="tight")
    plt.close(fig)
    from .colab_demo import overlay
    from .catalog import thumbnail
    directory,_,rows,_,_ = exp["pack"]
    overlay(thumbnail(directory,rows[0]),winner["mask"]).save(run/"selected_overlay.png")
    atomic_json(directory/"demo_selection.json",dict(run=run.name,winner_hash=file_hash(run/"winner.json")))
    return winner


def final_test(exp):
    run,info = exp["run"],exp["info"]
    winner = read_json(run/"winner.json")
    if winner["fingerprint"] != info["fingerprint"]:
        raise ValueError("Mask bukan hasil validasi run ini.")
    rows,test = exp["dataset"](["test"])
    if not rows:
        return "Belum ada query test."
    if info["protocol"]=="reference":
        forbidden = {r["pixel_sha256"] for r in exp["pack"][2]}
        forbidden.update(r["pixel_sha256"] for r in exp["samples"] if r["split"]=="val")
        for r in rows:
            key = pixel_hash(decode(checked_path(exp["inputs"].resolve(),r["path"]).read_bytes()))
            if key in forbidden:
                raise ValueError("Piksel test identik dengan referensi/val/test lain: "+r["path"])
            forbidden.add(key)
    index = exp["index"](final=True)
    labels = sorted(set(index.labels.tolist()))
    codes = {label:i for i,label in enumerate(labels)}
    truth = np.array([codes[r["label"]] for r in rows])
    masks = dict(baseline=FULL,ga=winner["mask"])
    predictions = {m:np.array([codes[v] for v in index.predict(test,mask)[0]]) for m,mask in masks.items()}
    report(run,info["kind"],labels,rows,truth,predictions,masks,represented_only=True)
    atomic_json(run/"run_info.json",dict(**info,chosen_seed=winner["seed"],chosen_mask=winner["mask"],
                                         candidate_rows=len(index.rows),candidate_ids=len(labels)))
    if info["protocol"]=="supervised":
        np.savez_compressed(run/"final_index.npz",vectors=index.reference.cpu().numpy(),
                            labels=index.labels,mean=index.mean,scale=index.scale,k=index.k,
                            paths=[r["path"] for r in index.rows])
    return read_csv(run/"test_summary.csv")

