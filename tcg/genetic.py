from random import Random
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from .common import GA
from .features import columns, regions
from .model import classify

FULL = "1" * 16


def ranking(row):
    return (-row["fitness"], row["region_count"], row["mask"])


def repair(mask, rng):
    if "1" in mask:
        return mask
    index = rng.randrange(16)
    return mask[:index] + "1" + mask[index + 1:]


def breed(population, scores, rng):
    def tournament():
        pool = rng.sample(population, GA["tournament"])
        return min(pool, key=lambda m: ranking(scores[m])), pool

    elite = min(population, key=lambda m: ranking(scores[m]))
    children, example = [elite], None
    while len(children) < GA["population"]:
        a, pool_a = tournament()
        b, pool_b = tournament()
        cut = rng.randrange(1, 16) if rng.random() < GA["crossover"] else None
        pair = (a[:cut]+b[cut:], b[:cut]+a[cut:]) if cut else (a, b)
        for initial in pair:
            flips = [i for i in range(16) if rng.random() < GA["mutation"]]
            mutated = "".join(str(1-int(bit)) if i in flips else bit for i, bit in enumerate(initial))
            child = repair(mutated, rng)
            children.append(child)
            if example is None and cut and flips:
                example = dict(pool_a=pool_a, pool_b=pool_b, parent_a=a, parent_b=b,
                               parent_a_metrics=scores[a], cut_after_bit=cut, before_mutation=initial,
                               flipped_bits=[i+1 for i in flips], after_mutation=mutated, child=child)
            if len(children) == GA["population"]:
                break
    return children, example


def search(train, y, val, truth, labels, kind):
    # StandardScaler bekerja per kolom, jadi boleh memilih kolom sesudah transformasi.
    scaler = StandardScaler().fit(train)
    train, val = scaler.transform(train), scaler.transform(val)
    scores = {}
    def evaluate(mask):
        if mask not in scores:
            keep = columns(mask)
            pred = classify(train[:, keep], y, val[:, keep])
            f1 = float(f1_score(truth, pred, labels=labels, average="macro", zero_division=0))
            n = mask.count("1")
            scores[mask] = dict(mask=mask, fitness=f1-GA["penalty"]*n/16,
                                validation_macro_f1=f1, validation_accuracy=float(np.mean(pred == truth)),
                                active_regions=" ".join(regions(mask)), region_count=n, feature_count=16*n)
        return scores[mask]

    start = perf_counter()
    for mask in (FULL, "10"*8, "0001"*4):
        evaluate(mask)
    seconds = perf_counter() - start
    slots = GA["population"] * GA["generations"] * len(GA["seeds"])
    pilot = dict(masks=3, train_images=len(y), val_images=len(truth), seconds=seconds,
                 nominal_mask_slots=slots, estimated_ga_seconds_without_cache=seconds/3*slots)
    print(f"{kind} | pilot 3 mask, seluruh train/val | estimasi GA tanpa cache: "
          f"{pilot['estimated_ga_seconds_without_cache']:.2f} detik", flush=True)

    history, finalists, traces = [], [], []
    for seed in GA["seeds"]:
        rng = Random(seed)
        population = [FULL] + [repair("".join(rng.choice("01") for _ in range(16)), rng)
                               for _ in range(GA["population"]-1)]
        for generation in range(1, GA["generations"]+1):
            best = min(map(evaluate, population), key=ranking)
            row = dict(kind=kind, seed=seed, generation=generation, **best)
            history.append(row)
            if generation < GA["generations"]:
                population, trace = breed(population, scores, rng)
                if trace and generation == 1:
                    traces.append(dict(kind=kind, seed=seed, generation=generation, **trace))
        finalists.append(row)
    winner = min(finalists, key=ranking)
    pilot.update(actual_selection_seconds=perf_counter()-start, distinct_masks=len(scores))
    return winner, finalists, history, traces, scores[FULL], pilot
