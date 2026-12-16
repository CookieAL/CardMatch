from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from .common import GAMES, write_csv


def confusion(run, method, kind, labels, truth, pred):
    counts = Counter(zip(truth.tolist(), pred.tolist()))
    records = [dict(kind=kind, true_label=labels[i], predicted_label=labels[j], count=n)
               for (i, j), n in sorted(counts.items())]
    write_csv(run/f"confusion_{method}.csv", records, records[0].keys())
    if len(labels) <= 20:
        size = max(5, 0.55*len(labels))
        fig, ax = plt.subplots(figsize=(size+2, size), layout="constrained")
        matrix = np.zeros((len(labels), len(labels)), dtype=int)
        for (i, j), n in counts.items():
            matrix[i, j] = n
        ax.imshow(matrix, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(labels)), labels, rotation=90)
        ax.set_yticks(range(len(labels)), labels)
        for (i, j), n in np.ndenumerate(matrix):
            ax.text(j, i, str(n), ha="center", va="center",
                    color="white" if n > matrix.max()/2 else "black")
        ax.set(xlabel="ID prediksi", ylabel="ID sebenarnya")
    else:
        errors = sorted(((n, i, j) for (i, j), n in counts.items() if i != j),
                        key=lambda item: (-item[0], item[1], item[2]))[:20]
        fig, ax = plt.subplots(figsize=(11, max(3, len(errors)*0.38)), layout="constrained")
        ax.barh(range(len(errors)), [n for n, _, _ in errors])
        ax.set_yticks(range(len(errors)), [f"{labels[i]} → {labels[j]}" for _, i, j in errors])
        ax.invert_yaxis()
        ax.set_xlabel("Jumlah salah prediksi (maks. 20 pasangan tersering)")
        if not errors:
            ax.text(0.5, 0.5, "Tidak ada salah prediksi", ha="center", transform=ax.transAxes)
    ax.set_title(f"{kind} | Test | {method}")
    fig.savefig(run/f"confusion_{method}.png", dpi=110)
    plt.close(fig)


def report(run, kind, labels, rows, truth, results, masks, represented_only=False):
    summary, per_class, per_game = [], [], []
    classes = np.unique(truth) if represented_only else np.arange(len(labels))
    for method, pred in results.items():
        base = dict(kind=kind, stage="final_test", method=method)
        n = masks[method].count("1")
        summary.append(dict(**base, correct=int(sum(pred == truth)), total=len(rows),
                            accuracy=float(np.mean(pred == truth)),
                            macro_f1=f1_score(truth, pred, labels=classes, average="macro", zero_division=0),
                            region_count=n, feature_count=16*n))
        metrics = precision_recall_fscore_support(truth, pred, labels=classes, zero_division=0)
        for i, (p, r, f, support) in zip(classes, zip(*metrics)):
            per_class.append(dict(**base, label=labels[i], precision=p, recall=r, f1=f, support=int(support)))
        for game in GAMES:
            subset = np.array([r["game"] == game for r in rows])
            ids = [i for i, label in enumerate(labels) if label.split("::", 1)[0] == game]
            if represented_only:
                ids = np.unique(truth[subset])
            if not subset.any():
                per_game.append(dict(**base, game=game, support=0,correct=0,total=0,region_count=n,
                                     feature_count=16*n, exact_id_accuracy="", macro_f1=""))
                continue
            per_game.append(dict(**base, game=game, support=int(subset.sum()),
                                 correct=int((pred[subset]==truth[subset]).sum()),total=int(subset.sum()),
                                 region_count=n,feature_count=16*n,
                                 exact_id_accuracy=float(np.mean(pred[subset] == truth[subset])),
                                 macro_f1=f1_score(truth[subset], pred[subset], labels=ids,
                                                   average="macro", zero_division=0)))
        confusion(run, method, kind, labels, truth, pred)
    predictions = [dict(kind=kind, path=r["path"], game=r["game"], true_id=r["label"],
                        baseline_prediction=labels[b], ga_prediction=labels[g], group_id=r["group_id"])
                   for r, b, g in zip(rows, results["baseline"], results["ga"])]
    for name, table in [("test_summary", summary), ("test_predictions", predictions),
                        ("per_class", per_class), ("per_game", per_game)]:
        write_csv(run/f"{name}.csv", table, table[0].keys())
