"""Confusion matrices (training and test) of the full model, all attack types in training.

    python confusion.py --data folder [--smoke]

Same data, cleaning, sampling and model as zaro.py with seed 0 (the model code is called, not
copied). Rows are the true type; columns are what the model says: Normal, an attack name, or
Suspicious (a score passed its limit but the classifier named nothing). Alarm target: 1%.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import zaro

BUDGET = 0.01
TRUE = [zaro.BENIGN] + zaro.FAMS
SAID = [zaro.BENIGN] + zaro.FAMS + ["Suspicious"]


def one_split(data, seed, temporal, smoke):
    n_btr, n_bte, n_ftr, n_fte = (6000, 3000, 800, 300) if smoke else (100_000, 40_000, 15_000, 5_000)
    # the same calls in the same order as zaro.run, so the sampled flows are the same
    rng = np.random.default_rng(seed)
    TR, TE = zaro.split_pools(data["light"], seed, temporal)
    btr = zaro.sample(TR, zaro.BENIGN, n_btr, rng)
    bva, btr = btr[:len(btr) // 5], btr[len(btr) // 5:]
    bte = zaro.sample(TE, zaro.BENIGN, n_bte, rng)
    atr = {f: zaro.sample(TR, f, n_ftr, rng) for f in zaro.FAMS}
    ate = {f: zaro.sample(TE, f, n_fte, rng) for f in zaro.FAMS}
    tr_ids = np.concatenate([btr] + [atr[f] for f in zaro.FAMS])
    te_ids = np.concatenate([bte] + [ate[f] for f in zaro.FAMS])

    # the rows the model really fits on (zaro.our_scores keeps 15% aside to stop early)
    fam = data["fam"]
    split_rng = np.random.default_rng(1000 + seed)
    fit = []
    for name in np.unique(fam[tr_ids].astype(str)):
        ids = split_rng.permutation(tr_ids[fam[tr_ids] == name])
        fit.append(ids[max(1, int(0.15 * len(ids))):])
    fit = np.concatenate(fit)

    targets = np.unique(np.concatenate([bva, te_ids, tr_ids]))
    union = zaro.with_neighbours(data["sorted"], targets)

    # keep the class probabilities that our_scores computes (its only two-column-or-more call)
    probabilities, plain = [], zaro.batched

    def keep(fn, X):
        out = plain(fn, X)
        if out.ndim == 2:
            probabilities.append(out)
        return out

    zaro.batched = keep
    try:
        named, g_bin, g_iso, net = zaro.our_scores(data, tr_ids, targets, union, seed, smoke)
    finally:
        zaro.batched = plain
    assert len(probabilities) == 1
    classes = np.array(sorted(set(fam[fit].tolist())))
    names = classes[probabilities[0].argmax(axis=1)]
    assert ((names != zaro.BENIGN) == named).all()

    v = np.searchsorted(targets, bva)
    odd = np.zeros(len(targets), dtype=bool)
    for score in (g_bin, g_iso, net):
        odd |= score > np.quantile(score[v], 1 - BUDGET / 3)
    said = np.where(named, names, np.where(odd, "Suspicious", zaro.BENIGN))

    result = {}
    for part, ids in (("training", fit), ("test", te_ids)):
        at = np.searchsorted(targets, ids)
        table = pd.crosstab(pd.Series(fam[ids].astype(str)), pd.Series(said[at].astype(str)))
        result[part] = table.reindex(index=TRUE, columns=SAID, fill_value=0)
    return result


def draw(result, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), constrained_layout=True)
    labels = lambda names: ["Normal" if n == zaro.BENIGN else n for n in names]
    for ax, (part, table) in zip(axes, result.items()):
        counts = table.to_numpy()
        share = 100 * counts / np.maximum(1, counts.sum(axis=1, keepdims=True))
        ax.imshow(share, cmap="Blues", vmin=0, vmax=100)
        for i in range(counts.shape[0]):
            for j in range(counts.shape[1]):
                if counts[i, j]:
                    ax.text(j, i, f"{counts[i, j]:,}\n{share[i, j]:.1f}%", ha="center", va="center",
                            fontsize=8, color="white" if share[i, j] > 55 else "black")
        ax.set_xticks(range(len(table.columns)), labels(table.columns), rotation=45, ha="right")
        ax.set_yticks(range(len(table.index)), labels(table.index))
        ax.set_xlabel("What the model says")
        ax.set_ylabel("True type")
        ax.set_title(f"{part.capitalize()} ({counts.sum():,} flows)")
    fig.suptitle(title)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="confusion")
    args = ap.parse_args()
    data = zaro.load(args.data)
    rows = []
    for temporal in (False, True):
        split = "temporal" if temporal else "random"
        result = one_split(data, 0, temporal, args.smoke)
        for part, table in result.items():
            counts = table.to_numpy()
            attacks, normal = counts[1:], counts[0]
            found = 1 - attacks[:, 0].sum() / attacks.sum()
            false = 1 - normal[0] / normal.sum()
            print(f"CM|{split}|{part}|found {found:.4f}|false {false:.4f}")
            for name, row in table.iterrows():
                print(f"CM|{split}|{part}|{name}|" + ",".join(str(x) for x in row))
                rows.append({"split": split, "part": part, "true": name, **row.to_dict()})
        label = "time-ordered" if temporal else "random"
        draw(result, f"CIC-IDS2017, {label} split, all attack types in training",
             f"{args.out}_{split}.png")
    pd.DataFrame(rows).to_csv(f"{args.out}.csv", index=False)
    print("DONE")


if __name__ == "__main__":
    main()
