"""Overfitting check and tuning with a strict time-block split (corrected CIC-IDS2017).

    python tune.py --data folder [--smoke]

Flows from the same 2-minute block never appear in two of train / validation / test.
Stage 1 compares settings using TRAINING and VALIDATION only (test is not looked at).
Stage 2 takes the chosen setting and scores it on the untouched test blocks.
"""

import argparse
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, recall_score

import hybrid_ids as h

warnings.filterwarnings("ignore", message="X does not have valid feature names")
BLOCK_SECONDS = 120

BASE = dict(num_leaves=31, min_child_samples=50, reg_lambda=1.0,
            colsample_bytree=0.8, subsample=0.8, weights=True)
SETTINGS = {
    "current": {},
    "more_regular": dict(num_leaves=15, min_child_samples=200, reg_lambda=10.0),
    "random_columns": dict(colsample_bytree=0.5, subsample=0.5, reg_lambda=5.0),
    "bigger": dict(num_leaves=63, min_child_samples=100, reg_lambda=5.0),
    "no_class_weights": dict(weights=False),
}


def load(folder, smoke):
    df = h.load_csvs(folder)
    stamp = df["Timestamp"].astype(str)
    t = pd.to_datetime(stamp, format="ISO8601", errors="coerce")
    if t.isna().mean() > 0.001:
        t = pd.to_datetime(stamp, format="mixed", dayfirst=True, errors="coerce")
    block = ((t - t.min()).dt.total_seconds().fillna(0) // BLOCK_SECONDS).to_numpy()
    df = h.add_context(df)
    df["ctx__block"] = block  # "ctx_" keeps it out of duplicate matching; removed below
    if smoke:
        df = df.sample(300_000, random_state=0)
    X, y = h.clean(df)
    blocks = X.pop("ctx__block").to_numpy().astype(int)
    return X, y, blocks


def block_split(y, blocks, seed):
    """Whole time blocks go to train / validation / test, balanced per attack family.

    Every block gets the rarest attack family it contains (or Benign). The blocks of each
    family are then shared out about 70/15/15, so every family appears in all three parts.
    """
    counts = y.value_counts()
    rare = set(counts[counts < h.MIN_CLASS].index)
    rng = np.random.default_rng(seed)
    table = pd.crosstab(blocks, y.to_numpy())
    usable = [f for f in counts.index if f not in rare]
    order = sorted(usable, key=lambda f: (f == h.BENIGN, counts[f]))
    share = np.array([0.70, 0.15, 0.15])
    part_of = {}
    for fam in order:
        mine = [blk for blk in table.index[table[fam] > 0] if blk not in part_of]
        mine = list(rng.permutation(mine))
        # flows of this family already placed through blocks shared with rarer families
        have = np.zeros(3)
        for blk, part in part_of.items():
            have[part] += table.at[blk, fam]
        total = table[fam].sum()
        for blk in mine:
            empty = [p for p in (1, 2, 0) if have[p] == 0]
            part = empty[0] if empty else int(np.argmax(share * total - have))
            part_of[blk] = part
            have[part] += table.at[blk, fam]
    for blk in table.index:  # blocks holding only rare families
        part_of.setdefault(blk, 2)
    part = pd.Series(blocks).map(part_of).to_numpy()
    is_rare = y.isin(rare).to_numpy()
    train = np.flatnonzero((part == 0) & ~is_rare)
    val = np.flatnonzero((part == 1) & ~is_rare)
    test = np.flatnonzero((part == 2) | is_rare)
    assert not set(blocks[train]) & set(blocks[val])
    held = test[~is_rare[test]]  # rare families are test-only wherever their block is
    assert not set(blocks[train]) & set(blocks[held])
    assert not set(blocks[val]) & set(blocks[held])
    for name, ids in (("train", train), ("validation", val), ("test", test)):
        missing = set(usable) - set(y.iloc[ids])
        if missing:
            raise SystemExit(f"{name} has no {sorted(missing)} (too few time blocks)")
    return train, val, test


def fit(A, y, train, val, setting, seed):
    p = {**BASE, **SETTINGS[setting]}
    weights = p.pop("weights")
    classes = sorted(y.iloc[train].unique())
    cid = {c: i for i, c in enumerate(classes)}
    y_tr = y.iloc[train].map(cid).to_numpy()
    val = val[y.iloc[val].isin(classes).to_numpy()]
    y_va = y.iloc[val].map(cid).to_numpy()
    freq = np.bincount(y_tr, minlength=len(classes))
    w = np.sqrt(len(y_tr) / (len(classes) * freq)) if weights else np.ones(len(classes))
    model = lgb.LGBMClassifier(objective="multiclass", n_estimators=1500, learning_rate=0.05,
                               subsample_freq=1, random_state=seed, n_jobs=-1, verbose=-1, **p)
    model.fit(A[train], y_tr, sample_weight=w[y_tr], eval_set=[(A[val], y_va)],
              eval_sample_weight=[w[y_va]],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model, classes


def score(model, classes, A, y, ids):
    ids = ids[y.iloc[ids].isin(classes).to_numpy()]
    truth = y.iloc[ids].map({c: i for i, c in enumerate(classes)}).to_numpy()
    p = model.predict_proba(A[ids])
    pred = p.argmax(axis=1)
    present = np.unique(truth)
    recall = recall_score(truth, pred, labels=present, average=None, zero_division=0)
    return {
        "accuracy": float((pred == truth).mean()),
        "macro_f1": f1_score(truth, pred, labels=present, average="macro", zero_division=0),
        "log_loss": log_loss(truth, p, labels=np.arange(len(classes))),
        **{f"recall_{classes[c]}": r for c, r in zip(present, recall)},
        **{f"n_{classes[c]}": int((truth == c).sum()) for c in present},
    }


def show(title, rows):
    print(f"\n##### {title}")
    t = pd.DataFrame(rows)
    main = [c for c in t.columns if not c.startswith(("recall_", "n_"))]
    print(t[main].round(5).to_string(index=False))
    rec = [c for c in t.columns if c.startswith("recall_")]
    print("\nrecall per class (same row order)")
    print(t[rec].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="tune")
    args = ap.parse_args()

    X, y, blocks = load(args.data, args.smoke)
    original = [c for c in X.columns if not c.startswith("ctx_")]
    featuresets = {"original": original, "behaviour": list(X.columns)}
    settings = ["current", "more_regular"] if args.smoke else list(SETTINGS)
    seeds = [0] if args.smoke else [0, 1, 2]

    train, val, test = block_split(y, blocks, 0)
    for seed in seeds:  # fail now, not after hours, if any split is unusable
        parts = block_split(y, blocks, seed)
        print(f"\nsplit seed {seed}\n", pd.DataFrame({
            n: y.iloc[i].value_counts() for n, i in zip(("train", "validation", "test"), parts)
        }).fillna(0).astype(int).to_string())

    # ---- stage 1: choose on validation
    stage1 = []
    for fs, columns in featuresets.items():
        cols = h.select_features(X[columns].iloc[train])
        A = X[cols].to_numpy()
        for setting in settings:
            model, classes = fit(A, y, train, val, setting, 0)
            tr = score(model, classes, A, y, train)
            va = score(model, classes, A, y, val)
            stage1.append({"features": fs, "setting": setting,
                           "trees": model.best_iteration_,
                           "train_f1": tr["macro_f1"], "val_f1": va["macro_f1"],
                           "gap": tr["macro_f1"] - va["macro_f1"],
                           "train_loss": tr["log_loss"], "val_loss": va["log_loss"],
                           **{k: v for k, v in va.items() if k.startswith(("recall_", "n_"))}})
            pd.DataFrame(stage1).to_csv(f"{args.out}_stage1.csv", index=False)
            last = stage1[-1]
            print(f"{fs:10s} {setting:17s} train F1 {last['train_f1']:.4f}  "
                  f"val F1 {last['val_f1']:.4f}  gap {last['gap']:.4f}", flush=True)
    show("Stage 1: training vs validation (test not used)", stage1)

    best_f1 = max(r["val_f1"] for r in stage1)
    chosen = min((r for r in stage1 if r["val_f1"] >= best_f1 - 0.002), key=lambda r: r["gap"])
    print(f"\nCHOSEN on validation: features={chosen['features']} setting={chosen['setting']}")

    # ---- stage 2: untouched test
    stage2 = []
    cols_all = featuresets[chosen["features"]]
    plan = [("time blocks", s) for s in seeds] + [("random rows", 0)]
    for kind, seed in plan:
        if kind == "time blocks":
            train, val, test = block_split(y, blocks, seed)
        else:
            train, val, test, _ = h.split(X, y, [], seed)
        cols = h.select_features(X[cols_all].iloc[train])
        A = X[cols].to_numpy()
        model, classes = fit(A, y, train, val, chosen["setting"], seed)
        for name, ids in (("train", train), ("validation", val), ("test", test)):
            stage2.append({"split_type": kind, "seed": seed, "part": name,
                           **score(model, classes, A, y, ids)})
        pd.DataFrame(stage2).to_csv(f"{args.out}_stage2.csv", index=False)
        if kind == "time blocks" and seed == 0:
            cid = {c: i for i, c in enumerate(classes)}
            known_val = val[y.iloc[val].isin(classes).to_numpy()]
            curve = h.lgbm_curve(model, A[train], y.iloc[train].map(cid).to_numpy(),
                                 A[known_val], y.iloc[known_val].map(cid).to_numpy(),
                                 len(classes), points=20)
            pd.DataFrame(curve, columns=["trees", "train", "validation"]).to_csv(
                f"{args.out}_curve.csv", index=False)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            c = np.array(curve)
            plt.figure(figsize=(6, 4))
            plt.plot(c[:, 0], c[:, 1], label="training")
            plt.plot(c[:, 0], c[:, 2], "--", label="validation (unseen time blocks)")
            plt.yscale("log")
            plt.xlabel("trees")
            plt.ylabel("log loss")
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"{args.out}_curve.png", dpi=200)
            plt.close()
    show("Stage 2: chosen setting, all three parts", stage2)
    t = pd.DataFrame(stage2)
    agg = t[t["split_type"] == "time blocks"].groupby("part")[["accuracy", "macro_f1", "log_loss"]]
    print("\ntime-block split, mean over seeds\n", agg.mean().round(5).to_string())
    print("\nstandard deviation\n", agg.std().round(5).to_string())
    print("\nDONE")


if __name__ == "__main__":
    main()
