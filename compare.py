"""Our model against common older methods, on the SAME data and splits (corrected CIC-IDS2017).

    python compare.py --data folder [--smoke]

Parts: all attacks learned (random-row split and time-block split), and each attack family hidden
(time-block split). Alarm limits come from benign validation flows; test data is never used to choose.
For PortScan, BruteForce and Bot, our design was chosen on the DEV half in round 2, so only the
FINAL half is scored here (same halves as improve.py). The other hidden families were never used
to design anything.
"""

import argparse
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.tree import DecisionTreeClassifier
from torch import nn

import hybrid_ids as h
import improve
from tune import block_split

warnings.filterwarnings("ignore")
HIDDEN = ["PortScan", "BruteForce", "Bot", "DDoS", "DoS", "WebAttack"]
BUDGETS = (0.001, 0.005, 0.01)
TIME_LIMIT = 8.5 * 3600  # no new seed after this


def train_mlp(Z, target, train, val, n_classes, seed, epochs):
    torch.manual_seed(seed)
    freq = np.bincount(target[train], minlength=n_classes)
    weight = torch.tensor(np.sqrt(len(train) / (n_classes * np.maximum(freq, 1))), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(Z.shape[1], 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                        nn.Linear(64, n_classes))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    xt, yt = torch.from_numpy(Z[train]), torch.from_numpy(target[train]).long()
    val = val[np.isin(target[val], np.unique(target[train]))]
    xv, yv = torch.from_numpy(Z[val]), torch.from_numpy(target[val]).long()
    best, state, wait = float("inf"), None, 0
    for _ in range(epochs):
        net.train()
        for ids in torch.randperm(len(xt)).split(1024):
            opt.zero_grad()
            loss_fn(net(xt[ids]), yt[ids]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = sum(float(loss_fn(net(a), b)) * len(b)
                    for a, b in zip(xv.split(8192), yv.split(8192))) / len(yv)
        if v < best - 1e-5:
            best, wait = v, 0
            state = {k: p.clone() for k, p in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 4:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return np.concatenate([torch.softmax(net(b), 1).numpy()
                               for b in torch.from_numpy(Z).split(65536)])


def run(X, y, meta, kind, hidden, seed, smoke):
    rng = np.random.default_rng(seed)
    truth = y.to_numpy()
    if kind == "random rows":
        train, val, test, _ = h.split(X, y, [], seed)
    else:
        train, val, test = block_split(y, meta["block"], seed)
    rare = set(y.value_counts()[y.value_counts() < h.MIN_CLASS].index)
    train, val = train[truth[train] != hidden], val[truth[val] != hidden]
    ben = train[truth[train] == h.BENIGN]
    ben = rng.choice(ben, min(len(ben), 400_000), replace=False)  # same rows for every model
    train = np.sort(np.concatenate([ben, train[truth[train] != h.BENIGN]]))
    normal = train[truth[train] == h.BENIGN]
    val_benign = val[truth[val] == h.BENIGN]
    test_benign = test[truth[test] == h.BENIGN]
    if hidden == "none":
        families = sorted(set(truth[test]) - {h.BENIGN} - rare)
        evaluate = {f: test[truth[test] == f] for f in families}
    else:
        ids = np.flatnonzero(truth == hidden)
        if hidden in improve.TARGETS:  # same halves as improve.py: keep only the FINAL half
            blocks = rng.permutation(np.unique(meta["block"][ids]))
            ids = ids[~np.isin(meta["block"][ids], blocks[::2])]
        evaluate = {hidden: ids}

    classes = sorted(set(truth[train]))
    cid = {c: i for i, c in enumerate(classes)}
    benign_id = cid[h.BENIGN]
    multi_y = np.array([cid.get(v, 0) for v in truth])
    binary_y = (truth != h.BENIGN).astype(int)
    trees = 60 if smoke else 600

    raw = [c for c in X.columns if not c.startswith("ctx_")]
    behaviour18 = [c for c in X.columns if not c.startswith("ctx_new_")]
    cols_raw = h.select_features(X[raw].iloc[train])
    A = X[cols_raw].to_numpy()
    rows = []
    known_test = test[np.isin(truth[test], [c for c in classes if c not in rare])]

    def over(score, b):
        return score > np.quantile(score[val_benign], 1 - b)

    def record(model, mode, budget, flag, pred=None, seconds=None):
        row = {"split": kind, "hidden": hidden, "seed": seed, "model": model, "mode": mode,
               "budget": budget, "false_alarm": flag[test_benign].mean(), "seconds": seconds,
               **{f"det_{k}": flag[i].mean() for k, i in evaluate.items()}}
        if hidden == "none":
            attacks = np.concatenate(list(evaluate.values()))
            row["detection"] = flag[attacks].mean()
            if pred is not None:
                t, p = truth[known_test], pred[known_test]
                pr, rc, f1, _ = precision_recall_fscore_support(
                    t, p, labels=sorted(set(t)), average="macro", zero_division=0)
                row.update(accuracy=(t == p).mean(), precision=pr, recall=rc, f1=f1)
        rows.append(row)

    def classifier(model, proba, seconds):
        """'as usual' = most likely class; 'with limit' = also alert on a high attack score."""
        pred = np.array(classes)[proba.argmax(axis=1)]
        named = pred != h.BENIGN
        record(model, "as usual", 0.0, named, pred, seconds)
        score = improve.logit(1 - proba[:, benign_id], proba[:, benign_id])
        for b in BUDGETS:
            record(model, "with limit", b, named | over(score, b), seconds=seconds)
        return named, score

    def predict(model, M):
        return np.concatenate([model.predict_proba(M[i:i + 200_000])
                               for i in range(0, len(M), 200_000)])

    start = time.time()
    tree = DecisionTreeClassifier(random_state=seed).fit(A[train], multi_y[train])
    seconds = time.time() - start
    pred = np.array(classes)[tree.predict(A)]
    record("Decision tree", "as usual", 0.0, pred != h.BENIGN, pred, seconds)

    start = time.time()
    forest = RandomForestClassifier(n_estimators=20 if smoke else 100, n_jobs=-1,
                                    random_state=seed).fit(A[train], multi_y[train])
    seconds = time.time() - start
    classifier("Random forest", predict(forest, A), seconds)
    del forest

    scaler = h.Scaler().fit(A[normal])
    Z = scaler.transform(A)
    start = time.time()
    proba = train_mlp(Z, multi_y, train, val, len(classes), seed, 3 if smoke else 30)
    classifier("Neural net (MLP)", proba, time.time() - start)

    start = time.time()
    ae = h.train_autoencoder(Z[normal], Z[val_benign], seed, epochs=3 if smoke else 40)
    ae_score = h.reconstruction_error(ae, Z)
    seconds = time.time() - start
    for b in BUDGETS:
        record("Autoencoder only", "with limit", b, over(ae_score, b), seconds=seconds)
    del Z

    start = time.time()
    gbm = improve.fit_lgbm(A, multi_y, train, val, len(classes), seed, trees)
    seconds = time.time() - start
    named, score = classifier("LightGBM", predict(gbm, A), seconds)
    for b in BUDGETS:  # the first design: LightGBM names, LightGBM score, autoencoder
        record("First design: LightGBM + autoencoder", "with limit", b,
               named | over(score, b / 2) | over(ae_score, b / 2))
    print("  raw-feature models done", flush=True)

    cols = h.select_features(X[behaviour18].iloc[train])
    B = X[cols].to_numpy()
    gbm = improve.fit_lgbm(B, multi_y, train, val, len(classes), seed, trees)
    classifier("LightGBM + 18 behaviour features", predict(gbm, B), None)
    del B

    cols = h.select_features(X.iloc[train])
    C = X[cols].to_numpy()
    start = time.time()
    gbm = improve.fit_lgbm(C, multi_y, train, val, len(classes), seed, trees)
    multi_seconds = time.time() - start
    proba = predict(gbm, C)
    named, _ = classifier("LightGBM + all behaviour features", proba, multi_seconds)
    pred = np.array(classes)[proba.argmax(axis=1)]
    start = time.time()
    binary = improve.fit_lgbm(C, binary_y, train, val, 2, seed, trees)
    q = predict(binary, C)[:, 1]
    behaviour = [i for i, c in enumerate(cols) if c.startswith("ctx_")]
    sc = h.Scaler().fit(C[normal][:, behaviour])
    Z = sc.transform(C[:, behaviour])
    iso = IsolationForest(n_estimators=50 if smoke else 300, max_samples=4096,
                          random_state=seed, n_jobs=-1).fit(Z[normal])
    odd = np.concatenate([-iso.score_samples(Z[i:i + 200_000]) for i in range(0, len(Z), 200_000)])
    seconds = multi_seconds + time.time() - start
    s_bin = improve.logit(q, 1 - q)
    for title, b_score, f_score in (
            ("Ours without grouping", s_bin, odd),
            ("OURS (final)", improve.grouped(s_bin, meta), improve.grouped(odd, meta))):
        for b in BUDGETS:
            record(title, "with limit", b,
                   named | over(b_score, b / 2) | over(f_score, b / 2), pred, seconds)
    print("  our models done", flush=True)
    return rows


def report(r):
    order = list(dict.fromkeys(r["model"]))
    known = r[r["hidden"] == "none"]
    for kind in dict.fromkeys(known["split"]):
        k = known[known["split"] == kind]
        names = k[k["accuracy"].notna() & k["budget"].isin([0.0, 0.005])]
        t = names.groupby(["model", "mode"], sort=False)[["accuracy", "precision", "recall", "f1",
                                                          "detection", "false_alarm",
                                                          "seconds"]].mean()
        print(f"\n##### KNOWN attacks, {kind}: naming and alerts (limit rows use 0.5%)")
        print(t.round(5).to_string())
        det = [c for c in k.columns if c.startswith("det_")]
        t = k[k["budget"].isin([0.0, 0.005])].groupby(["model", "mode"])[det + ["false_alarm"]].mean()
        print(f"\n##### KNOWN attacks, {kind}: share raising an alert per family")
        print(t.dropna(axis=1, how="all").round(4).to_string())
    hid = r[r["hidden"] != "none"]
    if hid.empty:
        return
    hid = hid.assign(found=[row[f"det_{row['hidden']}"] for _, row in hid.iterrows()])
    for budget in (0.0,) + BUDGETS:
        part = hid[hid["budget"] == budget]
        wide = part.pivot_table(index="model", columns="hidden", values="found")
        wide["MEAN"] = wide.mean(axis=1)
        wide["false_alarm"] = part.groupby("model")["false_alarm"].mean()
        title = "as usual (most likely class)" if budget == 0 else f"alarm limit {budget:.1%}"
        print(f"\n##### HIDDEN attacks found, {title}")
        print(wide.reindex([m for m in order if m in wide.index]).round(4).to_string())
        if budget in (0.0, 0.005):
            spread = part.pivot_table(index="model", columns="hidden", values="found", aggfunc="std")
            print("standard deviation across seeds")
            print(spread.reindex([m for m in order if m in spread.index]).round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="compare.csv")
    args = ap.parse_args()
    began = time.time()
    X, y, meta = improve.load(args.data, args.smoke)
    plan = [("random rows", "none"), ("time blocks", "none")] + [("time blocks", f) for f in HIDDEN]
    rows = []
    for seed in range(1 if args.smoke else args.seeds):
        if time.time() - began > TIME_LIMIT:
            print(f"time limit: stopping before seed {seed}")
            break
        for kind, hidden in plan[:3] if args.smoke else plan:
            print(f"===== {kind} | hidden: {hidden} | seed {seed} | {time.time() - began:.0f}s =====",
                  flush=True)
            rows += run(X, y, meta, kind, hidden, seed, args.smoke)
            pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\n@@@@@ REPORT after seed {seed}")
        report(pd.DataFrame(rows))
        print(f"@@@@@ END REPORT after seed {seed}", flush=True)
    print("\nDONE")


if __name__ == "__main__":
    main()
