"""Head-to-head with Zaro (2026, arXiv 2611.00713) on THEIR protocol, corrected CIC-IDS2017.

    python zaro.py --data folder [--smoke]

Cleaning, split, sampling, Random Forest / XGBoost settings and the threshold rule follow
experiment.py of https://github.com/abdulhamid-zaro/robustness-vs-zeroday-nids (MIT licence),
re-written here from reading it. Their file is not downloaded or run, so the first thing to check
is that "Their RF" and "Their XGBoost" come out close to the published numbers.

Compared on the same rows:
  Their RF, Their XGBoost    their models
  Their RF + our features    their model plus our behaviour features (design, or extra information?)
  Our model (frozen)         names OR attack-or-normal OR Isolation Forest OR neural net
  Our model without NN       the same without the neural net

Our model keeps the settings of botfix.py. Only two things follow this protocol instead: it trains
on their sampled training rows, and 15% of those rows are kept aside to stop training early (their
validation set has no attacks and is used for thresholds only). Our behaviour features count
earlier flows of the whole capture, using IP, port and time, which their models do not get.
Written before any result of this run was seen. Do not change the model after seeing them.
"""

import argparse
import glob
import os
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import t as student_t
from sklearn.ensemble import IsolationForest, RandomForestClassifier

import hybrid_ids as h
import improve
from compare import train_mlp

warnings.filterwarnings("ignore")
BENIGN = "BENIGN"
FAMS = ["DoS", "DDoS", "PortScan", "BruteForce", "Botnet", "WebAttack"]
DROP = ["id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp",
        "Attempted Category"]
BUDGETS = (0.01, 0.005)  # 0.01 is their setting and the main result
MODELS = ["Their RF", "Their XGBoost", "Their RF + our features", "Our model (frozen)",
          "Our model without NN"]
TIME_LIMIT = 10 * 3600  # no new (seed, split) after this
PUBLISHED = ("PUBLISHED (1% FPR, mean of 5 seeds): random split RF DoS .988 DDoS 1.000 PortScan .481 "
             "BruteForce .573 Botnet .940 WebAttack .588 MEAN .762; XGBoost MEAN .402 | "
             "temporal split RF MEAN .696, XGBoost MEAN .372")


def family(lbl):  # theirs
    low = lbl.lower()
    if low == "benign" or "attempted" in low:
        return BENIGN
    if low.startswith("dos"):
        return "DoS"
    if low.startswith("ddos"):
        return "DDoS"
    if "portscan" in low:
        return "PortScan"
    if low.startswith("web attack"):
        return "WebAttack"
    if "patator" in low or "bruteforce" in low:
        return "BruteForce"
    if low.startswith("botnet"):
        return "Botnet"
    if low.startswith("infiltration"):
        return "Infiltration"
    if "heartbleed" in low:
        return "Heartbleed"
    return "Other"


def load(folder):
    raws, stamps = [], []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)):
        print("reading", path, flush=True)
        part = pd.read_csv(path)
        ts = pd.to_datetime(part["Timestamp"], errors="coerce", format="mixed")
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert(None)
        stamps.append((ts - pd.Timestamp("1970-01-01")).dt.total_seconds())
        raws.append(part)
    full = pd.concat(raws, ignore_index=True)
    del raws
    stamps = pd.concat(stamps, ignore_index=True)

    # ---- their cleaning; the index stays the row number in the whole capture
    df = full.drop(columns=[c for c in DROP if c in full.columns])
    fam = df["Label"].astype(str).map(family)
    df = df.drop(columns=["Label"])
    feats = list(df.columns)
    df = df.apply(pd.to_numeric, errors="coerce").astype("float64")
    df = df.replace([np.inf, -np.inf], np.nan)
    df["family"] = fam
    df = df.dropna(subset=feats + ["family"])
    df = df.drop_duplicates(subset=feats + ["family"])
    df = df[~df.duplicated(subset=feats, keep=False)]
    nunique = df[feats].nunique()
    feats = [c for c in feats if nunique[c] > 1]
    light = pd.DataFrame({"family": df["family"], "ts": stamps.loc[df.index]})
    pos = np.full(len(full), -1)
    pos[df.index.to_numpy()] = np.arange(len(df))
    F = df[feats].to_numpy(np.float64)
    del df
    print(f"their data: {len(light):,} flows, {len(feats)} features, "
          f"timestamps read {light.ts.notna().mean():.4%}")
    print(light.family.value_counts().to_string(), flush=True)

    # ---- our inputs, for EVERY flow of the capture
    full.columns = full.columns.str.strip()
    stamp = full[improve.pick(full, "timestamp")].astype(str)
    t = pd.to_datetime(stamp, format="ISO8601", errors="coerce")
    if t.isna().mean() > 0.001:
        t = pd.to_datetime(stamp, format="mixed", dayfirst=True, errors="coerce")
    secs = (t - t.min()).dt.total_seconds().fillna(0).to_numpy()
    src = full[improve.pick(full, "src ip", "source ip")]
    dst = full[improve.pick(full, "dst ip", "destination ip")]
    port = full[improve.pick(full, "dst port", "destination port")]
    extra = improve.add_new_features(full, secs, src, dst, port)
    extra.columns = ["ctx_" + c for c in extra.columns]
    context = h.add_context(full)
    context = context[[c for c in context.columns if c.startswith("ctx_")]]
    behaviour = pd.concat([context, extra], axis=1).astype("float32")
    del context, extra
    order = np.empty(len(full), dtype=np.int64)
    order[np.argsort(secs, kind="stable")] = np.arange(len(full))
    pair = improve.codes(src, dst)
    meta = {"secs": np.floor(secs).astype(np.int64), "order": order, "pair": pair}
    orig = full.drop(columns=[c for c in full.columns
                              if c.lower() == "label" or c.lower() in h.LEAKY])
    del full
    orig = orig.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    names = list(orig.columns) + list(behaviour.columns)
    n_orig = orig.shape[1]
    M = np.hstack([orig.to_numpy(np.float32), behaviour.to_numpy(np.float32)])
    del orig, behaviour
    bad = ~np.isfinite(M).all(axis=1)
    print(f"our inputs: {len(M):,} flows, {n_orig} original + {len(names) - n_orig} behaviour; "
          f"rows with a missing value: {int(bad.sum())}, of them in their data: "
          f"{int(bad[light.index.to_numpy()].sum())} (set to 0)", flush=True)
    M = np.nan_to_num(M, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    fam_all = np.full(len(M), "", dtype=object)
    fam_all[light.index.to_numpy()] = light.family.to_numpy()
    return {"light": light, "F": F, "pos": pos, "M": M, "names": names, "n_orig": n_orig,
            "meta": meta, "fam": fam_all, "sorted": np.lexsort((order, pair))}


def split_pools(light, seed, temporal):  # theirs
    pool_tr, pool_te = [], []
    if temporal:
        light = light[light.ts.notna()]
    for _, d in light.groupby("family"):
        d = d.sort_values("ts", kind="stable") if temporal else d.sample(frac=1.0, random_state=seed)
        k = int(0.7 * len(d))
        pool_tr.append(d.iloc[:k])
        pool_te.append(d.iloc[k:])
    return pd.concat(pool_tr), pd.concat(pool_te)


def sample(pool, fam, n, rng):  # theirs
    d = pool[pool.family == fam]
    return d.sample(n=min(n, len(d)), random_state=int(rng.integers(1e9))).index.to_numpy()


def with_neighbours(srt, targets):
    """The targets plus up to 9 earlier flows between the same two hosts (needed for grouping)."""
    mark = np.zeros(len(srt), dtype=bool)
    mark[targets] = True
    m = mark[srt]
    need = m.copy()
    for back in range(1, 10):
        need[:-back] |= m[back:]
    return np.sort(srt[need])


def batched(fn, X):
    return np.concatenate([fn(X[i:i + 200_000]) for i in range(0, len(X), 200_000)])


def their_model(kind, Xtr, ytr, seed, smoke):  # theirs
    if kind == "rf":
        return RandomForestClassifier(n_estimators=20 if smoke else 100, max_depth=None,
                                      min_samples_leaf=2, class_weight="balanced",
                                      n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    return xgb.XGBClassifier(n_estimators=40 if smoke else 300, max_depth=8, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cpu",
                             scale_pos_weight=(ytr == 0).sum() / max(1, (ytr == 1).sum()),
                             random_state=seed, eval_metric="logloss").fit(Xtr, ytr)


def our_scores(data, tr_ids, targets, union, seed, smoke):
    """The four checks of our frozen model, for the target flows."""
    M, names, fam = data["M"], data["names"], data["fam"]
    rng = np.random.default_rng(1000 + seed)
    fit, stop = [], []
    for name in np.unique(fam[tr_ids].astype(str)):
        ids = rng.permutation(tr_ids[fam[tr_ids] == name])
        k = max(1, int(0.15 * len(ids)))
        stop.append(ids[:k])
        fit.append(ids[k:])
    fit, stop = np.concatenate(fit), np.concatenate(stop)
    n_fit, n_lab = len(fit), len(fit) + len(stop)
    classes = sorted(set(fam[fit].tolist()))
    cid = {c: i for i, c in enumerate(classes)}
    benign_id = cid[BENIGN]
    train, val = np.arange(n_fit), np.arange(n_fit, n_lab)
    trees = 40 if smoke else 600

    frame = pd.DataFrame(M[fit], columns=names)
    cols = h.select_features(frame)
    raw_cols = h.select_features(frame[names[:data["n_orig"]]])
    del frame
    index = {c: i for i, c in enumerate(names)}

    rows = np.concatenate([fit, stop, union])
    A = M[np.ix_(rows, [index[c] for c in cols])]
    y_multi = np.zeros(len(rows), dtype=np.int64)
    y_multi[:n_lab] = [cid.get(v, 0) for v in fam[rows[:n_lab]]]
    y_bin = np.zeros(len(rows), dtype=np.int64)
    y_bin[:n_lab] = fam[rows[:n_lab]] != BENIGN
    multi = improve.fit_lgbm(A, y_multi, train, val, len(classes), seed, trees)
    binary = improve.fit_lgbm(A, y_bin, train, val, 2, seed, trees)
    U = A[n_lab:]
    here = np.searchsorted(union, targets)
    named = batched(multi.predict_proba, U[here]).argmax(axis=1) != benign_id
    q = batched(lambda z: binary.predict_proba(z)[:, 1], U)
    s_bin = improve.logit(q, 1 - q)
    behaviour = [i for i, c in enumerate(cols) if c.startswith("ctx_")]
    normal = np.flatnonzero(y_bin[:n_fit] == 0)
    scaler = h.Scaler().fit(A[normal][:, behaviour])
    forest = IsolationForest(n_estimators=50 if smoke else 300, max_samples=4096,
                             random_state=seed, n_jobs=-1)
    forest.fit(scaler.transform(A[normal][:, behaviour]))
    odd = batched(lambda z: -forest.score_samples(scaler.transform(z)), U[:, behaviour])
    around = {k: v[union] for k, v in data["meta"].items()}
    g_bin = improve.grouped(s_bin, around)[here]
    g_iso = improve.grouped(odd, around)[here]
    del A, U

    rows = np.concatenate([fit, stop, targets])
    R = M[np.ix_(rows, [index[c] for c in raw_cols])]
    Z = h.Scaler().fit(R[normal]).transform(R)
    del R
    y_net = np.zeros(len(rows), dtype=np.int64)
    y_net[:n_lab] = y_multi[:n_lab]
    proba = train_mlp(Z, y_net, train, val, len(classes), seed, 3 if smoke else 30)
    net = improve.logit(1 - proba[n_lab:, benign_id], proba[n_lab:, benign_id])
    return named, g_bin, g_iso, net


def run(data, seed, temporal, smoke, rows, out):
    split = "temporal" if temporal else "random"
    n_btr, n_bte, n_ftr, n_fte = (6000, 3000, 800, 300) if smoke else (100_000, 40_000, 15_000, 5_000)
    rng = np.random.default_rng(seed)
    TR, TE = split_pools(data["light"], seed, temporal)
    btr = sample(TR, BENIGN, n_btr, rng)
    bva, btr = btr[:len(btr) // 5], btr[len(btr) // 5:]  # benign validation, thresholds only
    bte = sample(TE, BENIGN, n_bte, rng)
    atr = {f: sample(TR, f, n_ftr, rng) for f in FAMS}
    ate = {f: sample(TE, f, n_fte, rng) for f in FAMS}
    print(f"train: benign {len(btr)} (+{len(bva)} val), test: benign {len(bte)}")
    print("attack train/test", {f: (len(atr[f]), len(ate[f])) for f in FAMS})
    targets = np.unique(np.concatenate([bva, bte] + list(ate.values())))
    union = with_neighbours(data["sorted"], targets)
    print(f"{len(targets):,} flows to judge, {len(union):,} with their neighbours", flush=True)

    def where(ids):
        return np.searchsorted(targets, ids)

    F, pos, M, n_orig = data["F"], data["pos"], data["M"], data["n_orig"]
    held_list = [f for f in ("Botnet", "PortScan") if f in FAMS] if smoke else FAMS
    for tag in ["known"] + held_list:
        began = time.time()
        train_fams = FAMS if tag == "known" else [f for f in FAMS if f != tag]
        evaluate = FAMS if tag == "known" else [tag]
        tr_ids = np.concatenate([btr] + [atr[f] for f in train_fams])
        ytr = (data["fam"][tr_ids] != BENIGN).astype(int)

        def record(model, budget, found, false):
            for f, flag in found.items():
                rows.append({"split": split, "seed": seed, "model": model, "budget": budget,
                             "scenario": "known" if tag == "known" else "hidden", "family": f,
                             "detection": flag.mean(), "fpr": false.mean()})
            if tag == "known":
                rows.append({"split": split, "seed": seed, "model": model, "budget": budget,
                             "scenario": "known", "family": "ALL",
                             "detection": np.concatenate(list(found.values())).mean(),
                             "fpr": false.mean()})

        for model, kind, ours in (("Their RF", "rf", False), ("Their XGBoost", "xgb", False),
                                  ("Their RF + our features", "rf", True)):
            def take(ids):
                X = F[pos[ids]]
                return np.hstack([X, M[ids, n_orig:]]) if ours else X

            m = their_model(kind, take(tr_ids), ytr, seed, smoke)
            sv, sb = m.predict_proba(take(bva))[:, 1], m.predict_proba(take(bte))[:, 1]
            sa = {f: m.predict_proba(take(ate[f]))[:, 1] for f in evaluate}
            for b in BUDGETS:
                thr = float(np.quantile(sv, 1 - b))
                record(model, b, {f: s >= thr for f, s in sa.items()}, sb >= thr)

        named, g_bin, g_iso, net = our_scores(data, tr_ids, targets, union, seed, smoke)
        v = where(bva)
        for model, checks in (("Our model (frozen)", [g_bin, g_iso, net]),
                              ("Our model without NN", [g_bin, g_iso])):
            for b in BUDGETS:
                flag = named.copy()
                for score in checks:
                    flag |= score > np.quantile(score[v], 1 - b / len(checks))
                record(model, b, {f: flag[where(ate[f])] for f in evaluate}, flag[where(bte)])
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"===== {split} | seed {seed} | trained without: "
              f"{'nothing' if tag == 'known' else tag} | {time.time() - began:.0f}s =====", flush=True)


def show(r, split, budget):
    part = r[(r["split"] == split) & (r["budget"] == budget)]
    hid = part[part["scenario"] == "hidden"]
    wide = hid.pivot_table(index="model", columns="family", values="detection")
    wide = wide[[f for f in FAMS if f in wide.columns]]
    full_set = hid["family"].nunique()
    per = hid.groupby(["model", "seed"])["detection"].agg(["mean", "count"])
    g = per[per["count"] == full_set].groupby("model")["mean"]
    n = g.count()
    wide["MEAN"] = g.mean()
    wide["ci95"] = g.std() * student_t.ppf(0.975, n - 1) / np.sqrt(n)
    wide["seeds"] = n
    wide["FPR"] = hid.groupby("model")["fpr"].mean()
    print(f"\n##### HIDDEN attacks found | {split} split | threshold setting {budget:.1%}")
    print(wide.reindex(MODELS).round(4).to_string())
    spread = hid.pivot_table(index="model", columns="family", values="detection", aggfunc="std")
    print("standard deviation across seeds")
    print(spread.reindex(MODELS).round(3).to_string())
    known = part[(part["scenario"] == "known") & (part["family"] == "ALL")]
    print("KNOWN attacks (all learned)")
    print(known.groupby("model")[["detection", "fpr"]].mean().reindex(MODELS).round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="zaro.csv")
    args = ap.parse_args()
    began = time.time()
    data = load(args.data)
    rows, stopped = [], False
    for seed in range(1 if args.smoke else args.seeds):
        for temporal in (False, True):
            split = "temporal" if temporal else "random"
            if time.time() - began > TIME_LIMIT:
                stopped = True
                break
            print(f"\n----- seed {seed} | {split} | {time.time() - began:.0f}s -----", flush=True)
            run(data, seed, temporal, args.smoke, rows, args.out)
            r = pd.DataFrame(rows)
            one = r[(r["split"] == split) & (r["seed"] == seed) & (r["budget"] == 0.01)]
            hid = one[one["scenario"] == "hidden"]
            known = one[(one["scenario"] == "known") & (one["family"] == "ALL")].set_index("model")
            wide = hid.pivot_table(index="model", columns="family", values="detection")
            wide["MEAN"] = wide.mean(axis=1)
            wide["FPR"] = hid.groupby("model")["fpr"].mean()
            wide["known_found"] = known["detection"]
            wide["known_FPR"] = known["fpr"]
            print(f"\n@@@@@ seed {seed} {split}, 1% setting, this seed only")
            print(wide.reindex(MODELS).round(4).to_string(), flush=True)
        if stopped:
            print(f"time limit: stopped at seed {seed}")
            break
    r = pd.DataFrame(rows)
    print("\n&&&&& FINAL")
    for split in ("random", "temporal"):
        for budget in BUDGETS:
            if (r["split"] == split).any():
                show(r, split, budget)
    if PUBLISHED:
        print("\n" + PUBLISHED)
    print("\nDONE")


if __name__ == "__main__":
    main()
