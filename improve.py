"""Second round: better detection of HIDDEN PortScan, BruteForce and Bot (CIC-IDS2017).

    python improve.py --data folder [--smoke]

Strict time-block split. A hidden family is never used for training or validation.
Its flows are cut into two halves by time block: DEV (used to choose the design) and
FINAL (only reported). Alarm thresholds come from benign VALIDATION flows only, and
false alarms are measured on benign TEST flows.
"""

import argparse
import warnings
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import hybrid_ids as h
from tune import block_split

warnings.filterwarnings("ignore", message="X does not have valid feature names")
TARGETS = ["PortScan", "BruteForce", "Bot"]
BUDGETS = (0.001, 0.005, 0.01)


def pick(df, *names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    raise SystemExit(f"none of the columns {names}; have {list(df.columns)}")


def codes(*series):
    t = pd.DataFrame({i: s.to_numpy() for i, s in enumerate(series)})
    return t.groupby(list(t.columns), sort=False, dropna=False).ngroup().to_numpy()


def distinct_in_window(group, secs, value, window):
    """For each flow: different `value`s of its group in the last `window` seconds."""
    order = np.lexsort((secs, group))
    g, s, v = group[order].tolist(), secs[order].tolist(), value[order].tolist()
    out = np.empty(len(g))
    seen, left = Counter(), 0
    for i in range(len(g)):
        if i and g[i] != g[i - 1]:
            seen, left = Counter(), i
        seen[v[i]] += 1
        while s[i] - s[left] > window:
            seen[v[left]] -= 1
            if not seen[v[left]]:
                del seen[v[left]]
            left += 1
        out[i] = len(seen)
    result = np.empty(len(g))
    result[order] = out
    return result


def rolling(group, secs, value, n, how):
    """Statistic of `value` over the last n flows of the group (this one included)."""
    order = np.lexsort((secs, group))
    r = pd.Series(value[order]).groupby(group[order]).rolling(n, min_periods=1)
    stat = (r.mean() if how == "mean" else r.std(ddof=0)).reset_index(level=0, drop=True)
    out = np.empty(len(group))
    out[order] = stat.sort_index().to_numpy()
    return out


def add_new_features(df, secs, src, dst, port):
    """30 more causal features: variety (scans), repetition (brute force, bots), no reply."""
    s_code, pair, service = codes(src), codes(src, dst), codes(src, dst, port)
    port_code, dst_code = codes(port), codes(dst)
    new = {}
    for w in (10, 60, 600):
        new[f"new_src_ports_{w}s"] = distinct_in_window(s_code, secs, port_code, w)
        new[f"new_src_hosts_{w}s"] = distinct_in_window(s_code, secs, dst_code, w)
        new[f"new_pair_ports_{w}s"] = distinct_in_window(pair, secs, port_code, w)
    base = {
        "bytes": pd.to_numeric(df[pick(df, "total length of fwd packet",
                                       "total length of fwd packets")], errors="coerce"),
        "reply": pd.to_numeric(df[pick(df, "total length of bwd packet",
                                       "total length of bwd packets")], errors="coerce"),
        "time": pd.to_numeric(df[pick(df, "flow duration")], errors="coerce"),
    }
    base = {k: np.log1p(v.fillna(0).clip(lower=0).to_numpy(float)) for k, v in base.items()}
    answered = pd.to_numeric(df[pick(df, "total bwd packets", "total backward packets")],
                             errors="coerce").fillna(0).to_numpy()
    no_reply = (answered == 0).astype(float)
    for name, key in (("pair", pair), ("service", service)):
        for k, v in base.items():
            new[f"new_{name}_{k}_mean20"] = rolling(key, secs, v, 20, "mean")
            new[f"new_{name}_{k}_std20"] = rolling(key, secs, v, 20, "std")
    for name, key in (("src", s_code), ("pair", pair), ("service", service)):
        new[f"new_{name}_noreply50"] = rolling(key, secs, no_reply, 50, "mean")
    # long memory: how often this source has used this service in the past hour
    ordered = np.lexsort((secs, service))
    combined = service[ordered] * 1e8 + secs[ordered]
    count = np.empty(len(secs))
    count[ordered] = np.arange(len(secs)) - np.searchsorted(combined, combined - 3600) + 1
    new["new_service_count_3600s"] = count
    gap = np.empty(len(secs))
    gap[ordered] = pd.Series(secs[ordered]).groupby(service[ordered]).diff().fillna(3600)
    for n in (5, 30):
        mean = rolling(service, secs, gap, n, "mean")
        new[f"new_service_regularity{n}"] = rolling(service, secs, gap, n, "std") / (mean + 1e-3)
    print(f"added {len(new)} new features", flush=True)
    return pd.DataFrame(new, index=df.index)


def load(folder, smoke):
    df = h.load_csvs(folder)
    stamp = df[pick(df, "timestamp")].astype(str)
    t = pd.to_datetime(stamp, format="ISO8601", errors="coerce")
    if t.isna().mean() > 0.001:
        t = pd.to_datetime(stamp, format="mixed", dayfirst=True, errors="coerce")
    secs = (t - t.min()).dt.total_seconds().fillna(0).to_numpy()
    src = df[pick(df, "src ip", "source ip")]
    dst = df[pick(df, "dst ip", "destination ip")]
    port = df[pick(df, "dst port", "destination port")]
    extra = add_new_features(df, secs, src, dst, port)
    # "ctx__" columns are carried through cleaning and removed before modelling
    order = np.empty(len(df))
    order[np.argsort(secs, kind="stable")] = np.arange(len(df))
    keys = pd.DataFrame({"ctx__block": secs // 120, "ctx__secs": np.floor(secs),
                         "ctx__order": order, "ctx__pair": codes(src, dst)}, index=df.index)
    df = h.add_context(df)
    extra.columns = ["ctx_" + c for c in extra.columns]
    df = pd.concat([df, extra, keys], axis=1)
    if smoke:
        df = df.sample(400_000, random_state=0)
    X, y = h.clean(df)
    meta = {k: X.pop(f"ctx__{k}").to_numpy().astype(np.int64)
            for k in ("block", "secs", "order", "pair")}
    return X, y, meta


def grouped(score, meta, n=10, window=60):
    """Mean score of the last n flows (within `window` seconds) between the same two hosts."""
    order = np.lexsort((meta["order"], meta["pair"]))
    g, s, v = meta["pair"][order], meta["secs"][order], score[order]
    total, count = v.copy(), np.ones(len(v))
    for back in range(1, n):
        ok = (g[back:] == g[:-back]) & (s[back:] - s[:-back] <= window)
        total[back:][ok] += v[:-back][ok]
        count[back:][ok] += 1
    out = np.empty(len(v))
    out[order] = total / count
    return out


def fit_lgbm(A, target, train, val, n_classes, seed, trees):
    freq = np.bincount(target[train], minlength=n_classes)
    w = np.sqrt(len(train) / (n_classes * np.maximum(freq, 1)))
    kind = "binary" if n_classes == 2 else "multiclass"
    model = lgb.LGBMClassifier(objective=kind, n_estimators=trees, learning_rate=0.05,
                               num_leaves=31, min_child_samples=100, reg_lambda=5.0,
                               colsample_bytree=0.5, subsample=0.8, subsample_freq=1,
                               random_state=seed, n_jobs=-1, verbose=-1)
    model.fit(A[train], target[train], sample_weight=w[target[train]],
              eval_set=[(A[val], target[val])], eval_sample_weight=[w[target[val]]],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model


def logit(p_attack, p_benign):
    return np.log(p_attack + 1e-12) - np.log(p_benign + 1e-12)


def run(X, y, meta, hidden, seed, smoke):
    train, val, test = block_split(y, meta["block"], seed)
    truth = y.to_numpy()
    rare = set(y.value_counts()[y.value_counts() < h.MIN_CLASS].index)
    train = train[truth[train] != hidden]
    val = val[truth[val] != hidden]
    rng = np.random.default_rng(seed)
    ben = train[truth[train] == h.BENIGN]
    ben = rng.choice(ben, min(len(ben), 400_000), replace=False)
    train = np.sort(np.concatenate([ben, train[truth[train] != h.BENIGN]]))
    val_benign = val[truth[val] == h.BENIGN]
    test_benign = test[truth[test] == h.BENIGN]

    evaluate = {}
    if hidden != "none":
        ids = np.flatnonzero(truth == hidden)
        blocks = rng.permutation(np.unique(meta["block"][ids]))
        dev = np.isin(meta["block"][ids], blocks[::2])
        evaluate = {"dev": ids[dev], "final": ids[~dev]}
        print(f"hidden {hidden}: {dev.sum()} DEV flows, {(~dev).sum()} FINAL flows")
    else:
        for fam in sorted(set(truth[test]) - {h.BENIGN} - rare):
            evaluate[fam] = test[truth[test] == fam]

    classes = sorted(set(truth[train]))
    cid = {c: i for i, c in enumerate(classes)}
    multi_y = np.array([cid.get(v, 0) for v in truth])
    binary_y = (truth != h.BENIGN).astype(int)
    benign_id = cid[h.BENIGN]
    trees = 80 if smoke else 600

    old_cols = [c for c in X.columns if not c.startswith("ctx_new_")]
    rows = []
    for fs, columns in (("old", old_cols), ("new", list(X.columns))):
        cols = h.select_features(X[columns].iloc[train])
        A = X[cols].to_numpy()
        multi = fit_lgbm(A, multi_y, train, val, len(classes), seed, trees)
        p = multi.predict_proba(A)
        named = p.argmax(axis=1) != benign_id
        scores = {"multi": logit(1 - p[:, benign_id], p[:, benign_id])}
        binary = fit_lgbm(A, binary_y, train, val, 2, seed, trees)
        q = binary.predict_proba(A)[:, 1]
        scores["binary"] = logit(q, 1 - q)

        behaviour = [i for i, c in enumerate(cols) if c.startswith("ctx_")]
        normal = train[truth[train] == h.BENIGN]
        scaler = h.Scaler().fit(A[normal][:, behaviour])
        Z = scaler.transform(A[:, behaviour])
        ae = h.train_autoencoder(Z[normal], Z[val_benign], seed, epochs=5 if smoke else 40)
        scores["autoencoder"] = np.log(h.reconstruction_error(ae, Z) + 1e-12)
        forest = IsolationForest(n_estimators=100 if smoke else 300, max_samples=4096,
                                 random_state=seed, n_jobs=-1).fit(Z[normal])
        scores["forest"] = np.concatenate(
            [-forest.score_samples(Z[i:i + 200_000]) for i in range(0, len(Z), 200_000)])

        for level in ("per flow", "grouped"):
            s = {k: (v if level == "per flow" else grouped(v, meta)) for k, v in scores.items()}
            for budget in BUDGETS:
                def over(name, b):
                    return s[name] > np.quantile(s[name][val_benign], 1 - b)

                flags = {name: over(name, budget) for name in s}
                for other in ("autoencoder", "forest"):
                    flags[f"binary+{other}"] = (over("binary", budget / 2)
                                                | over(other, budget / 2))
                for name, flag in flags.items():
                    if name.startswith(("multi", "binary")):
                        flag = flag | named  # an attack named by LightGBM always alerts
                    rows.append({"hidden": hidden, "seed": seed, "features": fs,
                                 "level": level, "method": name, "budget": budget,
                                 "false_alarm": flag[test_benign].mean(),
                                 **{k: flag[i].mean() for k, i in evaluate.items()}})
        print(f"  done {fs} features ({len(cols)} used)", flush=True)
    return rows


def report(r):
    keys = ["features", "level", "method", "budget"]
    hid = r[r["hidden"] != "none"]
    fam = hid.groupby(keys + ["hidden"])[["false_alarm", "dev", "final"]].mean().reset_index()
    for budget in BUDGETS:
        part = fam[fam["budget"] == budget]
        wide = part.pivot_table(index=keys[:3], columns="hidden", values="dev")
        wide["mean_dev"] = wide.mean(axis=1)
        wide["false_alarm"] = part.groupby(keys[:3])["false_alarm"].mean()
        wide = wide.sort_values("mean_dev", ascending=False)
        print(f"\n##### DEV halves, target false alarms {budget:.1%} (used to choose)")
        print(wide.round(4).to_string())
        best = wide.index[0]
        base = ("old", "per flow", "multi")
        print(f"\n##### FINAL halves, target false alarms {budget:.1%}: before and after")
        for title, key in (("before (old, per flow, multi)", base),
                           (f"chosen on DEV {best}", best)):
            g = hid[(hid["budget"] == budget) & (hid["features"] == key[0])
                    & (hid["level"] == key[1]) & (hid["method"] == key[2])]
            t = g.groupby("hidden")[["final", "false_alarm"]].agg(["mean", "std"])
            print(title)
            print(t.round(4).to_string())
        known = r[(r["hidden"] == "none") & (r["budget"] == budget)]
        for key in (base, best):
            g = known[(known["features"] == key[0]) & (known["level"] == key[1])
                      & (known["method"] == key[2])]
            print(f"\nLEARNED attacks found, {key}")
            print(g.drop(columns=keys + ["hidden", "seed"]).mean().dropna().round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="improve.csv")
    args = ap.parse_args()
    X, y, meta = load(args.data, args.smoke)
    rows = []
    for seed in range(1 if args.smoke else args.seeds):
        for hidden in TARGETS + ["none"]:
            print(f"===== hidden: {hidden} | seed {seed} =====", flush=True)
            rows += run(X, y, meta, hidden, seed, args.smoke)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    report(pd.DataFrame(rows))
    print("\nDONE")


if __name__ == "__main__":
    main()
