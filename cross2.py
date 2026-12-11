"""Train on corrected CIC-IDS2017, test the FINAL design and older methods on corrected CSE-CIC-IDS2018.

    python cross2.py --train data2017 --zip CSECICIDS2018_improved.zip [--smoke]

Nothing from 2018 trains a model. Alarm limits are reported twice: from 2017 validation benign
flows, and set again from separate 2018 benign flows (like calibrating on a new network).
Features are computed on every 2018 flow; scoring is done on a sample.
"""

import argparse
import warnings
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier

import cross_test as c
import hybrid_ids as h
import improve
from tune import block_split

warnings.filterwarnings("ignore")
BUDGETS = (0.001, 0.005, 0.01)
BENIGN_PER_FILE, ATTACK_PER_FILE, CALIB_PER_FILE = 100_000, 30_000, 6_000


def predict(model, M):
    return np.concatenate([model.predict_proba(M[i:i + 200_000]) for i in range(0, len(M), 200_000)])


def fit_all(folder, absent_in_2018, smoke):
    X, y, meta = improve.load(folder, smoke)
    X = X.drop(columns=[col for col in X.columns if col in absent_in_2018])
    train, val, _ = block_split(y, meta["block"], 0)
    truth = y.to_numpy()
    rng = np.random.default_rng(0)
    ben = train[truth[train] == h.BENIGN]
    ben = rng.choice(ben, min(len(ben), 400_000), replace=False)
    train = np.sort(np.concatenate([ben, train[truth[train] != h.BENIGN]]))
    normal = train[truth[train] == h.BENIGN]
    val_benign = val[truth[val] == h.BENIGN]
    classes = sorted(set(truth[train]))
    cid = {k: i for i, k in enumerate(classes)}
    multi_y = np.array([cid.get(v, 0) for v in truth])
    trees = 60 if smoke else 600
    m = {"benign": cid[h.BENIGN]}

    m["raw"] = h.select_features(X[[k for k in X.columns if not k.startswith("ctx_")]].iloc[train])
    A = X[m["raw"]].to_numpy()
    m["rf"] = RandomForestClassifier(n_estimators=20 if smoke else 100, n_jobs=-1,
                                     random_state=0).fit(A[train], multi_y[train])
    m["lgbm_raw"] = improve.fit_lgbm(A, multi_y, train, val, len(classes), 0, trees)
    m["scale_raw"] = h.Scaler().fit(A[normal])
    Z = m["scale_raw"].transform(A)
    m["ae"] = h.train_autoencoder(Z[normal], Z[val_benign], 0, epochs=3 if smoke else 40)
    del Z

    m["all"] = h.select_features(X.iloc[train])
    C = X[m["all"]].to_numpy()
    m["multi"] = improve.fit_lgbm(C, multi_y, train, val, len(classes), 0, trees)
    m["binary"] = improve.fit_lgbm(C, (truth != h.BENIGN).astype(int), train, val, 2, 0, trees)
    m["behaviour"] = [i for i, k in enumerate(m["all"]) if k.startswith("ctx_")]
    m["scale_beh"] = h.Scaler().fit(C[normal][:, m["behaviour"]])
    m["iso"] = IsolationForest(n_estimators=50 if smoke else 300, max_samples=4096, random_state=0,
                               n_jobs=-1).fit(m["scale_beh"].transform(C[normal][:, m["behaviour"]]))
    # 2017 validation benign scores, for the 2017 limits
    wanted = [k for k in X.columns if not k.startswith("ctx_")]
    return m, score(m, X, meta, val_benign), wanted


def score(m, X, meta, keep):
    """Scores for the rows `keep`. Grouping uses all rows of X."""
    out = {}
    A = X[m["raw"]].to_numpy()[keep]
    for name in ("rf", "lgbm_raw"):
        p = predict(m[name], A)
        out[f"{name}_named"] = p.argmax(axis=1) != m["benign"]
        out[f"{name}_score"] = improve.logit(1 - p[:, m["benign"]], p[:, m["benign"]])
    out["ae_score"] = h.reconstruction_error(m["ae"], m["scale_raw"].transform(A))
    C = X[m["all"]].to_numpy()
    p = predict(m["multi"], C[keep])
    out["ours_named"] = p.argmax(axis=1) != m["benign"]
    q = predict(m["binary"], C)[:, 1]
    s_bin = improve.logit(q, 1 - q)
    Z = m["scale_beh"].transform(C[:, m["behaviour"]])
    odd = np.concatenate([-m["iso"].score_samples(Z[i:i + 200_000]) for i in range(0, len(Z), 200_000)])
    out["bin_score"], out["iso_score"] = s_bin[keep], odd[keep]
    out["bin_grouped"] = improve.grouped(s_bin, meta)[keep]
    out["iso_grouped"] = improve.grouped(odd, meta)[keep]
    return out


def day_scores(m, zip_path, member, wanted, rng, limit):
    day = c.read_day(zip_path, member, wanted, limit)
    stamp = day["timestamp"]
    t = pd.to_datetime(stamp, format="ISO8601", errors="coerce")
    if t.isna().mean() > 0.001:
        t = pd.to_datetime(stamp, format="mixed", dayfirst=True, errors="coerce")
    secs = (t - t.min()).dt.total_seconds().fillna(0).to_numpy()
    extra = improve.add_new_features(day, secs, day["src ip"], day["dst ip"], day["dst port"])
    extra = extra.astype("float32")
    extra.columns = ["ctx_" + k for k in extra.columns]
    family = day["label"].map(c.family2018).to_numpy()
    order = np.empty(len(day), dtype=np.int64)
    order[np.argsort(secs, kind="stable")] = np.arange(len(day))
    pair = improve.codes(day["src ip"], day["dst ip"])
    full = pd.concat([h.add_context(day), extra], axis=1)
    del day, extra

    columns = list(dict.fromkeys(m["raw"] + m["all"]))
    values = full[columns].astype("float32").to_numpy()
    del full
    good = np.isfinite(values).all(axis=1)

    take, calib = [], []
    for name in pd.unique(family[pd.notna(family)]):
        ids = np.flatnonzero((family == name) & good)
        if name == h.BENIGN:
            ids = rng.permutation(ids)[:BENIGN_PER_FILE + CALIB_PER_FILE]
            n_cal = min(CALIB_PER_FILE, len(ids) // 3)
            calib.append(ids[:n_cal])
            take.append(ids[n_cal:])
        else:
            take.append(rng.choice(ids, min(ATTACK_PER_FILE, len(ids)), replace=False))
    calib = np.concatenate(calib) if calib else np.array([], dtype=int)
    chosen = np.concatenate(take + [calib]).astype(int)

    # grouping needs up to 9 earlier flows between the same two hosts
    usable = np.flatnonzero(good)
    srt = usable[np.lexsort((order[usable], pair[usable]))]
    is_chosen = np.zeros(len(values), dtype=bool)
    is_chosen[chosen] = True
    mark = is_chosen[srt]
    need = mark.copy()
    for back in range(1, 10):
        need[:-back] |= mark[back:]
    rows = np.sort(srt[need])
    keep = np.flatnonzero(is_chosen[rows])
    X = pd.DataFrame(values[rows], columns=columns)
    meta = {"secs": np.floor(secs[rows]).astype(np.int64), "order": order[rows], "pair": pair[rows]}
    out = score(m, X, meta, keep)
    out["family"] = family[rows][keep].astype(str)
    is_cal = np.zeros(len(values), dtype=bool)
    is_cal[calib] = True
    out["calib"] = is_cal[rows][keep]
    print(f"{member}: {len(values):,} flows, scored {len(keep):,} "
          f"(plus {len(rows) - len(keep):,} neighbours)", flush=True)
    return out


def evaluate(test, limits, label):
    truth = test["family"]
    rows = []

    def over(name, b):
        return test[name] > np.quantile(limits[name], 1 - b)

    def record(model, budget, flag):
        row = {"limits": label, "model": model, "budget": budget,
               "false_alarm": flag[truth == h.BENIGN].mean()}
        for fam in sorted(set(truth) - {h.BENIGN}):
            row[fam] = flag[truth == fam].mean()
        rows.append(row)

    record("Random forest, as usual", 0.0, test["rf_named"])
    record("LightGBM, as usual", 0.0, test["lgbm_raw_named"])
    for b in BUDGETS:
        record("Random forest", b, test["rf_named"] | over("rf_score", b))
        record("LightGBM", b, test["lgbm_raw_named"] | over("lgbm_raw_score", b))
        record("Autoencoder only", b, over("ae_score", b))
        record("First design: LightGBM + autoencoder", b,
               test["lgbm_raw_named"] | over("lgbm_raw_score", b / 2) | over("ae_score", b / 2))
        record("Ours without grouping", b,
               test["ours_named"] | over("bin_score", b / 2) | over("iso_score", b / 2))
        record("OURS (final)", b,
               test["ours_named"] | over("bin_grouped", b / 2) | over("iso_grouped", b / 2))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="cross2.csv")
    args = ap.parse_args()

    members = sorted(x for x in zipfile.ZipFile(args.zip).namelist() if x.lower().endswith(".csv"))
    proc, head = c.stream_csv(args.zip, members[0], nrows=5)
    proc.kill()
    have = {k.strip().lower() for k in head.columns}
    names = pd.read_csv(next(iter(sorted(__import__("glob").glob(args.train + "/**/*.csv",
                                                                recursive=True)))), nrows=1)
    absent = [k.strip() for k in names.columns if k.strip().lower() not in have]
    print("2017 columns missing in 2018:", absent)

    m, ref_2017, wanted = fit_all(args.train, set(absent), args.smoke)
    print("models trained", flush=True)

    rng = np.random.default_rng(0)
    parts = []
    for member in members[:2] if args.smoke else members:
        parts.append(day_scores(m, args.zip, member, wanted, rng, 200_000 if args.smoke else None))
        everything = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        calib = everything["calib"]
        test = {k: v[~calib] for k, v in everything.items()}
        ref_2018 = {k: v[calib] for k, v in everything.items()}
        rows = evaluate(test, ref_2017, "2017") + evaluate(test, ref_2018, "set again on 2018")
        pd.DataFrame(rows).to_csv(args.out, index=False)

    print("\nflows scored per family\n", pd.Series(test["family"]).value_counts().to_string())
    print("calibration flows:", int(calib.sum()))
    res = pd.DataFrame(rows)
    for label, g in res.groupby("limits", sort=False):
        print(f"\n##### 2018 new data | limits: {label} | share of flows raising an alert")
        print(g.drop(columns="limits").round(4).to_string(index=False))
    print("\nDONE")


if __name__ == "__main__":
    main()
