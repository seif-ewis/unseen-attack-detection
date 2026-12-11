"""New-data test: train on corrected CIC-IDS2017, test on corrected CSE-CIC-IDS2018.

    python cross_test.py --train data2017 --zip CSECICIDS2018_improved.zip

Nothing from 2018 is used for training. Two threshold settings are reported:
  "2017"          thresholds chosen on 2017 validation data (strict transfer)
  "recalibrated"  alert thresholds re-chosen on a separate set of 2018 BENIGN flows,
                  as a new network would do with its own normal traffic
The 2018 zip is read as a stream, so it is never unpacked to disk.
"""

import argparse
import subprocess
import zipfile

import numpy as np
import pandas as pd

import hybrid_ids as h

NEED = ["src ip", "dst ip", "dst port", "timestamp"]
BENIGN_PER_FILE, ATTACK_PER_FILE, CALIBRATION = 150_000, 30_000, 50_000


def family2018(label):
    s = str(label).strip().lower()
    if "attempted" not in s and "web attack" not in s and (
            "bruteforce" in s.replace(" ", "").replace("-", "")) and "web" not in s:
        return "BruteForce"
    return h.family(label)


def stream_csv(zip_path, member, **kwargs):
    proc = subprocess.Popen(["unzip", "-p", zip_path, member], stdout=subprocess.PIPE)
    return proc, pd.read_csv(proc.stdout, encoding="latin-1", low_memory=False, **kwargs)


def read_day(zip_path, member, wanted, limit=None):
    """One CSV: only the needed columns, numbers as float32."""
    proc, reader = stream_csv(zip_path, member, chunksize=500_000, nrows=limit)
    chunks = []
    for chunk in reader:
        chunk.columns = chunk.columns.str.strip()
        low = {c.lower(): c for c in chunk.columns}
        missing = [c for c in NEED + ["label"] if c not in low]
        if missing:
            raise SystemExit(f"{member}: missing columns {missing}; has {list(chunk.columns)}")
        part = {name: pd.to_numeric(chunk[low[name.lower()]], errors="coerce").astype("float32")
                for name in wanted if name.lower() in low}
        for name in NEED + ["label"]:
            part[name] = chunk[low[name]].astype(str)
        chunks.append(pd.DataFrame(part))
    if limit:
        proc.kill()
    elif proc.wait() != 0:
        raise SystemExit(f"{member}: unzip failed, the file may be incomplete")
    return pd.concat(chunks, ignore_index=True)


def load_2018(zip_path, wanted, limit=None, max_files=None):
    members = sorted(m for m in zipfile.ZipFile(zip_path).namelist()
                     if m.lower().endswith(".csv"))
    print("2018 files:", members, flush=True)
    rng = np.random.default_rng(0)
    kept, totals = [], pd.Series(dtype="int64")
    for member in members[:max_files]:
        day = read_day(zip_path, member, wanted, limit)
        day = h.add_context(day)  # computed on every flow, before sampling
        counts = day["label"].value_counts()
        totals = totals.add(counts, fill_value=0)
        fam = day["label"].map(family2018)
        take = []
        for name in fam.dropna().unique():
            ids = np.flatnonzero((fam == name).to_numpy())
            cap = BENIGN_PER_FILE if name == h.BENIGN else ATTACK_PER_FILE
            take.append(rng.choice(ids, min(cap, len(ids)), replace=False))
        take = np.sort(np.concatenate(take))
        sample = day.iloc[take].drop(columns=NEED + ["label"])
        sample["Label"] = fam.iloc[take].to_numpy()
        kept.append(sample)
        print(f"{member}: {len(day):,} flows, time {day['timestamp'].min()} to {day['timestamp'].max()}, "
              f"kept {len(sample):,}", flush=True)
        del day
    print("\n2018 raw labels -> family used (None = dropped)")
    for label, n in totals.sort_values(ascending=False).items():
        print(f"  {label!s:55s} {int(n):>11,}  -> {family2018(label)}")
    return pd.concat(kept, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="folder with the 2017 CSV files")
    ap.add_argument("--zip", required=True, help="CSE-CIC-IDS2018 zip")
    ap.add_argument("--smoke", action="store_true", help="quick code check on a tiny part")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="cross.csv")
    args = ap.parse_args()

    # ---- 2017: train
    df = h.add_context(h.load_csvs(args.train))
    if args.smoke:
        df = df.sample(250_000, random_state=0)
    X, y = h.clean(df)
    del df

    wanted = [c for c in X.columns if not c.startswith("ctx_")]
    members = sorted(m for m in zipfile.ZipFile(args.zip).namelist()
                     if m.lower().endswith(".csv"))
    proc, head = stream_csv(args.zip, members[0], nrows=5)
    proc.kill()
    have = {c.strip().lower() for c in head.columns}
    absent = [c for c in wanted if c.lower() not in have]
    print(f"2017 features: {len(wanted)}; missing in 2018: {absent}")
    print("2018 columns not used:",
          sorted(have - {c.lower() for c in wanted} - set(NEED) - {"label"}))
    if len(absent) > 0.1 * len(wanted):
        raise SystemExit("too many features differ between the two datasets")
    X = X.drop(columns=absent)

    new = load_2018(args.zip, [c for c in wanted if c not in absent],
                    limit=200_000 if args.smoke else None,
                    max_files=2 if args.smoke else None)
    X2, y2 = h.clean(new)
    del new
    X2 = X2[X.columns]

    train, val, test, unseen = h.split(X, y, [], args.seed)
    cols = h.select_features(X.iloc[train])
    classes = sorted(y.iloc[train].unique())
    benign_id = classes.index(h.BENIGN)
    cid = {c: i for i, c in enumerate(classes)}
    A, B = X[cols].to_numpy(), X2[cols].to_numpy()
    y_tr, y_va = y.iloc[train].map(cid).to_numpy(), y.iloc[val].map(cid).to_numpy()

    gbm = h.train_lgbm(A[train], y_tr, A[val], y_va, len(classes), args.seed)
    benign_tr, benign_va = train[y_tr == benign_id], val[y_va == benign_id]
    scaler = h.Scaler().fit(A[benign_tr])
    ae = h.train_autoencoder(scaler.transform(A[benign_tr]),
                             scaler.transform(A[benign_va]), args.seed)

    def outputs(M):
        p = gbm.predict_proba(M)
        return p, h.reconstruction_error(ae, scaler.transform(M))

    p_va, err_va = outputs(A[val])
    t_conf = float(np.quantile(p_va.max(axis=1)[p_va.argmax(axis=1) == y_va], 0.005))
    good_va = y_va == benign_id

    # 2018: set some benign flows aside for recalibration; they are not tested
    y2 = y2.to_numpy()
    rng = np.random.default_rng(args.seed)
    benign2 = np.flatnonzero(y2 == h.BENIGN)
    calib = rng.choice(benign2, min(CALIBRATION, len(benign2) // 2), replace=False)
    keep = np.ones(len(y2), dtype=bool)
    keep[calib] = False

    p_cal, err_cal = outputs(B[calib])
    tests = {"2017 test": (*outputs(A[test]), y.iloc[test].to_numpy()),
             "2018 new data": (*outputs(B[keep]), y2[keep])}
    thresholds = {"2017": (1 - p_va[good_va, benign_id], err_va[good_va]),
                  "recalibrated": (1 - p_cal[:, benign_id], err_cal)}

    rows = []
    for data, (p, err, truth) in tests.items():
        attack = p.argmax(axis=1) != benign_id
        score = 1 - p[:, benign_id]
        for setting, (gbm_ref, ae_ref) in thresholds.items():
            if setting == "recalibrated" and data == "2017 test":
                continue

            def record(method, budget, flag):
                row = {"data": data, "thresholds": setting, "method": method,
                       "fpr_target": budget, "false_alarm": flag[truth == h.BENIGN].mean()}
                for fam in sorted(set(truth) - {h.BENIGN}):
                    row[fam] = flag[truth == fam].mean()
                rows.append(row)

            record("lgbm", 0.0, attack)
            record("lgbm+confidence", 0.0, attack | (p.max(axis=1) < t_conf))
            for budget in h.FPRS:
                t_g = np.quantile(gbm_ref, 1 - budget)
                t_a = np.quantile(ae_ref, 1 - budget)
                record("lgbm_score", budget, attack | (score > t_g))
                record("ae", budget, err > t_a)
                record("hybrid_old", budget,
                       h.decide(p, err, benign_id, t_conf, t_a) != 0)
                record("hybrid_new", budget,
                       attack | (score > np.quantile(gbm_ref, 1 - budget / 2))
                       | (err > np.quantile(ae_ref, 1 - budget / 2)))
        pd.DataFrame(rows).to_csv(args.out, index=False)

    print("\nflows tested per family")
    print(pd.DataFrame({k: pd.Series(v[2]).value_counts() for k, v in tests.items()})
          .fillna(0).astype(int).to_string())
    res = pd.DataFrame(rows)
    for (data, setting), g in res.groupby(["data", "thresholds"], sort=False):
        print(f"\n##### {data} | thresholds: {setting} | share of flows raising an alert")
        print(g.drop(columns=["data", "thresholds"]).dropna(axis=1, how="all")
              .round(4).to_string(index=False))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
