"""Check your own traffic with the round 2 model. It only WRITES A LIST of alerts; it blocks nothing.

    1. python detector.py train     --data cic2017        --model model.joblib
    2. python detector.py calibrate --data my_normal      --model model.joblib
    3. python detector.py scan      --data my_new_traffic --model model.joblib --out alerts.csv

--data is a CSV file or a folder of CSV files. For steps 2 and 3 the CSVs must come from the same
flow tool (same column names) as the corrected CIC-IDS2017. No labels are needed.
Only open model files that you made yourself: loading a model file can run code.
"""

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import hybrid_ids as h
import improve
from tune import block_split

MIN_NORMAL = 10_000  # fewer normal flows than this cannot set a small false-alarm limit
SHOW = ("timestamp", "src ip", "source ip", "src port", "source port",
        "dst ip", "destination ip", "dst port", "destination port", "protocol")


def read(path):
    if os.path.isfile(path):
        df = pd.read_csv(path, low_memory=False, encoding="latin-1")
        df.columns = df.columns.str.strip()
        return df
    return h.load_csvs(path)


def prepare(path, cols):
    """Same features as in training, but keeps every flow that has valid numbers."""
    df = read(path).reset_index(drop=True)
    stamp = df[improve.pick(df, "timestamp")].astype(str)
    t = pd.to_datetime(stamp, format="ISO8601", errors="coerce")
    if t.isna().mean() > 0.001:
        t = pd.to_datetime(stamp, format="mixed", dayfirst=True, errors="coerce")
    if t.isna().mean() > 0.001:
        raise SystemExit(f"cannot read the times, for example {stamp.iloc[0]!r}")
    secs = (t - t.min()).dt.total_seconds().fillna(0).to_numpy()
    src = df[improve.pick(df, "src ip", "source ip")]
    dst = df[improve.pick(df, "dst ip", "destination ip")]
    port = df[improve.pick(df, "dst port", "destination port")]
    extra = improve.add_new_features(df, secs, src, dst, port)
    extra.columns = ["ctx_" + c for c in extra.columns]
    full = pd.concat([h.add_context(df), extra], axis=1)
    missing = [c for c in cols if c not in full.columns]
    if missing:
        raise SystemExit(f"your CSV does not have these columns: {missing}\n"
                         "Make the CSV with the same flow tool as the training data.")
    X = full[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.astype("float32")
    good = X.notna().all(axis=1).to_numpy()
    if not good.any():
        raise SystemExit("no flow has valid numbers")
    if not good.all():
        print(f"WARNING: {(~good).sum():,} flows have missing or broken values and are NOT checked")
    order = np.empty(len(df))
    order[np.argsort(secs, kind="stable")] = np.arange(len(df))
    meta = {"secs": np.floor(secs).astype(np.int64)[good],
            "order": order.astype(np.int64)[good],
            "pair": improve.codes(src, dst)[good]}
    info = df.loc[good, [c for c in df.columns if c.lower() in SHOW]].reset_index(drop=True)
    return X[good].to_numpy(), meta, info


def scores(m, A, meta):
    """Attack names from the first model, and the two grouped scores."""
    p = m["multi"].predict_proba(A)
    best = p.argmax(axis=1)
    names = np.array(m["classes"])[best]
    q = m["binary"].predict_proba(A)[:, 1]
    Z = m["scaler"].transform(A[:, m["behaviour"]])
    odd = np.concatenate([-m["forest"].score_samples(Z[i:i + 200_000])
                          for i in range(0, len(Z), 200_000)])
    binary = improve.grouped(improve.logit(q, 1 - q), meta)
    return names, binary, improve.grouped(odd, meta)


def limits(binary, forest, budget):
    """The budget is split in half between the two scores."""
    return {"binary": float(np.quantile(binary, 1 - budget / 2)),
            "forest": float(np.quantile(forest, 1 - budget / 2)),
            "budget": budget}


def decide(names, binary, forest, t, use_names=True):
    named = (names != h.BENIGN) & use_names
    high = binary > t["binary"]
    unusual = forest > t["forest"]
    return named, high, unusual, named | high | unusual


def train(args):
    X, y, meta = improve.load(args.data, args.smoke)
    tr, va, te = block_split(y, meta["block"], args.seed)
    truth = y.to_numpy()
    rng = np.random.default_rng(args.seed)
    normal = tr[truth[tr] == h.BENIGN]
    normal = rng.choice(normal, min(len(normal), 400_000), replace=False)
    tr = np.sort(np.concatenate([normal, tr[truth[tr] != h.BENIGN]]))
    normal = tr[truth[tr] == h.BENIGN]

    cols = h.select_features(X.iloc[tr])
    A = X[cols].to_numpy()
    classes = sorted(set(truth[tr]))
    cid = {c: i for i, c in enumerate(classes)}
    trees = 80 if args.smoke else 600
    multi = improve.fit_lgbm(A, np.array([cid.get(v, 0) for v in truth]), tr, va,
                             len(classes), args.seed, trees)
    binary = improve.fit_lgbm(A, (truth != h.BENIGN).astype(int), tr, va, 2, args.seed, trees)
    behaviour = [i for i, c in enumerate(cols) if c.startswith("ctx_")]
    scaler = h.Scaler().fit(A[normal][:, behaviour])
    forest = IsolationForest(n_estimators=100 if args.smoke else 300, max_samples=4096,
                             random_state=args.seed, n_jobs=-1)
    forest.fit(scaler.transform(A[normal][:, behaviour]))
    m = {"cols": cols, "classes": classes, "multi": multi, "binary": binary,
         "behaviour": behaviour, "scaler": scaler, "forest": forest,
         "limits": None, "use_names": True}

    names, s_bin, s_for = scores(m, A, meta)
    va_normal = va[truth[va] == h.BENIGN]
    m["lab_limits"] = limits(s_bin[va_normal], s_for[va_normal], args.budget)
    flag = decide(names, s_bin, s_for, m["lab_limits"])[3]
    print("\ncheck on unseen time blocks (lab data, all attack types learned)")
    for fam in sorted(set(truth[te])):
        ids = te[truth[te] == fam]
        what = "false alarms" if fam == h.BENIGN else "found"
        print(f"  {fam:14s} {len(ids):>9,} flows   {what}: {flag[ids].mean():.4f}")
    joblib.dump(m, args.model, compress=3)
    print(f"\nsaved {args.model}. Next: calibrate on your own normal traffic.")


def calibrate(args):
    m = joblib.load(args.model)
    A, meta, _ = prepare(args.data, m["cols"])
    if len(A) < MIN_NORMAL:
        raise SystemExit(f"only {len(A):,} flows; collect at least {MIN_NORMAL:,} normal flows")
    names, binary, forest = scores(m, A, meta)
    m["limits"] = limits(binary, forest, args.budget)
    m["use_names"] = not args.ignore_names
    named = (names != h.BENIGN).mean()
    total = decide(names, binary, forest, m["limits"], m["use_names"])[3].mean()
    print(f"\nnormal flows used: {len(A):,}")
    print(f"named as an attack by the first model: {named:.4%}")
    print(f"alerts on this normal traffic with the new limits: {total:.4%}")
    if named > args.budget and m["use_names"]:
        print("WARNING: the attack names alone give more alerts than your limit. Either this\n"
              "traffic is not really clean, or the model does not fit your network. Check these\n"
              "flows. To switch the names off, run calibrate again with --ignore-names.")
    joblib.dump(m, args.model, compress=3)
    print(f"saved the new limits in {args.model}")


def scan(args):
    m = joblib.load(args.model)
    t = m["limits"]
    if t is None:
        if not args.lab_limits:
            raise SystemExit("run 'calibrate' on your own normal traffic first\n"
                             "(--lab-limits skips this, but expect many false alarms)")
        t = m["lab_limits"]
        print("WARNING: using limits from lab data, not from your network")
    A, meta, info = prepare(args.data, m["cols"])
    names, binary, forest = scores(m, A, meta)
    named, high, unusual, flag = decide(names, binary, forest, t, m["use_names"])
    out = info.copy()
    out["verdict"] = np.where(named, "Known attack", "Suspicious")
    out["attack_name"] = np.where(named, names, "")
    why = np.char.add(np.where(named, "name ", ""), np.where(high, "attack-score ", ""))
    out["why"] = np.char.strip(np.char.add(why, np.where(unusual, "unusual-behaviour", "")))
    out["attack_score"] = binary.round(3)
    out["unusual_score"] = forest.round(4)
    out = out[flag]
    out.to_csv(args.out, index=False)
    print(f"\nflows checked: {len(A):,}")
    print(f"alerts: {len(out):,} ({flag.mean():.3%})")
    if len(out):
        print(out.groupby(["verdict", "attack_name"]).size().to_string())
        source = next((c for c in out.columns if c.lower() in ("src ip", "source ip")), None)
        if source:
            print("\nsources with the most alerts")
            print(out[source].value_counts().head(10).to_string())
    print(f"\nsaved {args.out}. Each alert is something to LOOK AT, not proof of an attack.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name, fn in (("train", train), ("calibrate", calibrate), ("scan", scan)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--data", required=True)
        p.add_argument("--model", default="model.joblib")
        if name != "scan":
            p.add_argument("--budget", type=float, default=0.005,
                           help="false-alarm limit, 0.005 = 0.5%%")
        if name == "train":
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--smoke", action="store_true", help="quick code check only")
        if name == "calibrate":
            p.add_argument("--ignore-names", action="store_true")
        if name == "scan":
            p.add_argument("--out", default="alerts.csv")
            p.add_argument("--lab-limits", action="store_true")
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
