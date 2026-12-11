"""Can one extra check on the ORIGINAL features find hidden Bot? (corrected CIC-IDS2017)

    python botfix.py --data folder [--smoke]

Current design: LightGBM names OR attack-or-normal score OR Isolation Forest (each half the budget).
Option 1 adds a neural net on the original features, option 2 a LightGBM on the original features
(then each of the three checks gets a third of the budget).

Every hidden family and the benign test flows are cut into DEV and FINAL halves by time block.
The option is chosen on DEV with the rule below; FINAL is printed only for the current design and
the chosen one. This experiment was designed AFTER seeing earlier results on the same data.
"""

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import hybrid_ids as h
import improve
from compare import train_mlp
from tune import block_split

warnings.filterwarnings("ignore")
HIDDEN = ["Bot", "PortScan", "BruteForce", "DDoS", "DoS", "WebAttack"]
BUDGETS = (0.001, 0.005, 0.01)
MAIN = 0.005
CURRENT, NET, RAW = "current", "plus neural net", "plus raw LightGBM"
OPTIONS = (CURRENT, NET, RAW)
# the rule, fixed before the run (all on DEV, at the main budget)
MIN_BOT_GAIN, MAX_OTHER_DROP, MAX_FALSE_ALARM = 0.20, 0.02, 0.005
TIME_LIMIT = 8 * 3600  # no new seed after this


def run(X, y, meta, hidden, seed, smoke):
    rng = np.random.default_rng(seed)
    truth = y.to_numpy()
    train, val, test = block_split(y, meta["block"], seed)
    rare = set(y.value_counts()[y.value_counts() < h.MIN_CLASS].index)
    train, val = train[truth[train] != hidden], val[truth[val] != hidden]
    ben = train[truth[train] == h.BENIGN]
    ben = rng.choice(ben, min(len(ben), 400_000), replace=False)
    train = np.sort(np.concatenate([ben, train[truth[train] != h.BENIGN]]))
    normal = train[truth[train] == h.BENIGN]
    val_benign = val[truth[val] == h.BENIGN]
    test_benign = test[truth[test] == h.BENIGN]

    def halves(ids, generator):
        blocks = generator.permutation(np.unique(meta["block"][ids]))
        dev = np.isin(meta["block"][ids], blocks[::2])
        return {"dev": ids[dev], "final": ids[~dev]}

    quiet = halves(test_benign, np.random.default_rng(1000 + seed))
    if hidden == "none":
        families = sorted(set(truth[test]) - {h.BENIGN} - rare)
        attacks = {part: {f: test[truth[test] == f] for f in families} for part in ("dev", "final")}
    else:
        split = halves(np.flatnonzero(truth == hidden), rng)  # same halves as the earlier rounds
        attacks = {part: {hidden: ids} for part, ids in split.items()}
        print(f"  {hidden}: {len(split['dev'])} DEV flows, {len(split['final'])} FINAL flows")

    classes = sorted(set(truth[train]))
    cid = {c: i for i, c in enumerate(classes)}
    benign_id = cid[h.BENIGN]
    multi_y = np.array([cid.get(v, 0) for v in truth])
    binary_y = (truth != h.BENIGN).astype(int)
    trees = 60 if smoke else 600

    def predict(model, M):
        return np.concatenate([model.predict_proba(M[i:i + 200_000])
                               for i in range(0, len(M), 200_000)])

    def attack_score(proba):
        return improve.logit(1 - proba[:, benign_id], proba[:, benign_id])

    # the two extra checks, on the original features only
    raw = h.select_features(X[[c for c in X.columns if not c.startswith("ctx_")]].iloc[train])
    A = X[raw].to_numpy()
    extra = {}
    model = improve.fit_lgbm(A, multi_y, train, val, len(classes), seed, trees)
    extra[RAW] = attack_score(predict(model, A))
    Z = h.Scaler().fit(A[normal]).transform(A)
    extra[NET] = attack_score(train_mlp(Z, multi_y, train, val, len(classes), seed,
                                        3 if smoke else 30))
    del A, Z, model

    # the current design
    cols = h.select_features(X.iloc[train])
    C = X[cols].to_numpy()
    model = improve.fit_lgbm(C, multi_y, train, val, len(classes), seed, trees)
    named = predict(model, C).argmax(axis=1) != benign_id
    model = improve.fit_lgbm(C, binary_y, train, val, 2, seed, trees)
    q = predict(model, C)[:, 1]
    behaviour = [i for i, c in enumerate(cols) if c.startswith("ctx_")]
    scaler = h.Scaler().fit(C[normal][:, behaviour])
    Z = scaler.transform(C[:, behaviour])
    forest = IsolationForest(n_estimators=50 if smoke else 300, max_samples=4096,
                             random_state=seed, n_jobs=-1).fit(Z[normal])
    odd = np.concatenate([-forest.score_samples(Z[i:i + 200_000])
                          for i in range(0, len(Z), 200_000)])
    base = [improve.grouped(improve.logit(q, 1 - q), meta), improve.grouped(odd, meta)]

    def over(score, b):
        return score > np.quantile(score[val_benign], 1 - b)

    rows = []
    for option in OPTIONS:
        checks = base if option == CURRENT else base + [extra[option]]
        for budget in BUDGETS:
            flag = named.copy()
            for score in checks:
                flag |= over(score, budget / len(checks))
            for part in ("dev", "final"):
                for family, ids in attacks[part].items():
                    rows.append({"hidden": hidden, "seed": seed, "option": option,
                                 "budget": budget, "part": part, "family": family,
                                 "found": flag[ids].mean(),
                                 "false_alarm": flag[quiet[part]].mean()})
    return rows


def table(r, part, budget, options):
    """Mean over seeds: hidden families, their average and the false alarms."""
    g = r[(r["hidden"] != "none") & (r["part"] == part) & (r["budget"] == budget)
          & r["option"].isin(options)]
    wide = g.pivot_table(index="option", columns="family", values="found")
    wide["MEAN"] = wide.mean(axis=1)
    wide["false_alarm"] = g.groupby("option")["false_alarm"].mean()
    return wide.reindex([o for o in options if o in wide.index])


def choose(r):
    t = table(r, "dev", MAIN, OPTIONS)
    others = [f for f in HIDDEN if f != "Bot" and f in t.columns]
    best = CURRENT
    for option in (NET, RAW):
        gain = t.loc[option, "Bot"] - t.loc[CURRENT, "Bot"]
        drop = (t.loc[CURRENT, others] - t.loc[option, others]).max() if others else 0.0
        ok = (gain >= MIN_BOT_GAIN and drop <= MAX_OTHER_DROP
              and t.loc[option, "false_alarm"] <= MAX_FALSE_ALARM)
        print(f"RULE {option}: Bot gain {gain:.4f}, largest drop {drop:.4f}, "
              f"false alarms {t.loc[option, 'false_alarm']:.4f} -> {'passes' if ok else 'fails'}")
        if ok and (best == CURRENT or t.loc[option, "MEAN"] > t.loc[best, "MEAN"]):
            best = option
    return best


def report(r):
    for budget in BUDGETS:
        print(f"\n##### DEV halves, budget {budget:.1%} (used to choose)")
        print(table(r, "dev", budget, OPTIONS).round(4).to_string())
    best = choose(r)
    print(f"\nDECISION: {best}")
    shown = [CURRENT] if best == CURRENT else [CURRENT, best]
    for budget in BUDGETS:
        print(f"\n##### FINAL halves, budget {budget:.1%}")
        print(table(r, "final", budget, shown).round(4).to_string())
        g = r[(r["hidden"] != "none") & (r["part"] == "final") & (r["budget"] == budget)
              & r["option"].isin(shown)]
        spread = g.pivot_table(index="option", columns="family", values="found", aggfunc="std")
        print("standard deviation across seeds")
        print(spread.round(3).to_string())
        known = r[(r["hidden"] == "none") & (r["part"] == "final") & (r["budget"] == budget)
                  & r["option"].isin(shown)]
        if len(known):
            t = known.pivot_table(index="option", columns="family", values="found")
            t["false_alarm"] = known.groupby("option")["false_alarm"].mean()
            print("LEARNED attacks raising an alert")
            print(t.round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="botfix.csv")
    args = ap.parse_args()
    began = time.time()
    X, y, meta = improve.load(args.data, args.smoke)
    plan = ["Bot", "DoS", "none"] if args.smoke else HIDDEN + ["none"]
    rows = []
    for seed in range(1 if args.smoke else args.seeds):
        if time.time() - began > TIME_LIMIT:
            print(f"time limit: stopping before seed {seed}")
            break
        for hidden in plan:
            print(f"===== hidden: {hidden} | seed {seed} | {time.time() - began:.0f}s =====",
                  flush=True)
            rows += run(X, y, meta, hidden, seed, args.smoke)
            pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\n@@@@@ DEV after seed {seed}")
        print(table(pd.DataFrame(rows), "dev", MAIN, OPTIONS).round(4).to_string(), flush=True)
    report(pd.DataFrame(rows))
    print("\nDONE")


if __name__ == "__main__":
    main()
