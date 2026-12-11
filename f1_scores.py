"""F1 scores of the paper (Tables 7 and 8), from the CSV written by zaro.py or cidds.py.

    python f1_scores.py zaro.csv  --data 2017
    python f1_scores.py cidds.csv --data cidds

The CSV holds detection (recall) and the false-alarm rate. Precision also needs the number of test
flows, which is fixed for each dataset and printed in the run log ("attack train/test ...").
Only the Python standard library is used.
"""

import argparse
import csv
from collections import defaultdict
from statistics import mean

NORMAL_TEST = 40_000
ATTACK_TEST = {
    "2017": {"DoS": 5000, "DDoS": 5000, "PortScan": 2309, "BruteForce": 2080,
             "Botnet": 221, "WebAttack": 32},
    "cidds": {"DoS": 5000, "PortScan": 5000, "BruteForce": 1498},
}


def f1(detection, false_alarm, attacks):
    tp = detection * attacks
    fp = false_alarm * NORMAL_TEST
    fn = attacks - tp
    return 100 * 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--data", choices=ATTACK_TEST, required=True)
    ap.add_argument("--budget", type=float, default=0.01, help="false-alarm target (paper: 0.01)")
    args = ap.parse_args()
    counts = ATTACK_TEST[args.data]

    hidden = defaultdict(lambda: defaultdict(list))  # (split, model) -> seed -> F1 per type
    per_type = defaultdict(list)                     # (split, model, type) -> F1 per seed
    known = defaultdict(list)                        # (split, model) -> F1 per seed
    with open(args.csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if abs(float(r["budget"]) - args.budget) > 1e-9:
                continue
            key = (r["split"], r["model"])
            if r["scenario"] == "hidden":
                if r["family"] not in counts:
                    raise SystemExit(f"attack type {r['family']} is not in --data {args.data}")
                score = f1(float(r["detection"]), float(r["fpr"]), counts[r["family"]])
                hidden[key][r["seed"]].append(score)
                per_type[key + (r["family"],)].append(score)
            elif r["family"] == "ALL":  # the pooled row of the run with all types learned
                known[key].append(f1(float(r["detection"]), float(r["fpr"]), sum(counts.values())))
    if not hidden and not known:
        raise SystemExit(f"no rows with budget {args.budget}")

    print("F1 on hidden types: mean over types, then over seeds")
    for (split, model), seeds in hidden.items():
        print(f"  {split:9s} {model:26s} {mean(mean(v) for v in seeds.values()):5.1f}")
    print("\nF1 on hidden types, per type")
    for (split, model, family), values in per_type.items():
        print(f"  {split:9s} {model:26s} {family:11s} {mean(values):5.1f}")
    print("\nF1 with all types in training (attack against normal)")
    for (split, model), values in known.items():
        print(f"  {split:9s} {model:26s} {mean(values):5.1f}")


if __name__ == "__main__":
    main()
