"""Hybrid intrusion detection: LightGBM (known attacks) + autoencoder (anomalies).

    python hybrid_ids.py --demo                       # synthetic data, code check only
    python hybrid_ids.py --data data --unknown Bot    # hold one attack family out
    python hybrid_ids.py --data data --loao           # all known, then hide each family
    python hybrid_ids.py --data data --loao --context # add recent-behaviour features
"""

import argparse
import copy
import glob
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

# Identifiers and metadata: the model must not learn "which machine / when".
LEAKY = {
    "id", "flow id", "source ip", "src ip", "source port", "src port",
    "destination ip", "dst ip", "destination port", "dst port", "timestamp",
    "attempted category", "fwd header length.1",
}
BENIGN = "Benign"
MIN_CLASS = 100  # families rarer than this cannot be split reliably
FPRS = (0.01, 0.02, 0.05)  # false-alarm budgets, set on benign validation flows


# ---------------------------------------------------------------- data

def family(label):
    s = str(label).strip().lower()
    if "attempted" in s:
        return None  # ambiguous flows in the corrected CIC-IDS2017 release
    if s == "benign":
        return BENIGN
    # order matters: "Web Attack - Brute Force" is a web attack, "DDoS" is not DoS
    for key, name in [("web attack", "WebAttack"), ("ddos", "DDoS"),
                      ("portscan", "PortScan"), ("port scan", "PortScan"),
                      ("patator", "BruteForce"), ("heartbleed", "Heartbleed"),
                      ("infiltration", "Infiltration"), ("bot", "Bot"), ("dos", "DoS")]:
        if key in s:
            return name
    return str(label).strip()


def load_csvs(folder):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))
    if not files:
        raise SystemExit(f"No CSV files found in '{folder}'")
    frames = []
    for path in files:
        print("reading", path)
        df = pd.read_csv(path, low_memory=False, encoding="latin-1")
        df.columns = df.columns.str.strip()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def demo_data(seed=0):
    """Random clusters. Only proves the code runs; never report these numbers."""
    rng = np.random.default_rng(seed)
    sizes = {"BENIGN": 6000, "DoS Hulk": 1200, "PortScan": 1200, "FTP-Patator": 600, "Bot": 500}
    parts = []
    for i, (label, n) in enumerate(sizes.items()):
        x = rng.normal(0, 1, (n, 20))
        if i:
            x[:, (i * 3) % 20:(i * 3) % 20 + 3] += 4
        part = pd.DataFrame(x, columns=[f"f{j}" for j in range(20)])
        part["Label"] = label
        part["Src IP"] = rng.integers(0, 20, n).astype(str)
        part["Dst IP"] = rng.integers(0, 5, n).astype(str)
        part["Dst Port"] = rng.integers(1, 100, n)
        part["Timestamp"] = (pd.Timestamp("2017-07-03")
                             + pd.to_timedelta(rng.uniform(0, 3600, n), unit="s")).astype(str)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def add_context(df):
    """Recent-behaviour features. Each flow looks only at itself and EARLIER flows.

    IPs, ports and time are used to count, and are never given to the model.
    """
    cols = {c.lower(): c for c in df.columns}
    stamp = df[cols["timestamp"]].astype(str)
    t = pd.to_datetime(stamp, format="ISO8601", errors="coerce")
    if t.isna().mean() > 0.001:
        t = pd.to_datetime(stamp, format="mixed", dayfirst=True, errors="coerce")
    if t.isna().mean() > 0.001:
        raise SystemExit(f"cannot parse timestamps, e.g. {stamp.iloc[0]!r}")
    secs = (t - t.min()).dt.total_seconds().fillna(0).to_numpy()
    src = df[cols.get("src ip", cols.get("source ip"))]
    dst = df[cols.get("dst ip", cols.get("destination ip"))]
    port = df[cols.get("dst port", cols.get("destination port"))]
    keys = {"src": [src], "pair": [src, dst], "service": [src, dst, port]}

    new = {}
    for name, key in keys.items():
        code = pd.DataFrame({i: k.to_numpy() for i, k in enumerate(key)})
        code = code.groupby(list(code.columns), sort=False, dropna=False).ngroup().to_numpy()
        order = np.lexsort((secs, code))
        c, s = code[order], secs[order]
        combined = c * 1e8 + s
        position = np.arange(len(s))
        for window in (10, 60, 600):
            count = np.empty(len(s))
            count[order] = position - np.searchsorted(combined, combined - window) + 1
            new[f"ctx_{name}_count_{window}s"] = count
        gap = pd.Series(s).groupby(c).diff()
        last = gap.groupby(c).rolling(10, min_periods=3)
        mean = last.mean().reset_index(level=0, drop=True).sort_index()
        std = last.std().reset_index(level=0, drop=True).sort_index()
        for feat, value in [("gap", gap.fillna(3600)),
                            ("gap_mean", mean.fillna(3600)),
                            ("gap_variation", (std / (mean + 1e-3)).fillna(10))]:
            out = np.empty(len(s))
            out[order] = value.to_numpy()
            new[f"ctx_{name}_{feat}"] = out
    print(f"added {len(new)} behaviour features")
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def clean(df):
    label_col = next(c for c in df.columns if c.lower() == "label")
    y = df[label_col].map(family)
    X = df.drop(columns=[c for c in df.columns if c == label_col or c.lower() in LEAKY])
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.astype("float32")
    keep = X.notna().all(axis=1) & y.notna()
    X, y = X[keep], y[keep]

    # Drop exact duplicates, and feature vectors that carry two different labels.
    # (behaviour features are ignored here, so runs with/without them use the same rows)
    h = pd.util.hash_pandas_object(X[[c for c in X.columns if not c.startswith("ctx_")]],
                                   index=False)
    conflicting = y.groupby(h).transform("nunique") > 1
    keep = ~h.duplicated() & ~conflicting
    X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    print(f"rows: {len(df):,} -> {len(X):,} after cleaning\n{y.value_counts()}\n")
    return X, y


def split(X, y, unknown, seed):
    """70/15/15. Unknown families appear ONLY in the test set."""
    counts = y.value_counts()
    unknown = set(unknown) | set(counts[counts < MIN_CLASS].index)
    is_unknown = y.isin(unknown).to_numpy()
    idx = np.flatnonzero(~is_unknown)
    train, rest = train_test_split(idx, test_size=0.30, stratify=y.iloc[idx], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=y.iloc[rest], random_state=seed)
    test = np.concatenate([test, np.flatnonzero(is_unknown)])
    return train, val, test, unknown


def select_features(X_train, max_corr=0.98):
    """Remove constant and near-duplicate columns (fitted on training data only)."""
    X_train = X_train.loc[:, X_train.nunique() > 1]
    sample = X_train.sample(min(len(X_train), 100_000), random_state=0)
    corr = sample.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    return [c for c in upper.columns if not (upper[c] > max_corr).any()]


class Scaler:
    """Signed log + standardisation, fitted on benign training flows."""

    def fit(self, x):
        z = np.sign(x) * np.log1p(np.abs(x))
        self.mean = z.mean(axis=0)
        self.std = z.std(axis=0) + 1e-6
        return self

    def transform(self, x):
        z = np.sign(x) * np.log1p(np.abs(x))
        return np.clip((z - self.mean) / self.std, -10, 10).astype("float32")


# ---------------------------------------------------------------- models

def train_lgbm(X_tr, y_tr, X_va, y_va, n_classes, seed):
    freq = np.bincount(y_tr, minlength=n_classes)
    weight = np.sqrt(len(y_tr) / (n_classes * freq))  # softened class balancing
    model = lgb.LGBMClassifier(
        objective="multiclass", n_estimators=1000, learning_rate=0.05,
        num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=-1, verbose=-1)
    model.fit(X_tr, y_tr, sample_weight=weight[y_tr],
              eval_set=[(X_va, y_va)], eval_sample_weight=[weight[y_va]],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model


class AutoEncoder(nn.Module):
    def __init__(self, d, bottleneck=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, bottleneck), nn.ReLU(),
            nn.Linear(bottleneck, 16), nn.ReLU(), nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, d))

    def forward(self, x):
        return self.net(x)


def reconstruction_error(model, x):
    model.eval()
    with torch.no_grad():
        return np.concatenate([
            ((model(b) - b) ** 2).mean(dim=1).numpy()
            for b in torch.from_numpy(x).split(8192)])


def train_autoencoder(benign_tr, benign_va, seed, epochs=60, patience=6, batch=512):
    torch.manual_seed(seed)
    model = AutoEncoder(benign_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    data = torch.from_numpy(benign_tr)
    best, best_state, wait = float("inf"), None, 0
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for ids in torch.randperm(len(data)).split(batch):
            b = data[ids]
            loss = nn.functional.mse_loss(model(b), b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        val = float(reconstruction_error(model, benign_va).mean())
        history.append((epoch + 1, total / len(data), val))
        if val < best - 1e-5:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.history = history
    return model


def lgbm_curve(model, X_tr, y_tr, X_va, y_va, n_classes, points=12, sample=50_000):
    """Log loss on training and validation samples as trees are added."""
    rng = np.random.default_rng(0)
    parts = []
    for X, y in ((X_tr, y_tr), (X_va, y_va)):
        ids = rng.choice(len(y), min(sample, len(y)), replace=False)
        parts.append((X[ids], y[ids]))
    last = model.best_iteration_ or model.n_estimators
    out = []
    for it in np.unique(np.linspace(1, last, points).astype(int)):
        losses = [log_loss(y, model.predict_proba(X, num_iteration=int(it)),
                           labels=np.arange(n_classes)) for X, y in parts]
        out.append((int(it), *losses))
    return out


def ae_scores(model, x, scale, k=5):
    """Mean error, and mean of the k largest errors relative to normal traffic."""
    model.eval()
    mean, top = [], []
    with torch.no_grad():
        for b in torch.from_numpy(x).split(8192):
            e = (model(b) - b) ** 2
            mean.append(e.mean(dim=1).numpy())
            top.append((e / scale).topk(min(k, e.shape[1]), dim=1).values.mean(dim=1).numpy())
    return {"mean": np.concatenate(mean), "topk": np.concatenate(top)}


def feature_error_scale(model, benign_va):
    model.eval()
    with torch.no_grad():
        b = torch.from_numpy(benign_va)
        total = sum(((model(part) - part) ** 2).sum(dim=0) for part in b.split(8192))
    return total / len(b) + 0.01


# ---------------------------------------------------------------- decision layer

def decide(proba, err, benign_id, t_conf, t_ae):
    """Returns 0 = Normal, 1 = Known attack, 2 = Suspicious/Unknown."""
    pred, conf = proba.argmax(axis=1), proba.max(axis=1)
    sure = conf >= t_conf
    out = np.full(len(pred), 2)
    out[sure & (pred == benign_id) & (err <= t_ae)] = 0
    out[sure & (pred != benign_id)] = 1
    return out


# ---------------------------------------------------------------- experiment

def run(X, y, unknown, seed, fpr, verbose=True):
    hidden = "+".join(unknown) or "none"
    train, val, test, unknown = split(X, y, unknown, seed)
    cols = select_features(X.iloc[train])
    classes = sorted(y.iloc[train].unique())
    benign_id = classes.index(BENIGN)
    cid = {c: i for i, c in enumerate(classes)}

    A = X[cols].to_numpy()
    y_tr = y.iloc[train].map(cid).to_numpy()
    y_va = y.iloc[val].map(cid).to_numpy()
    y_te = y.iloc[test].to_numpy()
    is_unk = np.isin(y_te, list(unknown))
    is_benign = y_te == BENIGN

    # Branch A
    gbm = train_lgbm(A[train], y_tr, A[val], y_va, len(classes), seed)
    # Branch B
    benign_tr, benign_va = train[y_tr == benign_id], val[y_va == benign_id]
    scaler = Scaler().fit(A[benign_tr])
    ae = train_autoencoder(scaler.transform(A[benign_tr]), scaler.transform(A[benign_va]), seed)

    # Thresholds come from validation data only (no unknown attacks, no test data).
    p_va = gbm.predict_proba(A[val])
    correct = p_va.argmax(axis=1) == y_va
    t_conf = float(np.quantile(p_va.max(axis=1)[correct], 0.005))
    t_ae = float(np.quantile(reconstruction_error(ae, scaler.transform(A[benign_va])), 1 - fpr))

    start = time.perf_counter()
    p_te = gbm.predict_proba(A[test])
    err = reconstruction_error(ae, scaler.transform(A[test]))
    out = decide(p_te, err, benign_id, t_conf, t_ae)
    us_per_flow = (time.perf_counter() - start) / len(test) * 1e6

    # Ablation: every method, per true family, at several false-alarm budgets.
    xb = scaler.transform(A[benign_va])
    scale = feature_error_scale(ae, xb)
    s_va = ae_scores(ae, xb, scale)
    s_te = ae_scores(ae, scaler.transform(A[test]), scale)
    # LightGBM alone, given the same false-alarm budget: threshold on 1 - P(benign)
    gbm_va = 1 - p_va[y_va == benign_id, benign_id]
    gbm_te = 1 - p_te[:, benign_id]
    pred_attack = p_te.argmax(axis=1) != benign_id

    detail = []

    def record(method, budget, flag):
        item = {"hidden": hidden, "seed": seed, "method": method, "fpr_target": budget,
                "false_alarm": flag[is_benign].mean()}
        for fam in np.unique(y_te[~is_benign]):
            item[f"det_{fam}"] = flag[y_te == fam].mean()
        detail.append(item)

    record("lgbm", 0.0, pred_attack)
    record("lgbm+confidence", 0.0, decide(p_te, np.zeros(len(test)), benign_id, t_conf, 1) != 0)
    def new_rule(score, err, attack, budget):
        """Alert if LightGBM names an attack, OR P(attack) is unusually high,
        OR the reconstruction error is unusually high. Budget is split in half."""
        t_g = np.quantile(gbm_va, 1 - budget / 2)
        t_a = np.quantile(s_va["mean"], 1 - budget / 2)
        return attack | (score > t_g) | (err > t_a)

    for budget in FPRS:
        record("hybrid_new", budget, new_rule(gbm_te, s_te["mean"], pred_attack, budget))
        record("lgbm_score", budget,
               pred_attack | (gbm_te > np.quantile(gbm_va, 1 - budget)))
        for score in ("mean", "topk"):
            t = np.quantile(s_va[score], 1 - budget)
            record(f"ae_{score}", budget, s_te[score] > t)
            record(f"hybrid_{score}", budget,
                   decide(p_te, s_te[score], benign_id, t_conf, t) != 0)

    # Same measures on training, validation and test (known families only).
    y_test_ids = np.array([cid.get(v, -1) for v in y_te])
    rng = np.random.default_rng(seed)
    train_ids = rng.choice(len(train), min(200_000, len(train)), replace=False)
    splits = []
    for name, rows_, truth in [("train", train[train_ids], y_tr[train_ids]),
                               ("validation", val, y_va),
                               ("test", test[~is_unk], y_test_ids[~is_unk])]:
        p_s = gbm.predict_proba(A[rows_])
        err_s = reconstruction_error(ae, scaler.transform(A[rows_]))
        attack_s = p_s.argmax(axis=1) != benign_id
        good = truth == benign_id
        splits.append({
            "hidden": hidden, "seed": seed, "split": name,
            "accuracy": float((p_s.argmax(axis=1) == truth).mean()),
            "macro_f1": f1_score(truth, p_s.argmax(axis=1), labels=range(len(classes)),
                                 average="macro", zero_division=0),
            "log_loss": log_loss(truth, p_s, labels=np.arange(len(classes))),
            "ae_benign_error": float(err_s[good].mean()),
            "false_alarm_old": float((decide(p_s, err_s, benign_id, t_conf, t_ae) != 0)[good].mean()),
            "false_alarm_new": float(new_rule(1 - p_s[:, benign_id], err_s, attack_s, 0.01)[good].mean()),
        })
    curves = []
    if seed == 0:
        for it, a, b in lgbm_curve(gbm, A[train], y_tr, A[val], y_va, len(classes)):
            curves.append({"hidden": hidden, "model": "LightGBM", "step": it,
                           "train": a, "validation": b})
        for epoch, a, b in ae.history:
            curves.append({"hidden": hidden, "model": "Autoencoder", "step": epoch,
                           "train": a, "validation": b})

    pred_names = np.array(classes)[p_te.argmax(axis=1)]
    known = ~is_unk
    flagged = {  # "raised an alert" under each variant (ablation)
        "lgbm": pred_names != BENIGN,
        "lgbm_conf": (pred_names != BENIGN) | (p_te.max(axis=1) < t_conf),
        "ae": err > t_ae,
        "hybrid": out != 0,
    }
    row = {
        "unknown": "+".join(sorted(unknown)) or "none", "seed": seed,
        "known_macro_f1": f1_score(y_te[known], pred_names[known], labels=classes,
                                   average="macro", zero_division=0),
    }
    for name, f in flagged.items():
        row[f"{name}_false_alarm"] = f[is_benign].mean()
        row[f"{name}_known_detect"] = f[known & ~is_benign].mean()
        row[f"{name}_unknown_detect"] = f[is_unk].mean() if is_unk.any() else np.nan
    if is_unk.any():
        mask = is_unk | is_benign
        row["ae_auc_unknown"] = roc_auc_score(is_unk[mask], err[mask])
    row["us_per_flow"] = us_per_flow
    row["lgbm_size_kb"] = len(gbm.booster_.model_to_string().encode()) / 1024
    row["ae_params"] = sum(p.numel() for p in ae.parameters())

    if verbose:
        print(f"features used: {len(cols)} | t_conf={t_conf:.3f} | t_ae={t_ae:.4f}\n")
        print("Branch A on known classes:")
        print(classification_report(y_te[known], pred_names[known], labels=classes,
                                    digits=4, zero_division=0))
        print("Final decision per true class (share of flows):")
        names = np.array(["Normal", "Known attack", "Suspicious"])[out]
        print(pd.crosstab(y_te, names, normalize="index").round(4), "\n")
    return row, detail, splits, curves


def print_splits(s):
    print("\n##### Training vs validation vs test (mean over seeds, no family hidden on purpose)")
    part = s[s["hidden"] == "none"]
    part = s if part.empty else part
    table = part.groupby("split").mean(numeric_only=True).drop(columns="seed")
    print(table.reindex(["train", "validation", "test"]).T.round(5).to_string())


def plot_curves(c, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = c[c["hidden"] == "none"] if (c["hidden"] == "none").any() else c
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name, xlabel, ylabel in [(axes[0], "LightGBM", "trees", "log loss"),
                                     (axes[1], "Autoencoder", "epoch", "reconstruction error")]:
        part = c[c["model"] == name]
        ax.plot(part["step"], part["train"], label="training")
        ax.plot(part["step"], part["validation"], "--", label="validation")
        ax.set(title=name, xlabel=xlabel, ylabel=ylabel, yscale="log")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def print_summary(d):
    """Share of each family raising an alert: when it was hidden, and when it was known."""
    if d["seed"].nunique() > 1:
        spread = {}
        for (method, budget), g in d.groupby(["method", "fpr_target"]):
            item = {"false_alarm": g["false_alarm"].std()}
            for col in [c for c in d.columns if c.startswith("det_")]:
                part = g[g["hidden"] == col[4:]]
                if len(part):
                    item[col[4:]] = part[col].std()
            spread[f"{method} @{budget}"] = item
        print("\n##### Standard deviation across seeds, HIDDEN from training")
        print(pd.DataFrame(spread).T.round(4).to_string())
    d = d.groupby(["hidden", "method", "fpr_target"], as_index=False).mean(numeric_only=True)
    for title, hidden_run in [("HIDDEN from training", True), ("KNOWN in training", False)]:
        table = {}
        for (method, budget), g in d.groupby(["method", "fpr_target"]):
            item = {"false_alarm": g["false_alarm"].mean()}
            for col in [c for c in d.columns if c.startswith("det_")]:
                fam = col[4:]
                part = g[g["hidden"] == (fam if hidden_run else "none")]
                if len(part) and part[col].notna().any():
                    item[fam] = part[col].mean()
            table[f"{method} @{budget}"] = item
        print(f"\n##### Alert rate per family, {title}")
        print(pd.DataFrame(table).T.round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder with CIC-IDS2017 style CSV files")
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--unknown", nargs="*", default=[], help="families hidden from training")
    ap.add_argument("--loao", action="store_true", help="leave one attack family out")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--fpr", type=float, default=0.01, help="autoencoder false-alarm target")
    ap.add_argument("--context", action="store_true",
                    help="add recent-behaviour features (needs IP and timestamp columns)")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()
    if not args.demo and not args.data:
        ap.error("give --data FOLDER or --demo")

    df = demo_data() if args.demo else load_csvs(args.data)
    if args.context:
        df = add_context(df)
    X, y = clean(df)
    missing = set(args.unknown) - set(y)
    if missing:
        ap.error(f"unknown family names {missing}; available: {sorted(set(y))}")

    if args.loao:
        counts = y.value_counts()
        scenarios = [[]] + [[c] for c in counts.index
                            if c != BENIGN and counts[c] >= MIN_CLASS]
    else:
        scenarios = [args.unknown]

    rows, details, splits, curves = [], [], [], []
    stem = os.path.splitext(args.out)[0]
    detail_out = os.path.splitext(args.out)[0] + "_detail.csv"
    for seed in range(args.seeds):
        for unknown in scenarios:
            print(f"===== hidden: {unknown or 'none'} | seed {seed} =====", flush=True)
            row, detail, split_rows, curve_rows = run(X, y, unknown, seed, args.fpr,
                                                      verbose=seed == 0)
            rows.append(row)
            details.extend(detail)
            splits.extend(split_rows)
            curves.extend(curve_rows)
            # written after every run, so results survive disconnects
            pd.DataFrame(rows).to_csv(args.out, index=False)
            pd.DataFrame(details).to_csv(detail_out, index=False)
            pd.DataFrame(splits).to_csv(stem + "_splits.csv", index=False)
            pd.DataFrame(curves).to_csv(stem + "_curves.csv", index=False)
    res = pd.DataFrame(rows)
    print(res.groupby("unknown").mean(numeric_only=True).drop(columns="seed").T.round(4))
    print_summary(pd.DataFrame(details))
    print_splits(pd.DataFrame(splits))
    plot_curves(pd.DataFrame(curves), stem + "_curves.png")
    print(f"\nsaved {args.out} and {detail_out}")


if __name__ == "__main__":
    main()
