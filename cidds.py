"""Test of the frozen design on CIDDS-001, data that was never used before.

    python cidds.py --data folder [--smoke] [--out cidds.csv]

Same checks, settings, sampling, alarm rule and splits as zaro.py (this file only loads the data and
then calls zaro.main). The models are trained again on CIDDS-001, because its columns differ from
CIC-IDS2017: this tests the METHOD, not the model that was trained on 2017.

Rules written before any CIDDS-001 row or result was seen:
- OpenStack files only. The external-server part holds real internet traffic with unsure labels.
- A weekly file with no attack is not used.
- Label = attackType. "---" is normal. dos is DoS. portScan and pingScan are ONE family (PortScan),
  so that no kind of scan is learned when scans are hidden. bruteForce is BruteForce.
- No duplicate removal: with so few columns many attack flows look the same, and removing them
  would leave very little.
- A flow here has one direction. Its reply (packets, bytes) is the flow with addresses and ports
  swapped that starts nearest in time, at most 1 second away.
- Addresses, ports and time are never model inputs. They are only used to count behaviour.
Do not change anything because of the results.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

import hybrid_ids as h
import improve
import zaro

FAMS = ["DoS", "PortScan", "BruteForce"]
FAMILY = {"---": "BENIGN", "dos": "DoS", "portScan": "PortScan", "pingScan": "PortScan",
          "bruteForce": "BruteForce"}
COLUMNS = ["Date first seen", "Duration", "Proto", "Src IP Addr", "Src Pt", "Dst IP Addr", "Dst Pt",
           "Packets", "Bytes", "Flags", "Tos", "attackType"]
PROTOCOL = {"ICMP": 1, "IGMP": 2, "TCP": 6, "UDP": 17}


def number(text):
    """'  1.5 M' -> 1500000"""
    s = text.str.strip()
    value = pd.to_numeric(s, errors="coerce")
    odd = value.isna() & s.notna()
    if odd.any():
        part = s[odd].str.extract(r"^([0-9.]+)\s*([KMG])$")
        value[odd] = part[0].astype(float) * part[1].map({"K": 1e3, "M": 1e6, "G": 1e9})
    return value.to_numpy(np.float64)


def flag_bits(text):
    """'.AP.SF' or '0x1b' -> six 0/1 columns in the order U A P R S F"""
    local, uniques = pd.factorize(text.str.strip())
    table = np.zeros((len(uniques) + 1, 6), dtype=np.float32)  # last row: missing
    for i, u in enumerate(uniques):
        if u.lower().startswith("0x"):
            v = int(u, 16)
            table[i] = [(v >> b) & 1 for b in (5, 4, 3, 2, 1, 0)]
        else:
            table[i] = [letter in u for letter in "UAPRSF"]
    return table[local]


def encode(text, table):
    """Address text -> the same small number everywhere."""
    local, uniques = pd.factorize(text.str.strip())
    ids = np.array([table.setdefault(u, len(table)) for u in uniques] + [-1], dtype=np.int32)
    return ids[local]


def read_file(path, addresses):
    out = []
    for part in pd.read_csv(path, dtype=str, chunksize=1_000_000, skipinitialspace=True,
                            usecols=lambda c: c.strip() in COLUMNS):
        part.columns = part.columns.str.strip()
        missing = set(COLUMNS) - set(part.columns)
        if missing:
            raise SystemExit(f"{path}: missing columns {missing}")
        kind = part["attackType"].str.strip()
        unknown = set(kind.dropna().unique()) - set(FAMILY)
        if unknown or kind.isna().any():
            raise SystemExit(f"{path}: unexpected attackType values {unknown}")
        piece = pd.DataFrame({
            "t": pd.to_datetime(part["Date first seen"].str.strip(), errors="coerce"),
            "src": encode(part["Src IP Addr"], addresses),
            "dst": encode(part["Dst IP Addr"], addresses),
            "sport": number(part["Src Pt"]).astype(np.float32),
            "dport": number(part["Dst Pt"]).astype(np.float32),
            "proto": part["Proto"].str.strip().map(PROTOCOL).fillna(0).astype(np.int8),
            "duration": number(part["Duration"]),
            "packets": number(part["Packets"]),
            "bytes": number(part["Bytes"]),
            "tos": number(part["Tos"]).astype(np.float32),
            "family": kind.map(FAMILY).astype(pd.CategoricalDtype(["BENIGN"] + FAMS)),
        })
        bits = flag_bits(part["Flags"])
        for i, letter in enumerate("UAPRSF"):
            piece["flag_" + letter] = bits[:, i]
        out.append(piece)
    return pd.concat(out, ignore_index=True)


def replies(df, secs):
    """Packets and bytes of the opposite-direction flow, 0 if there is none within 1 s."""
    n = len(df)
    src, dst = df["src"].to_numpy(np.int64), df["dst"].to_numpy(np.int64)
    pair = pd.factorize(np.concatenate([src * 1_000_000 + dst, dst * 1_000_000 + src]))[0]
    pair = pair.astype(np.int64)
    proto = df["proto"].to_numpy(np.int64)
    icmp = proto == 1  # ICMP "ports" hold type and code, which differ between request and reply
    sport = np.where(icmp, 0, np.nan_to_num(df["sport"].to_numpy())).astype(np.int64)
    dport = np.where(icmp, 0, np.nan_to_num(df["dport"].to_numpy())).astype(np.int64)

    def key(p, a, b):
        return ((p * 65536 + a) * 65536 + b) * 32 + proto

    order = np.argsort(secs, kind="stable")
    left = pd.DataFrame({"secs": secs[order], "key": key(pair[:n], sport, dport)[order]})
    right = pd.DataFrame({"secs": secs[order], "key": key(pair[n:], dport, sport)[order],
                          "packets": df["packets"].to_numpy()[order],
                          "bytes": df["bytes"].to_numpy()[order]})
    found = pd.merge_asof(left, right, on="secs", by="key", direction="nearest", tolerance=1.0)
    out = []
    for column in ("packets", "bytes"):
        value = np.empty(n)
        value[order] = found[column].fillna(0).to_numpy()
        out.append(value)
    print(f"flows with a reply found: {found['packets'].notna().mean():.1%}", flush=True)
    return out


def load(folder):
    smoke = "--smoke" in sys.argv
    files = sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))
    inside = [f for f in files if "external" not in f.lower()
              and ("openstack" in f.lower() or "internal" in os.path.basename(f).lower())]
    if not inside:
        raise SystemExit(f"no OpenStack CSV among {files}")
    addresses, parts = {}, []
    for path in inside:
        part = read_file(path, addresses)
        counts = part["family"].value_counts()
        used = bool(counts.drop("BENIGN").sum())
        print(f"{os.path.basename(path)}: {len(part):,} flows, {counts.to_dict()}"
              f"{'' if used else '  -> no attack, not used'}", flush=True)
        if used:
            parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    del parts
    bad_time = df["t"].isna()
    if bad_time.mean() > 0.001:
        raise SystemExit("cannot read the timestamps")
    df = df[~bad_time].reset_index(drop=True)

    if smoke:  # one stretch of traffic around the first appearance of each family
        keep = np.zeros(len(df), dtype=bool)
        for name in FAMS:
            first = int(np.argmax((df["family"] == name).to_numpy()))
            keep[max(0, first - 50_000):first + 100_000] = True
        df = df[keep].reset_index(drop=True)

    secs = (df["t"] - df["t"].min()).dt.total_seconds().to_numpy()
    reply_packets, reply_bytes = replies(df, secs)

    # ---- the data's own columns (the same inputs for every method)
    orig = pd.DataFrame({
        "Flow Duration": df["duration"] * 1e6,  # microseconds, as in CIC-IDS2017
        "Protocol": df["proto"],
        "Total Fwd Packet": df["packets"],
        "Total Length of Fwd Packet": df["bytes"],
        "Total Bwd packets": reply_packets,
        "Total Length of Bwd Packet": reply_bytes,
        "ToS": df["tos"],
        **{"flag_" + c: df["flag_" + c] for c in "UAPRSF"},
    }).astype("float32")
    orig = orig.replace([np.inf, -np.inf], np.nan).fillna(0)

    # ---- behaviour features, computed by the same functions as before
    base = pd.DataFrame({"Timestamp": df["t"], "Src IP": df["src"], "Dst IP": df["dst"],
                         "Dst Port": df["dport"].fillna(0)})
    fam = df["family"].astype(str).to_numpy().astype(object)
    del df
    flows = pd.concat([base, orig[["Flow Duration", "Total Bwd packets", "Total Length of Fwd Packet",
                                   "Total Length of Bwd Packet"]]], axis=1)
    extra = improve.add_new_features(flows, secs, base["Src IP"], base["Dst IP"], base["Dst Port"])
    extra.columns = ["ctx_" + c for c in extra.columns]
    del flows
    context = h.add_context(base)
    context = context[[c for c in context.columns if c.startswith("ctx_")]]
    behaviour = pd.concat([context, extra], axis=1).astype("float32")
    del context, extra

    order = np.empty(len(base), dtype=np.int64)
    order[np.argsort(secs, kind="stable")] = np.arange(len(base))
    pair = improve.codes(base["Src IP"], base["Dst IP"])
    meta = {"secs": np.floor(secs).astype(np.int64), "order": order, "pair": pair}
    del base

    sample = orig.sample(min(len(orig), 1_000_000), random_state=0)
    print(f"flows used: {len(orig):,}, {len(addresses):,} addresses; share of flows whose own "
          f"columns repeat another flow (sample): {sample.duplicated().mean():.1%}")
    print(pd.Series(fam).value_counts().to_string(), flush=True)

    names = list(orig.columns) + list(behaviour.columns)
    n_orig = orig.shape[1]
    F = orig.to_numpy(np.float64)
    M = np.hstack([orig.to_numpy(np.float32), behaviour.to_numpy(np.float32)])
    del orig, behaviour
    M = np.nan_to_num(M, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    light = pd.DataFrame({"family": fam, "ts": secs})
    return {"light": light, "F": F, "pos": np.arange(len(M)), "M": M, "names": names,
            "n_orig": n_orig, "meta": meta, "fam": fam, "sorted": np.lexsort((order, pair))}


if __name__ == "__main__":
    zaro.FAMS = FAMS
    zaro.PUBLISHED = ""
    zaro.load = load
    zaro.main()
