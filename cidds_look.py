"""Look at CIDDS-001 before any model: files, columns, labels, times, addresses.

No model is trained here. Run:  python cidds_look.py folder
"""

import glob
import os
import sys
from collections import Counter

import pandas as pd

root = sys.argv[1]
files = sorted(f for f in glob.glob(os.path.join(root, "**", "*"), recursive=True)
               if os.path.isfile(f))
print("FILES")
for f in files:
    print(f"{os.path.getsize(f):>14,}  {os.path.relpath(f, root)}")


def top(counter, n=8):
    return ", ".join(f"{k}={v:,}" for k, v in counter.most_common(n))


for path in [f for f in files if f.lower().endswith(".csv") and "traffic" in f.lower()]:
    print(f"\n===== {os.path.relpath(path, root)}")
    head = pd.read_csv(path, nrows=4, dtype=str, skipinitialspace=True)
    print("columns:", list(head.columns))
    print(head.T.to_string())
    n, backwards, first, last, previous = 0, 0, None, None, None
    seen = {k: Counter() for k in ("class", "attackType", "Proto")}
    odd_bytes, odd_port, flags, days, src_of, dst_of, ids = Counter(), Counter(), Counter(), Counter(), {}, {}, {}
    addresses = set()
    for part in pd.read_csv(path, dtype=str, chunksize=1_000_000, skipinitialspace=True):
        part.columns = part.columns.str.strip()
        n += len(part)
        for k in seen:
            if k in part:
                seen[k].update(part[k].astype(str).str.strip().value_counts().to_dict())
        t = pd.to_datetime(part["Date first seen"], errors="coerce")
        backwards += int((t.diff().dt.total_seconds() < 0).sum())
        if previous is not None and t.iloc[0] < previous:
            backwards += 1
        previous = t.iloc[-1]
        first = t.min() if first is None else min(first, t.min())
        last = t.max() if last is None else max(last, t.max())
        raw = part["Bytes"].astype(str).str.strip()
        odd_bytes.update(raw[pd.to_numeric(raw, errors="coerce").isna()].str.replace(r"[0-9. ]", "", regex=True).value_counts().to_dict())
        port = part["Dst Pt"].astype(str).str.strip()
        odd_port.update(port[~port.str.fullmatch(r"\d+")].value_counts().head(20).to_dict())
        flags.update(part["Flags"].astype(str).str.strip().value_counts().head(10).to_dict())
        kind = part["attackType"].astype(str).str.strip()
        days.update((kind + " " + t.dt.strftime("%m-%d")).value_counts().to_dict())
        addresses.update(part["Src IP Addr"].astype(str).unique())
        addresses.update(part["Dst IP Addr"].astype(str).unique())
        for k in kind.unique():
            if k != "---":
                rows = kind == k
                src_of.setdefault(k, Counter()).update(part.loc[rows, "Src IP Addr"].value_counts().head(20).to_dict())
                dst_of.setdefault(k, Counter()).update(part.loc[rows, "Dst IP Addr"].value_counts().head(20).to_dict())
                if "attackID" in part:
                    ids.setdefault(k, set()).update(part.loc[rows, "attackID"].astype(str).unique())
    print(f"rows: {n:,} | time {first} to {last} | rows earlier than the row before: {backwards:,}")
    for k, v in seen.items():
        print(f"{k}: {top(v, 12)}")
    print("Bytes with letters:", top(odd_bytes) or "none")
    print("Dst Pt not a whole number:", top(odd_port) or "none")
    print("Flags:", top(flags))
    names = sorted(addresses)
    ordinary = [a for a in names if a.startswith("192.168.")]
    print(f"addresses: {len(names):,} different, {len(ordinary):,} start with 192.168; "
          f"others, e.g. {[a for a in names if not a.startswith('192.168.')][:8]}")
    for k in src_of:
        print(f"{k}: {len(ids.get(k, ())):,} attack ids | from {top(src_of[k], 4)} | to {top(dst_of[k], 4)}")
    print("attackType per day:", ", ".join(f"{k}={v:,}" for k, v in sorted(days.items()) if not k.startswith("---")))
    print(flush=True)

print("DONE")
