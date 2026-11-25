#!/usr/bin/env python3
"""Compare an event file built with out-of-K events against one built without.

    python scripts/compare_event_builds.py OLD.jsonl.gz NEW.jsonl.gz [--prefix] [--json OUT.json]

OLD: a file of the 62-type datasets (constructor without out-of-K events).
NEW: the same venue, symbol and day rebuilt with out_of_k=True.

NEW with its LO/CO beyond level K removed, and the records this empties
dropped, must be OLD record for record and in the same order (timestamp,
events, top-K book).  Both files are read as streams, so a full day needs
little memory.  With --prefix NEW may cover only the start of the day (a
MAXROWS smoke build) and the comparison stops where NEW ends.

Prints arrivals, rates, and the event counts of NEW per class in the top-K and
out-of-K bands; --json also writes them to a file.  Exit status 1 when the two
streams differ.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from collections import Counter

K = 10
CLASSES = ("LO", "CO", "MO", "IS")


def records(path):
    """Records of an event file that hold at least one event, in file order."""
    op = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    with op as f:
        for line in f:
            d = json.loads(line)
            if d["events"]:
                yield d


def key(d, drop_out_of_k):
    evs = sorted((e["event_type"], e["side"], e["level"], e["volume"], e["price"]) for e in d["events"]
                 if not (drop_out_of_k and e["event_type"] in ("LO", "CO") and e["level"] > K))
    ls = d.get("lob_state", {})
    return d["timestamp"], evs, ls.get("bids"), ls.get("asks")


def compare(old_path, new_path, prefix=False):
    """Stream both files and return the statistics; 'identical' is the verdict."""
    old_iter = records(old_path)
    counts = Counter()
    n_new = n_view = n_old = out_only = 0
    t_lo = t_hi = None
    difference = None
    for d in records(new_path):
        n_new += 1
        ts = d["timestamp"]
        t_lo = ts if t_lo is None else min(t_lo, ts)
        t_hi = ts if t_hi is None else max(t_hi, ts)
        top = False
        for e in d["events"]:
            band = "out" if (e["event_type"] != "MO" and e["level"] > K) else "top"
            counts[(e["event_type"], band)] += 1
            top = top or band == "top"
        out_only += not top          # every event of the record is out-of-K
        k = key(d, True)
        if not k[1]:
            continue                 # LO/CO beyond level K only: no record in OLD
        n_view += 1
        if difference is not None:
            continue                 # keep counting NEW; the streams are no longer aligned
        o = next(old_iter, None)
        if o is None:
            difference = {"record": n_view, "reason": "OLD ends before NEW", "new": k[:2], "old": None}
            continue
        n_old += 1
        ko = key(o, False)
        if ko != k:
            what = "timestamp" if ko[0] != k[0] else "events" if ko[1] != k[1] else "top-K book"
            difference = {"record": n_view, "reason": f"{what} differs", "new": k[:2], "old": ko[:2]}
    if not prefix:
        rest = sum(1 for _ in old_iter)
        n_old += rest
        if rest and difference is None:
            difference = {"record": n_view + 1, "reason": f"OLD holds {rest} more records", "new": None, "old": None}
    if n_new == 0:
        difference = {"record": 0, "reason": "NEW holds no record with events", "new": None, "old": None}
    return {
        "old": old_path, "new": new_path, "prefix": bool(prefix),
        "identical": difference is None,
        "difference": difference,
        "span_s": (t_hi - t_lo) / 1e9 if n_new else 0.0, "t_first": t_lo, "t_last": t_hi,
        "old_arrivals": n_old,                   # --prefix: those read up to the end of NEW
        "new_arrivals": n_new,
        "new_arrivals_top_k_view": n_view,       # NEW without its LO/CO beyond level K
        "added_arrivals": n_new - n_view,        # arrivals that hold LO/CO beyond level K only
        "out_of_k_only_arrivals": out_only,      # arrivals whose every event is out-of-K (IS included)
        "events": {c: {"top": counts[(c, "top")], "out": counts[(c, "out")]} for c in CLASSES},
        "old_bytes": os.path.getsize(old_path), "new_bytes": os.path.getsize(new_path),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--prefix", action="store_true",
                    help="NEW covers only the start of the day; stop the comparison where it ends")
    ap.add_argument("--json", default=None, help="also write the statistics to this file")
    args = ap.parse_args()

    r = compare(args.old, args.new, prefix=args.prefix)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        tmp = args.json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(r, f, indent=1)
        os.replace(tmp, args.json)

    span, n_old, n_new = max(r["span_s"], 1e-9), r["old_arrivals"], r["new_arrivals"]
    print(f"span {r['span_s']:.1f} s from {r['t_first']} to {r['t_last']}" + ("  (start of the day only)" if args.prefix else ""))
    print(f"arrivals OLD {n_old} ({n_old / span:.2f}/s)   NEW {n_new} ({n_new / span:.2f}/s)   "
          f"ratio {n_new / max(n_old, 1):.2f}")
    print(f"NEW arrivals that hold LO/CO beyond level {K} only: {r['added_arrivals']} "
          f"({100 * r['added_arrivals'] / max(n_new, 1):.1f}%)")
    print(f"NEW arrivals with out-of-K events only (IS deeper than {K} ticks included): {r['out_of_k_only_arrivals']} "
          f"({100 * r['out_of_k_only_arrivals'] / max(n_new, 1):.1f}%)")
    print("NEW events by class and band:")
    for cls in CLASSES:
        print(f"  {cls}  top-K {r['events'][cls]['top']:>10}   out-of-K {r['events'][cls]['out']:>10}")
    print(f"size OLD {r['old_bytes'] / 1e6:.1f} MB   NEW {r['new_bytes'] / 1e6:.1f} MB")
    print(f"NEW without LO/CO beyond level {K} vs OLD: {r['new_arrivals_top_k_view']} vs {n_old} records")
    if r["identical"]:
        print("IDENTICAL: the top-K stream of NEW is OLD")
    else:
        d = r["difference"]
        print(f"DIFFERENT at record {d['record']}: {d['reason']}")
        print(f"  NEW: {d['new']}")
        print(f"  OLD: {d['old']}")
    sys.exit(0 if r["identical"] else 1)


if __name__ == "__main__":
    main()
