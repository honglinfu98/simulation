#!/usr/bin/env python3
"""One table for an event build: which days exist, and how each compares with
the set built without out-of-K events.

    python3 event_build_report.py --pairs btcusdt ethusdt xrpusdt --suffix 45d_e68 \
        --spec 2026-09:26-30 2026-10:1-31 2026-11:1-9 --compare-dir <dir> --out REPORT.txt

Reads <events-root>/<venue>_<pair>_<suffix>/events_<venue>_<pair>_<day>.jsonl.gz
(a day counts as built when this file exists: the worker renames it into place
only when it is complete) and <compare-dir>/<venue>_<pair>_<suffix>/compare_*.json,
written by scripts/build_events_day.sh with COMPARE_SET.  Writes the table to
--out and one row per pair and day to <out stem>_days.tsv.  Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import time

CLASSES = ("LO", "CO", "MO", "IS")


def expected_days(spec):
    days = []
    for entry in spec:
        month, rng = entry.split(":")
        lo, _, hi = rng.partition("-")
        days += [f"{month}-{d:02d}" for d in range(int(lo), int(hi or lo) + 1)]
    return days


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events-root", default="/SAN/medic/TFOW/data/events")
    ap.add_argument("--venue", default="cbse")
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--spec", nargs="+", required=True, help="<YYYY-MM>:<first day>-<last day> entries")
    ap.add_argument("--compare-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    days = expected_days(args.spec)
    lines = [f"Event build report, {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
             f"sets {args.events_root}/{args.venue}_<pair>_{args.suffix}, {len(days)} days {days[0]} .. {days[-1]}",
             "old = the set built without out-of-K events (62-type), new = this build (68-type)", ""]
    head = (f"{'pair':<10}{'days':>5}{'built':>6}{'checked':>8}{'identical':>10}{'arrivals old':>15}{'arrivals new':>15}"
            f"{'ratio':>7}{'added %':>9}{'out-only %':>11}{'old GB':>8}{'new GB':>8}")
    table, classes, problems, day_rows = [head], [], [], []
    for pair in args.pairs:
        name = f"{args.venue}_{pair}_{args.suffix}"
        tot = dict(built=0, checked=0, identical=0, old=0, new=0, added=0, out_only=0, old_b=0, new_b=0, new_b_all=0)
        ev = {c: {"top": 0, "out": 0} for c in CLASSES}
        for day in days:
            f = os.path.join(args.events_root, name, f"events_{args.venue}_{pair}_{day}.jsonl.gz")
            built = os.path.isfile(f) and os.path.getsize(f) > 0
            r = None
            if args.compare_dir:
                j = os.path.join(args.compare_dir, name, f"compare_{args.venue}_{pair}_{day}.json")
                if os.path.isfile(j):
                    try:
                        with open(j) as fh:
                            r = json.load(fh)
                    except ValueError:
                        problems.append(f"{pair} {day}: unreadable comparison file {j}")
            if not built:
                problems.append(f"{pair} {day}: not built")
            else:
                tot["built"] += 1
                tot["new_b_all"] += os.path.getsize(f)
                if args.compare_dir and r is None:
                    problems.append(f"{pair} {day}: built, no comparison")
            if r is not None:
                tot["checked"] += 1
                tot["identical"] += bool(r["identical"])
                if not r["identical"]:
                    d = r.get("difference") or {}
                    problems.append(f"{pair} {day}: DIFFERENT at record {d.get('record')}: {d.get('reason')}")
                if r.get("prefix"):
                    problems.append(f"{pair} {day}: comparison covers the start of the day only")
                tot["old"] += r["old_arrivals"]; tot["new"] += r["new_arrivals"]
                tot["added"] += r["added_arrivals"]; tot["out_only"] += r["out_of_k_only_arrivals"]
                tot["old_b"] += r["old_bytes"]; tot["new_b"] += r["new_bytes"]
                for c in CLASSES:
                    for band in ("top", "out"):
                        ev[c][band] += r["events"][c][band]
            day_rows.append([pair, day, int(built)] + (
                [int(r["identical"]), r["old_arrivals"], r["new_arrivals"], r["added_arrivals"],
                 r["out_of_k_only_arrivals"], f"{r['span_s']:.1f}", r["old_bytes"], r["new_bytes"]]
                + [r["events"][c][band] for c in CLASSES for band in ("top", "out")] if r is not None else []))
        ratio = tot["new"] / tot["old"] if tot["old"] else float("nan")
        pct = lambda x: 100.0 * x / tot["new"] if tot["new"] else float("nan")   # noqa: E731
        table.append(f"{pair:<10}{len(days):>5}{tot['built']:>6}{tot['checked']:>8}{tot['identical']:>10}"
                     f"{tot['old']:>15,}{tot['new']:>15,}{ratio:>7.2f}{pct(tot['added']):>9.1f}{pct(tot['out_only']):>11.1f}"
                     f"{tot['old_b'] / 1e9:>8.2f}{(tot['new_b'] or tot['new_b_all']) / 1e9:>8.2f}")
        classes.append(f"{pair:<10}" + "".join(f"{ev[c][band]:>15,}" for c in CLASSES for band in ("top", "out")))
    lines += table
    lines += ["", "ratio = arrivals new / arrivals old; added % = new arrivals that hold LO/CO beyond level 10 only;",
              "out-only % = new arrivals whose every event is out-of-K (IS deeper than 10 ticks included).",
              "identical = days on which the new file without its LO/CO beyond level 10 is the old file, record for record.",
              "", "Events of the new build by class and band (checked days):",
              f"{'pair':<10}" + "".join(f"{c + ' ' + band:>15}" for c in CLASSES for band in ("top-K", "out-of-K"))]
    lines += classes
    lines += ["", f"Problems: {len(problems)}"] + [f"  {p}" for p in problems]
    lines += ["", "ALL_OK" if not problems else "PROBLEMS"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
        stem = os.path.splitext(args.out)[0]
        cols = ["pair", "day", "built", "identical", "old_arrivals", "new_arrivals", "added_arrivals",
                "out_of_k_only_arrivals", "span_s", "old_bytes", "new_bytes"] + \
               [f"{c}_{band}" for c in CLASSES for band in ("top", "out")]
        with open(stem + "_days.tsv", "w") as f:
            f.write("\t".join(cols) + "\n")
            for row in day_rows:
                f.write("\t".join(str(x) for x in row + [""] * (len(cols) - len(row))) + "\n")


if __name__ == "__main__":
    main()
