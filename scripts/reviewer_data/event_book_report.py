#!/usr/bin/env python3
"""One table for an event build with the "book" rule set: which days exist,
what they hold, and whether the events reproduce the raw book.

    python3 event_book_report.py --pairs btcusdt ethusdt solusdt --suffix 45d_book \
        --spec 2026-09:26-30 2026-10:1-31 2026-11:1-9 --check-dir <dir> --out REPORT.txt

Reads, per pair and day,
  <events-root>/<venue>_<pair>_<suffix>/events_<venue>_<pair>_<day>.jsonl.gz
  <check-dir>/<venue>_<pair>_<suffix>/stats_<venue>_<pair>_<day>.json    counters of the constructor
  <check-dir>/<venue>_<pair>_<suffix>/verify_<venue>_<pair>_<day>.json   scripts/verify_event_book.py
(the worker scripts/build_events_day.sh writes all three with RULES=book
VERIFY=1).  --baseline-tsv <REPORT_days.tsv of an earlier build> adds the
arrivals of that build for the same pair and day.  Writes the table to --out
and one row per pair and day to <out stem>_days.tsv.  Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

AGREE_MIN = 0.999      # a day whose events give the true top-K prices at fewer timestamps is listed


def expected_days(spec):
    days = []
    for entry in spec:
        month, rng = entry.split(":")
        lo, _, hi = rng.partition("-")
        days += [f"{month}-{d:02d}" for d in range(int(lo), int(hi or lo) + 1)]
    return days


def load(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except ValueError:
        return "unreadable"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events-root", default="/SAN/medic/TFOW/data/events")
    ap.add_argument("--venue", default="cbse")
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--spec", nargs="+", required=True, help="<YYYY-MM>:<first day>-<last day> entries")
    ap.add_argument("--check-dir", required=True)
    ap.add_argument("--baseline-tsv", default=None, help="REPORT_days.tsv of an earlier build (pair, day, new_arrivals)")
    ap.add_argument("--baseline-name", default="earlier build")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    days = expected_days(args.spec)
    base = {}
    if args.baseline_tsv and os.path.isfile(args.baseline_tsv):
        with open(args.baseline_tsv) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row.get("new_arrivals"):
                    base[(row["pair"], row["day"])] = int(row["new_arrivals"])

    lines = [f"Event build report (rule set \"book\"), {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
             f"sets {args.events_root}/{args.venue}_<pair>_{args.suffix}, {len(days)} days {days[0]} .. {days[-1]}", ""]
    t1 = [f"{'pair':<9}{'days':>5}{'built':>6}{'checked':>8}{'arrivals':>14}{'per s':>8}{'events':>14}{'GB':>7}"
          + (f"{'earlier':>14}{'ratio':>7}" if base else "")]
    t2 = [f"{'pair':<9}{'MO':>10}{'CO top':>13}{'CO out':>13}{'LO top':>13}{'LO out':>13}{'IS top':>12}{'IS out':>11}"
          f"{'CO emptying top':>17}{'out':>12}"]
    t3 = [f"{'pair':<9}{'prints':>10}{'netted':>10}{'no decrease':>12}{'at snapshot':>12}{'identical':>10}"
          f"{'larger':>8}{'rows':>14}{'merged %':>9}{'snapshots':>10}"]
    t4 = [f"{'pair':<9}{'timestamps':>14}{'best quotes %':>15}{'top-K prices %':>16}{'prices+sizes %':>16}"
          f"{'worst day (prices %)':>22}{'stored book differs':>21}"]
    problems, day_rows = [], []
    for pair in args.pairs:
        name = f"{args.venue}_{pair}_{args.suffix}"
        tot = dict(built=0, checked=0, records=0, events=0, bytes=0, span=0.0, base=0, base_records=0,
                   ts=0, best=0, prices=0, sizes=0, lob=0)
        ev = dict(MO=0, CO_top=0, CO_out=0, LO_top=0, LO_out=0, IS_top=0, IS_out=0, CO_emptied_top=0, CO_emptied_out=0)
        tr = dict(trades=0, trades_attached=0, trades_unattached=0, trades_at_snapshot=0, trades_identical=0,
                  trades_exceeding_decrease=0, rows=0, rows_merged=0, snapshot_rows=0)
        worst = (2.0, None)
        for day in days:
            f = os.path.join(args.events_root, name, f"events_{args.venue}_{pair}_{day}.jsonl.gz")
            built = os.path.isfile(f) and os.path.getsize(f) > 0
            st = load(os.path.join(args.check_dir, name, f"stats_{args.venue}_{pair}_{day}.json"))
            vr = load(os.path.join(args.check_dir, name, f"verify_{args.venue}_{pair}_{day}.json"))
            row = [pair, day, int(built)]
            if not built:
                problems.append(f"{pair} {day}: not built")
                day_rows.append(row)
                continue
            tot["built"] += 1
            tot["bytes"] += os.path.getsize(f)
            if st == "unreadable" or vr == "unreadable":
                problems.append(f"{pair} {day}: unreadable stats or verify file")
                st = None if st == "unreadable" else st
                vr = None if vr == "unreadable" else vr
            if st is not None:
                for key in ev:
                    ev[key] += st.get(key, 0)
                for key in tr:
                    tr[key] += st.get(key, 0)
                if st.get("records", 0) == 0:
                    problems.append(f"{pair} {day}: no record written (snapshot rows {st.get('snapshot_rows')})")
                for key, what in (("rows_unparsed", "rows that could not be parsed"),
                                  ("timestamps_backwards", "timestamps going back"),
                                  ("rows_unknown_type", "rows of unknown type"),
                                  ("is_off_grid", "IS prices off the tick grid")):
                    if st.get(key, 0):
                        problems.append(f"{pair} {day}: {st[key]} {what}")
            elif vr is None:
                problems.append(f"{pair} {day}: built, no stats and no verification (a file from an earlier run?)")
            if vr is None:
                problems.append(f"{pair} {day}: built, not verified")
                day_rows.append(row + ([st.get("records"), st.get("events")] if st else []))
                continue
            c, sh = vr["counts"], vr["share_of_timestamps"]
            tot["checked"] += 1
            tot["records"] += c["records"]
            tot["events"] += sum(c[k] for k in ("MO", "CO_top", "CO_out", "LO_top", "LO_out", "IS_top", "IS_out"))
            tot["span"] += vr.get("span_s") or 0.0
            tot["ts"] += c["timestamps"]; tot["best"] += c["agree_best"]
            tot["prices"] += c["agree_prices"]; tot["sizes"] += c["agree_sizes"]
            tot["lob"] += c["lob_state_differs"]
            if (pair, day) in base:
                tot["base"] += base[(pair, day)]; tot["base_records"] += c["records"]
            if sh["prices"] < worst[0]:
                worst = (sh["prices"], day)
            if c["lob_state_differs"]:
                problems.append(f"{pair} {day}: the stored top-K book differs from the raw book in {c['lob_state_differs']} records")
            if c["records_without_raw_timestamp"] or c["records_before_first_snapshot"]:
                problems.append(f"{pair} {day}: {c['records_without_raw_timestamp']} records at no raw timestamp, "
                                f"{c['records_before_first_snapshot']} before the first snapshot")
            if sh["prices"] < AGREE_MIN:
                problems.append(f"{pair} {day}: the events give the true top-K prices at {100 * sh['prices']:.3f}% of timestamps")
            if st is not None and st.get("records") != c["records"]:
                problems.append(f"{pair} {day}: constructor wrote {st.get('records')} records, the file holds {c['records']}")
            fs = vr.get("first_snapshot_after_s")
            if fs is None or fs > 60:
                problems.append(f"{pair} {day}: first snapshot {fs} s into the file (nothing is written before it)")
            day_rows.append(row + [c["records"], tot_events(c), c["MO"], c["CO_top"], c["CO_out"], c["LO_top"], c["LO_out"],
                                   c["IS_top"], c["IS_out"], c["CO_emptying_top"], c["CO_emptying_out"],
                                   c["timestamps"], f"{sh['best']:.6f}", f"{sh['prices']:.6f}", f"{sh['sizes']:.6f}",
                                   c["lob_state_differs"], c["snapshot_rows"], fs, vr.get("span_s"), vr.get("events_bytes"),
                                   (st or {}).get("trades", ""), (st or {}).get("trades_attached", ""),
                                   (st or {}).get("trades_unattached", ""), base.get((pair, day), "")])
        pct = lambda a, b: 100.0 * a / b if b else float("nan")     # noqa: E731
        t1.append(f"{pair:<9}{len(days):>5}{tot['built']:>6}{tot['checked']:>8}{tot['records']:>14,}"
                  f"{(tot['records'] / tot['span'] if tot['span'] else float('nan')):>8.1f}{tot['events']:>14,}"
                  f"{tot['bytes'] / 1e9:>7.2f}"
                  + ((f"{tot['base']:>14,}{(tot['base_records'] / tot['base'] if tot['base'] else float('nan')):>7.2f}")
                     if base else ""))
        t2.append(f"{pair:<9}{ev['MO']:>10,}{ev['CO_top']:>13,}{ev['CO_out']:>13,}{ev['LO_top']:>13,}{ev['LO_out']:>13,}"
                  f"{ev['IS_top']:>12,}{ev['IS_out']:>11,}{ev['CO_emptied_top']:>17,}{ev['CO_emptied_out']:>12,}")
        t3.append(f"{pair:<9}{tr['trades']:>10,}{tr['trades_attached']:>10,}{tr['trades_unattached']:>12,}"
                  f"{tr['trades_at_snapshot']:>12,}{tr['trades_identical']:>10,}{tr['trades_exceeding_decrease']:>8,}"
                  f"{tr['rows']:>14,}{pct(tr['rows_merged'], tr['rows']):>9.2f}{tr['snapshot_rows']:>10,}")
        t4.append(f"{pair:<9}{tot['ts']:>14,}{pct(tot['best'], tot['ts']):>15.4f}{pct(tot['prices'], tot['ts']):>16.4f}"
                  f"{pct(tot['sizes'], tot['ts']):>16.4f}"
                  f"{(f'{worst[1]} {100 * worst[0]:.3f}' if worst[1] else '-'):>22}{tot['lob']:>21,}")
    lines += ["Days and arrivals (an arrival is a record: one timestamp with at least one event)"] + t1
    if base:
        lines += [f"earlier = arrivals of {args.baseline_name} on the same days; ratio = arrivals / earlier."]
    lines += ["", "Events by class and band (top = levels 1-K, out = beyond; from the constructor's counters)"] + t2
    lines += ["CO emptying = CO events that remove the whole level (not an event under the \"paper\" rules).",
              "", "Trades and rows (from the constructor's counters)"] + t3
    lines += ["prints = trade prints after the first snapshot, each one MO event; netted = written in a record whose rows",
              "show a decrease at the trade's price; no decrease = none within the wait, written without netting;",
              "identical = prints equal to an earlier one of their record (dropped under the \"paper\" rules);",
              "larger = prints larger than the decrease of their record; merged % = rows sharing the timestamp of the row before.",
              "", "Replay of the events onto the raw book (scripts/verify_event_book.py)"] + t4
    lines += ["Share of timestamps at which the book built from the events alone, restarted at each snapshot, equals the raw",
              "book: best quotes, the K best prices per side, and those prices with their sizes.  A miss persists until the",
              "next snapshot.  stored book differs = records whose stored top-K book (lob_state) is not the raw one.",
              "", f"Problems: {len(problems)}"] + [f"  {p}" for p in problems]
    lines += ["", "ALL_OK" if not problems else "PROBLEMS"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
        cols = ["pair", "day", "built", "arrivals", "events", "MO", "CO_top", "CO_out", "LO_top", "LO_out", "IS_top",
                "IS_out", "CO_emptying_top", "CO_emptying_out", "timestamps", "share_best", "share_prices", "share_sizes",
                "lob_state_differs", "snapshot_rows", "first_snapshot_after_s", "span_s", "bytes", "prints",
                "prints_netted", "prints_no_decrease", "earlier_arrivals"]
        with open(os.path.splitext(args.out)[0] + "_days.tsv", "w") as f:
            f.write("\t".join(cols) + "\n")
            for row in day_rows:
                f.write("\t".join("" if x is None else str(x) for x in row + [""] * (len(cols) - len(row))) + "\n")


def tot_events(c):
    return sum(c[k] for k in ("MO", "CO_top", "CO_out", "LO_top", "LO_out", "IS_top", "IS_out"))


if __name__ == "__main__":
    main()
