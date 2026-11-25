#!/usr/bin/env python3
"""Check an event file against the raw book records it was built from.

    python3 scripts/verify_event_book.py RAW_BOOK.csv.gz EVENTS.jsonl.gz [--json OUT.json] [--k 10]

The true book T follows the raw records (a snapshot row replaces it, an update
row sets the size at the listed prices).  A second book E starts from each
snapshot and is changed only by the events of the file, applied the way an
exchange applies orders: LO and IS add their volume at their price, CO and MO
remove theirs (within a record the additions first).  At the end of every
timestamp the two books are compared:

  best quotes     the best bid and the best ask are the same
  top-K prices    the K best prices of each side are the same
  top-K sizes     ... and so are the sizes at those prices

The comparison is cumulative: a change the events miss keeps the two books
apart until the next snapshot resets both.  An event file built with
rules="book" (volume_set_mtpp/process/event_construction_chunked.py) agrees at
nearly every timestamp; a file built with the "paper" rules does not, because
those rules leave out the changes that empty a level.

Also checked: the top-K book stored with every record (lob_state) against T,
and that every record carries the timestamp of a raw row.  Rows before the
first snapshot are skipped, as the "book" rules skip them.  The MO events of a
record whose timestamp holds a snapshot are not applied (those trades precede
the snapshot).  Standard library only; read-only.
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import json
import os
import sys
import time

TOL = 1e-9          # a level smaller than this is gone
SIZE_TOL = 1e-6     # sizes within this are equal


class Side:
    __slots__ = ("vol", "px", "is_bid")

    def __init__(self, is_bid):
        self.vol, self.px, self.is_bid = {}, [], is_bid

    def reset(self, d):
        self.vol = dict(d)
        self.px = sorted(d)

    def set(self, p, v):
        """Absolute size (raw record)."""
        old = self.vol.get(p, 0.0)
        if v == 0.0:
            if old > 0.0:
                del self.vol[p]
                del self.px[bisect.bisect_left(self.px, p)]
        else:
            if old == 0.0:
                bisect.insort(self.px, p)
            self.vol[p] = v

    def add(self, p, dv):
        """Signed change (event).  Returns 'absent' when size is removed from a
        level E does not hold, 'emptied' when the change removes the level."""
        old = self.vol.get(p)
        if old is None:
            if dv <= TOL:
                return "absent"
            self.vol[p] = dv
            bisect.insort(self.px, p)
            return None
        new = old + dv
        if new <= TOL:
            del self.vol[p]
            del self.px[bisect.bisect_left(self.px, p)]
            return "emptied"
        self.vol[p] = new
        return None

    def top(self, k):
        return self.px[-1:-k - 1:-1] if self.is_bid else self.px[:k]

    def best(self):
        if not self.px:
            return None
        return self.px[-1] if self.is_bid else self.px[0]

    def rank(self, p):
        """Rank of a price the side holds (1 = best)."""
        if self.is_bid:
            return len(self.px) - bisect.bisect_right(self.px, p) + 1
        return bisect.bisect_left(self.px, p) + 1


def records(path):
    op = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    with op as f:
        for line in f:
            d = json.loads(line)
            if d.get("events"):
                yield d


def verify(book_path, events_path, k=10, max_rows=None):
    T = (Side(True), Side(False))
    E = (Side(True), Side(False))
    rec_iter = records(events_path)
    rec = next(rec_iter, None)
    c = dict(rows=0, rows_before_first_snapshot=0, snapshot_rows=0, timestamps=0,
             records=0, records_before_first_snapshot=0, records_without_raw_timestamp=0,
             agree_best=0, agree_prices=0, agree_sizes=0, lob_state_checked=0, lob_state_differs=0,
             events_on_absent_level=0, mo_at_snapshot_skipped=0,
             MO=0, CO_top=0, CO_out=0, LO_top=0, LO_out=0, IS_top=0, IS_out=0,
             CO_emptying_top=0, CO_emptying_out=0, MO_emptying=0)
    ns = dict(total=0, best=0, prices=0, sizes=0)        # nanoseconds in agreement
    stretches = []
    started = False
    cur_ts = None
    grp_reset = False
    first_row_ts = last_ts = first_snapshot_ts = None
    seg_start = None
    seg_first_div = None
    last_flags = last_cmp_ts = None
    t0 = time.time()

    def finalize():
        """End of the timestamp cur_ts: apply its record to E and compare."""
        nonlocal rec, last_flags, last_cmp_ts, seg_first_div
        while rec is not None and rec["timestamp"] < cur_ts:
            c["records"] += 1
            c["records_without_raw_timestamp"] += 1
            rec = next(rec_iter, None)
        while rec is not None and rec["timestamp"] == cur_ts:
            c["records"] += 1
            # additions first: an order can be added and consumed within one timestamp
            for e in rec["events"]:
                if e["event_type"] in ("LO", "IS"):
                    c[f"{e['event_type']}_{'top' if e['level'] <= k else 'out'}"] += 1
                    E[0 if e["side"] == "b" else 1].add(float(e["price"]), float(e["volume"]))
            for e in rec["events"]:
                cls = e["event_type"]
                if cls in ("LO", "IS"):
                    continue
                s = 0 if e["side"] == "b" else 1
                if cls == "MO":
                    c["MO"] += 1
                    if grp_reset:
                        c["mo_at_snapshot_skipped"] += 1
                        continue
                    res = E[s].add(float(e["price"]), -float(e["volume"]))
                    c["MO_emptying"] += res == "emptied"
                else:
                    band = "top" if e["level"] <= k else "out"
                    c[f"CO_{band}"] += 1
                    res = E[s].add(float(e["price"]), -float(e["volume"]))
                    if res == "emptied":
                        c[f"CO_emptying_{band}"] += 1
                c["events_on_absent_level"] += res == "absent"
            # the top-K book the constructor stored with the record
            ls = rec.get("lob_state")
            if ls is not None and "bids" in ls:
                c["lob_state_checked"] += 1
                want_b = [[p, round(T[0].vol[p], 8)] for p in T[0].top(k)]
                want_a = [[p, round(T[1].vol[p], 8)] for p in T[1].top(k)]
                if ls["bids"] != want_b or ls["asks"] != want_a:
                    c["lob_state_differs"] += 1
            rec = next(rec_iter, None)
        # compare
        if last_flags is not None:
            d = cur_ts - last_cmp_ts
            ns["total"] += d
            ns["best"] += d * last_flags[0]
            ns["prices"] += d * last_flags[1]
            ns["sizes"] += d * last_flags[2]
        tb, ta = T
        eb, ea = E
        tpb, tpa = tb.top(k), ta.top(k)
        best = eb.best() == tb.best() and ea.best() == ta.best()
        prices = eb.top(k) == tpb and ea.top(k) == tpa
        sizes = prices and all(abs(eb.vol[p] - tb.vol[p]) <= SIZE_TOL for p in tpb) \
            and all(abs(ea.vol[p] - ta.vol[p]) <= SIZE_TOL for p in tpa)
        c["timestamps"] += 1
        c["agree_best"] += best
        c["agree_prices"] += prices
        c["agree_sizes"] += sizes
        if not sizes and seg_first_div is None:
            seg_first_div = (cur_ts - seg_start) / 1e9
        last_flags, last_cmp_ts = (best, prices, sizes), cur_ts

    def stretch_end():
        tb, ta = T
        band_lo = tb.top(k)[-1] if tb.px else float("-inf")
        band_hi = ta.top(k)[-1] if ta.px else float("inf")
        only_e = only_e_band = missing = differ = 0
        for s in (0, 1):
            e, t = E[s], T[s]
            for p in e.vol:
                if p not in t.vol:
                    only_e += 1
                    only_e_band += band_lo <= p <= band_hi
                elif abs(e.vol[p] - t.vol[p]) > SIZE_TOL:
                    differ += 1
            missing += sum(1 for p in t.vol if p not in e.vol)
        stretches.append(dict(seconds=round((cur_ts - seg_start) / 1e9, 3), levels_true=len(tb.vol) + len(ta.vol),
                              only_in_events_book=only_e, of_which_in_top_k_range=only_e_band,
                              missing_from_events_book=missing, size_differs=differ,
                              first_disagreement_s=seg_first_div))

    op = gzip.open(book_path, "rt") if book_path.endswith(".gz") else open(book_path)
    with op as f:
        f.readline()
        for n, line in enumerate(f):
            if max_rows and n >= max_rows:
                break
            ts_s, kind, asks_s, bids_s = line.rstrip("\n").split(";")
            ts = int(ts_s)
            c["rows"] += 1
            if first_row_ts is None:
                first_row_ts = ts
            last_ts = ts
            if not started:
                if kind != "s":
                    c["rows_before_first_snapshot"] += 1
                    continue
                first_snapshot_ts = ts
                while rec is not None and rec["timestamp"] < ts:
                    c["records"] += 1
                    c["records_before_first_snapshot"] += 1
                    rec = next(rec_iter, None)
            if started and ts != cur_ts:
                finalize()
                cur_ts, grp_reset = ts, False
            asks_u = json.loads(asks_s) if asks_s != "[]" else []
            bids_u = json.loads(bids_s) if bids_s != "[]" else []
            if kind == "s":
                c["snapshot_rows"] += 1
                if started:
                    stretch_end()
                T[0].reset({float(p): float(v) for p, v in bids_u if float(v) > 0})
                T[1].reset({float(p): float(v) for p, v in asks_u if float(v) > 0})
                E[0].reset(T[0].vol)
                E[1].reset(T[1].vol)
                started, cur_ts, grp_reset = True, ts, True
                seg_start, seg_first_div = ts, None
                last_flags = None
            elif kind == "u":
                for s, ups in ((0, bids_u), (1, asks_u)):
                    side = T[s]
                    for p, v in ups:
                        side.set(float(p), float(v))
        if started:
            finalize()
            stretch_end()
    while rec is not None:
        c["records"] += 1
        c["records_without_raw_timestamp"] += 1
        rec = next(rec_iter, None)

    n = max(c["timestamps"], 1)
    tt = max(ns["total"], 1)
    out = dict(
        book=os.path.basename(book_path), events=os.path.basename(events_path), k=k,
        events_bytes=os.path.getsize(events_path), seconds_taken=round(time.time() - t0, 1),
        span_s=None if first_row_ts is None else round((last_ts - first_row_ts) / 1e9, 3),
        first_snapshot_after_s=None if first_snapshot_ts is None else round((first_snapshot_ts - first_row_ts) / 1e9, 3),
        counts=c,
        share_of_timestamps=dict(best=c["agree_best"] / n, prices=c["agree_prices"] / n, sizes=c["agree_sizes"] / n),
        share_of_time=dict(best=ns["best"] / tt, prices=ns["prices"] / tt, sizes=ns["sizes"] / tt),
        stretches=stretches,
    )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("book", help="raw full_order_book_*.csv(.gz)")
    ap.add_argument("events", help="events_*.jsonl(.gz) built from it")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-rows", type=int, default=None, help="raw rows to read (a MAXROWS smoke build)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    r = verify(args.book, args.events, args.k, args.max_rows)
    c, sh, st = r["counts"], r["share_of_timestamps"], r["share_of_time"]
    print(f"VERIFY {r['events']} against {r['book']}  [{r['seconds_taken']} s]")
    print(f"  raw rows {c['rows']} ({c['rows_before_first_snapshot']} before the first snapshot, which comes "
          f"{r['first_snapshot_after_s']} s into the file), snapshots {c['snapshot_rows']}, timestamps compared {c['timestamps']}")
    print(f"  records {c['records']} (before the first snapshot {c['records_before_first_snapshot']}, "
          f"with no raw row at their timestamp {c['records_without_raw_timestamp']})")
    print(f"  events  MO {c['MO']}  CO {c['CO_top']}+{c['CO_out']}  LO {c['LO_top']}+{c['LO_out']}  "
          f"IS {c['IS_top']}+{c['IS_out']}  (top-K + out-of-K); CO that empty their level "
          f"{c['CO_emptying_top']}+{c['CO_emptying_out']}")
    print(f"  events' book equals the true book: best quotes {100 * sh['best']:.4f}%, top-{r['k']} prices "
          f"{100 * sh['prices']:.4f}%, prices and sizes {100 * sh['sizes']:.4f}% of timestamps "
          f"({100 * st['sizes']:.4f}% of the time)")
    print(f"  stored top-{r['k']} book differs from the true one in {c['lob_state_differs']} of {c['lob_state_checked']} records; "
          f"events removing size from an absent level {c['events_on_absent_level']}")
    for s in r["stretches"]:
        print(f"  stretch of {s['seconds']:.0f} s: first disagreement after "
              f"{'never' if s['first_disagreement_s'] is None else format(s['first_disagreement_s'], '.1f') + ' s'}; at its end "
              f"true levels {s['levels_true']}, only in the events' book {s['only_in_events_book']}, "
              f"missing from it {s['missing_from_events_book']}, size differs {s['size_differs']}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        tmp = args.json + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(r, f, indent=1)
        os.replace(tmp, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
