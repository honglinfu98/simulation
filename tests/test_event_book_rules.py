"""Checks for the "book" rule set of the event constructor (rules="book"):
a change that empties a level is a CO, rows sharing a timestamp are one record,
identical trades are kept, and a trade is attached to the record that shows
its decrease.

Run:  PYTHONPATH=. python3 tests/test_event_book_rules.py     (or pytest tests/test_event_book_rules.py)

The constructor is checked (a) on hand-built records with the expected events
written out, (b) on randomized books against an independent re-statement of
the rules that copies and sorts the full book at every timestamp, and (c) by
replaying its events onto the book (scripts/verify_event_book.py): the events
must reproduce the raw book.
"""
from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path

from volume_set_mtpp.process import event_construction_chunked as ecc

REPO = Path(__file__).resolve().parent.parent
K = 10
TICK = 0.01
WAIT_MS = 10.0

_spec = importlib.util.spec_from_file_location("verify_event_book", REPO / "scripts" / "verify_event_book.py")
veb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(veb)


def px(t: int) -> float:
    return float(f"{t / 100:.2f}")


def write_raw(tmp, name, records, trades):
    """records: (ts_ns, 's' | 'u', asks, bids); trades: (stamp_ms, price, amount, sell)."""
    ob = os.path.join(tmp, f"{name}_book.csv")
    tr = os.path.join(tmp, f"{name}_trades.csv")
    with open(ob, "w") as f:
        f.write("timestamp;type;asks;bids\n")
        for ts, kind, asks, bids in records:
            f.write(f"{ts};{kind};{json.dumps(asks)};{json.dumps(bids)}\n")
    with open(tr, "w") as f:
        f.write("date,price,amount,sell\n")
        for ms, price, amount, sell in trades:
            f.write(f"{ms},{price},{amount},{str(bool(sell)).lower()}\n")
    return ob, tr


def read_rows(path):
    """[(timestamp, sorted [(type, side, level, volume, price)], bids, asks)]"""
    rows = []
    op = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    with op as f:
        for line in f:
            d = json.loads(line)
            evs = sorted((e["event_type"], e["side"], e["level"], round(e["volume"], 9), e["price"]) for e in d["events"])
            assert d["event_count"] == len(evs) and all(e["timestamp"] == d["timestamp"] for e in d["events"])
            rows.append((d["timestamp"], evs, d["lob_state"]["bids"], d["lob_state"]["asks"]))
    return rows


def build(ob, tr, out, **kw):
    kw.setdefault("rules", "book")
    with contextlib.redirect_stdout(io.StringIO()):
        stats = ecc.process_data_files_chunked(orderbook_file=ob, trades_file=tr, k_levels=K, chunksize=193,
                                               tick_size=TICK, output_file=out, jsonl_format=True, **kw)
    return read_rows(out), stats


# ---------------------------------------------------------------------------
# The rules, re-stated: the full book is copied and sorted at every timestamp
# ---------------------------------------------------------------------------

def reference_book_rows(records, trades, out_of_k=True, wait_ms=WAIT_MS):
    prints = sorted(((ms * 1_000_000, float(p), float(a), bool(sell)) for ms, p, a, sell in trades),
                    key=lambda t: t[0])
    wait = int(round(wait_ms * 1_000_000))
    book = {"b": {}, "a": {}}
    started = False
    ti, pending, carry, rows = 0, [], [], []
    i, n = 0, len(records)
    while i < n:
        ts = records[i][0]
        j = i
        while j < n and records[j][0] == ts:
            j += 1
        group, i = records[i:j], j
        if not started:
            first = next((q for q, r in enumerate(group) if r[1] == "s"), None)
            if first is None:
                continue
            group, started = group[first:], True
            while ti < len(prints) and prints[ti][0] <= ts:
                ti += 1
        before = {s: dict(book[s]) for s in "ba"}
        fall, touched = defaultdict(float), {"b": set(), "a": set()}   # decreases the rows show, per price
        reset = False
        for _, kind, asks_u, bids_u in group:
            if kind == "s":
                book = {"b": {float(p): float(v) for p, v in bids_u if float(v) > 0},
                        "a": {float(p): float(v) for p, v in asks_u if float(v) > 0}}
                before = {s: dict(book[s]) for s in "ba"}
                fall, touched = defaultdict(float), {"b": set(), "a": set()}
                reset = True
            else:
                for s, ups in (("b", bids_u), ("a", asks_u)):
                    for p, v in ups:
                        p, v = float(p), float(v)
                        was = book[s].get(p, 0.0)
                        if v < was:
                            fall[(s, p)] += was - v
                        touched[s].add(p)
                        if v == 0.0:
                            book[s].pop(p, None)
                        else:
                            book[s][p] = v
        last = i >= n
        while ti < len(prints) and prints[ti][0] <= ts:
            pending.append(prints[ti])
            ti += 1
        evs, used, keep = [], defaultdict(float), []     # used: trade volume netted here, never above the fall
        still = []
        for s, price, rest, stamp in carry:              # what is left of written trades larger than their decrease
            if reset or ts - stamp > wait:
                continue
            room = fall[(s, price)] - used[(s, price)]
            if room > 1e-12:
                take = min(rest, room)
                used[(s, price)] += take
                rest -= take
            if rest > 1e-12:
                still.append((s, price, rest, stamp))
        carry = still
        for stamp, price, amount, sell in pending:
            s = "b" if sell else "a"
            room = fall[(s, price)] - used[(s, price)]
            if room > 1e-12:
                take = min(amount, room)
                used[(s, price)] += take
                if amount - take > 1e-12:
                    carry.append((s, price, amount - take, stamp))
            elif not (reset or last or ts - stamp > wait):
                keep.append((stamp, price, amount, sell))
                continue
            evs.append(("MO", s, 1, amount, price))
        pending = keep
        best_bid = max(before["b"]) if before["b"] else None
        best_ask = min(before["a"]) if before["a"] else None
        for s in "ba":
            rank_before = {p: r + 1 for r, p in enumerate(sorted(before[s], reverse=(s == "b")))}
            rank_now = {p: r + 1 for r, p in enumerate(sorted(book[s], reverse=(s == "b")))}
            for p in sorted(touched[s]):
                old, new = before[s].get(p, 0.0), book[s].get(p, 0.0)
                change = (new - old) + used[(s, p)]      # what the trades netted here do not explain
                if abs(change) <= 1e-12:
                    continue
                if new > 0.0:
                    level = rank_now[p]
                elif old > 0.0:
                    level = rank_before[p]
                else:                                   # absent before and after: where it would have ranked
                    level = 1 + sum(1 for q in before[s] if (q > p if s == "b" else q < p))
                if level > K:
                    if not out_of_k:
                        continue
                    level = K + 1
                if change < 0:
                    evs.append(("CO", s, level, -change, p))
                elif level <= K and best_bid is not None and best_ask is not None and best_bid < p < best_ask:
                    ticks = (p - best_bid) / TICK if s == "b" else (best_ask - p) / TICK
                    evs.append(("IS", s, max(1, int(round(ticks))), change, p))
                else:
                    evs.append(("LO", s, level, change, p))
        if evs:
            top_b = [[p, round(book["b"][p], 8)] for p in sorted(book["b"], reverse=True)[:K]]
            top_a = [[p, round(book["a"][p], 8)] for p in sorted(book["a"])[:K]]
            rows.append((ts, sorted((c, s, l, round(v, 9), p) for c, s, l, v, p in evs), top_b, top_a))
    return rows


def top_k_view(rows):
    """Drop LO/CO beyond level K and the records left without events."""
    out = []
    for ts, evs, b, a in rows:
        kept = [e for e in evs if not (e[0] in ("LO", "CO") and e[2] > K)]
        if kept:
            out.append((ts, kept, b, a))
    return out


# ---------------------------------------------------------------------------
# Randomized raw data
# ---------------------------------------------------------------------------

def make_raw(seed, n_rows=3000, depth=30, clean=False):
    """A random book process in the raw formats.  Row times have microsecond
    resolution and trade stamps are truncated to the millisecond, so rows can
    fall between a print's stamp and the row that shows its fill.  clean=True
    places every fill in the first row at or after its stamp and adds no print
    without a fill; the events then reproduce the book exactly."""
    rng = random.Random(seed)

    def vol():
        return float(f"{rng.uniform(0.05, 9.0):.4f}")

    bid = {t: vol() for t in range(10000 - depth + 1, 10001)}
    ask = {t: vol() for t in range(10012, 10012 + depth)}
    t_us = 1_700_000_000_000_000 + seed * 86_400_000_000

    def snapshot():
        return (t_us * 1000, "s", [[px(t), v] for t, v in sorted(ask.items())],
                [[px(t), v] for t, v in sorted(bid.items(), reverse=True)])

    records, trades = [], []
    for j in range(3):                                   # rows before the first snapshot are not used
        records.append(((t_us - 900 + 300 * j) * 1000, "u", [], [[px(9990 + j), 1.5]]))
    records.append(snapshot())

    def refill(upd):                                     # keep both sides deeper than K
        for book, sgn, s in ((bid, -1, "b"), (ask, +1, "a")):
            while len(book) < K + 14:
                edge = min(book) if sgn < 0 else max(book)
                t = edge + sgn * rng.randint(1, 3)
                book[t] = vol()
                upd[s][t] = book[t]

    def emit(upd):
        records.append((t_us * 1000, "u", [[px(t), v] for t, v in upd["a"].items()],
                        [[px(t), v] for t, v in upd["b"].items()]))

    for _ in range(n_rows):
        if rng.random() >= 0.06:                         # else: same timestamp as the previous row
            t_us += rng.choice([rng.randint(20, 400), rng.randint(400, 3000), rng.randint(3000, 200000)])
        if rng.random() < 0.004:                         # feed restart: the book moved while unseen
            for book, sgn in ((bid, -1), (ask, +1)):
                for t in list(book):
                    if rng.random() < 0.1 and len(book) > K + 14:
                        del book[t]
                edge = min(book) if sgn < 0 else max(book)
                for j in range(1, 4):
                    book[edge + sgn * j] = vol()
            t_us += rng.randint(1000, 3000000)
            records.append(snapshot())
            continue
        upd = {"b": {}, "a": {}}
        side = rng.choice("ba")
        book, sgn = (bid, -1) if side == "b" else (ask, +1)
        ranked = sorted(book, reverse=(side == "b"))
        best_bid, best_ask = max(bid), min(ask)
        spread = best_ask - best_bid
        op = rng.random()

        def put(t, new):
            if new <= 0.0:
                if t in book:
                    del book[t]
                    upd[side][t] = 0.0
            else:
                book[t] = new
                upd[side][t] = new

        if op < 0.12:                                    # part of a top-K level cancelled
            t = rng.choice(ranked[:K])
            put(t, float(f"{book[t] * rng.choice([0.3, 0.5, 0.8]):.4f}"))
        elif op < 0.26:                                  # a whole top-K level cancelled
            put(rng.choice(ranked[:K]), 0.0)
        elif op < 0.36:                                  # a level beyond K changes or goes
            t = rng.choice(ranked[K:])
            put(t, rng.choice([0.0, 0.0, float(f"{book[t] * 0.5:.4f}"), float(f"{book[t] + vol():.4f}")]))
        elif op < 0.46:                                  # size added at an existing top-K level
            t = rng.choice(ranked[:K])
            put(t, float(f"{book[t] + vol():.4f}"))
        elif op < 0.56:                                  # new price in a gap or behind the book
            gaps = [p for p in range(min(ranked), max(ranked)) if p not in book]
            t = rng.choice(gaps) if gaps and rng.random() < 0.7 else ranked[-1] + sgn * rng.randint(1, 4)
            put(t, vol())
        elif op < 0.70 and spread > 1:                   # inside the spread
            jmp = rng.randint(1, min(spread - 1, 15))
            put(best_bid + jmp if side == "b" else best_ask - jmp, vol())
        elif op < 0.76:                                  # requote: best removed, a worse price raised
            put(ranked[0], 0.0)
            put(ranked[1] + sgn * 0 if rng.random() < 0.5 else ranked[0] + sgn * 1, vol() + 9.5)
        elif op < 0.80:                                  # several best levels pulled at once
            for t in ranked[:rng.randint(2, 13)]:
                put(t, 0.0)
        elif op < 0.84:                                  # two rows, one timestamp: add a level, remove it
            t = ranked[0] - sgn * 1 if spread > 2 else ranked[-1] + sgn * 2
            put(t, vol())
            refill(upd)
            emit(upd)
            upd = {"b": {}, "a": {}}
            put(t, 0.0)
        elif op < 0.88:                                  # two rows, one timestamp: cancel part, then the rest
            t = rng.choice(ranked[:K + 4])
            put(t, float(f"{book[t] * 0.6:.4f}"))
            emit(upd)
            upd = {"b": {}, "a": {}}
            put(t, 0.0)
        else:                                            # fills at the touch, printed with a ms stamp
            if clean:                                    # the fill row is the first row of its millisecond
                t_us = (t_us // 1000 + 1) * 1000 + rng.randint(0, 900)
            t = ranked[0]
            kind = rng.random()
            parts = 2 if kind < 0.25 else 1              # two equal fills -> two identical prints
            amount = float(f"{book[t] * rng.choice([0.2, 0.4, 0.5] if parts == 2 else [0.3, 0.6, 1.0]):.4f}")
            if amount > 0:
                extra = rng.choice([0.0, 0.0, 0.0, 0.01])        # a cancel at the same price in the same row
                for _ in range(parts):
                    trades.append((t_us // 1000, px(t), amount, side == "b"))
                left = float(f"{book[t] - parts * amount - extra:.4f}")
                put(t, left if left > 1e-9 else 0.0)
                if kind > 0.9 and len(ranked) > 1 and t not in book:      # the order walks to the next level
                    t2 = ranked[1]
                    a2 = float(f"{book[t2] * 0.5:.4f}")
                    if a2 > 0:
                        trades.append((t_us // 1000, px(t2), a2, side == "b"))
                        put(t2, float(f"{book[t2] - a2:.4f}"))
            if not clean and rng.random() < 0.03:        # a print with no fill in the book
                trades.append((t_us // 1000, px(ranked[-1] + sgn * 50), 0.1234, side == "b"))
        refill(upd)
        emit(upd)
    return records, sorted(trades, key=lambda r: r[0])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_hand_built_records():
    """One record per rule, on a book of 25 levels per side with a 30-tick
    spread: bids 100.00 .. 99.76, asks 100.30 .. 100.54, every size 1.0."""
    bids = [[px(10000 - i), 1.0] for i in range(25)]
    asks = [[px(10030 + i), 1.0] for i in range(25)]
    t0 = 1_700_000_000_000                                   # ms
    us = lambda ms, micro=0: ((t0 + ms) * 1000 + micro) * 1000   # noqa: E731   ns
    records = [
        (us(-2), "u", [], [[99.50, 5.0]]),                   # before the first snapshot -> nothing
        (us(-1), "u", [[100.31, 0]], []),                    #   "
        (us(0), "s", asks, bids),
        (us(100), "u", [], [[99.98, 0.4]]),                  # part of rank 3 cancelled      -> CO b 3, 0.6
        (us(200), "u", [], [[99.98, 0]]),                    # the rest goes                 -> CO b 3, 0.4
        (us(300), "u", [], [[100.00, 0]]),                   # the whole best bid cancelled  -> CO b 1, 1.0
        (us(400), "u", [], [[99.76, 0]]),                    # rank 23 emptied               -> CO b 11, 1.0
        (us(500), "u", [], [[99.95, 0.3]]),                  # one timestamp, two rows:
        (us(500), "u", [], [[99.95, 0]]),                    #   0.7 then 0.3 cancelled      -> CO b 4, 1.0
        (us(600), "u", [[100.20, 2.0]], []),                 # one timestamp: a level is added
        (us(600), "u", [[100.20, 0]], []),                   #   and removed                 -> nothing
        (us(700), "u", [], [[99.99, 0], [99.97, 2.5]]),      # requote in one row            -> CO b 1, LO b 1
        (us(800, 200), "u", [], [[99.80, 3.0]]),             # unrelated row after the print -> LO b 11, 2.0
        (us(800, 500), "u", [[100.30, 0.4]], []),            # the fill of the print at 800  -> MO a 0.6
        (us(900, 300), "u", [[100.30, 0]], []),              # a fill empties the level      -> MO a 0.4
        (us(1000, 100), "u", [[100.31, 0.2]], []),           # two equal fills in one row    -> MO a 0.4 twice
        (us(1100, 100), "u", [[100.31, 0.1]], []),           # 0.07 traded, 0.03 cancelled   -> MO a 0.07, CO a 1 0.03
        (us(1205), "u", [], [[99.70, 1.0]]),                 # 5 ms after a print without a fill -> LO b 11 only
        (us(1215), "u", [], [[99.69, 1.0]]),                 # 15 ms after it                -> LO b 11 and the MO
        (us(1300, 10), "u", [[100.31, 0]], []),              # a cancel empties the best ask -> CO a 1, 0.1
        (us(1400), "u", [[100.25, 1.0]], [[100.10, 1.0]]),   # inside the spread, both sides -> IS a 7, IS b 13
        (us(1500), "s", asks, bids),                         # snapshot; a print waits       -> MO b only
        (us(1500), "u", [], [[100.00, 0.5]]),                # same timestamp, after it      -> CO b 1, 0.5
        (us(1600, 100), "u", [[100.30, 0.4]], []),           # one timestamp: a fill of 0.6
        (us(1600, 100), "u", [[100.30, 1.4]], []),           #   and 1.0 added at that price -> MO a 0.6, LO a 1 1.0
        (us(1700, 100), "u", [], [[100.10, 2.0]]),           # one timestamp: a bid inside the spread
        (us(1700, 100), "u", [], [[100.10, 0]]),             #   is consumed at once         -> IS b 10 2.0, MO b 2.0
        (us(1800, 200), "u", [[100.30, 1.0]], []),           # a cancel of 0.4 lands between the stamp of a
        (us(1800, 600), "u", [[100.30, 0.3]], []),           #   print and its fill of 0.7: the print goes to the
    ]                                                        #   first decrease           -> MO a 0.7, then CO a 1 0.4
    trades = [
        (t0 + 800, 100.30, 0.6, False),
        (t0 + 900, 100.30, 0.4, False),
        (t0 + 1000, 100.31, 0.4, False), (t0 + 1000, 100.31, 0.4, False),
        (t0 + 1100, 100.31, 0.07, False),
        (t0 + 1200, 150.00, 0.25, False),                    # no fill anywhere
        (t0 + 1499, 99.96, 0.2, True),                       # no fill before the snapshot
        (t0 + 1600, 100.30, 0.6, False),
        (t0 + 1700, 100.10, 2.0, True),
        (t0 + 1800, 100.30, 0.7, False),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        ob, tr = write_raw(tmp, "hand", records, trades)
        new, stats = build(ob, tr, os.path.join(tmp, "new.jsonl"))
        top, _ = build(ob, tr, os.path.join(tmp, "top.jsonl"), out_of_k=False)
        check = veb.verify(ob, os.path.join(tmp, "new.jsonl"))
    got = {ts: evs for ts, evs, _, _ in new}
    want = {
        us(100): [("CO", "b", 3, 0.6, 99.98)],
        us(200): [("CO", "b", 3, 0.4, 99.98)],
        us(300): [("CO", "b", 1, 1.0, 100.0)],
        us(400): [("CO", "b", 11, 1.0, 99.76)],
        us(500): [("CO", "b", 4, 1.0, 99.95)],
        us(700): [("CO", "b", 1, 1.0, 99.99), ("LO", "b", 1, 1.5, 99.97)],
        us(800, 200): [("LO", "b", 11, 2.0, 99.8)],
        us(800, 500): [("MO", "a", 1, 0.6, 100.3)],
        us(900, 300): [("MO", "a", 1, 0.4, 100.3)],
        us(1000, 100): [("MO", "a", 1, 0.4, 100.31), ("MO", "a", 1, 0.4, 100.31)],
        us(1100, 100): [("CO", "a", 1, 0.03, 100.31), ("MO", "a", 1, 0.07, 100.31)],
        us(1205): [("LO", "b", 11, 1.0, 99.7)],
        us(1215): [("LO", "b", 11, 1.0, 99.69), ("MO", "a", 1, 0.25, 150.0)],
        us(1300, 10): [("CO", "a", 1, 0.1, 100.31)],
        us(1400): [("IS", "a", 7, 1.0, 100.25), ("IS", "b", 13, 1.0, 100.1)],
        us(1500): [("CO", "b", 1, 0.5, 100.0), ("MO", "b", 1, 0.2, 99.96)],
        us(1600, 100): [("LO", "a", 1, 1.0, 100.3), ("MO", "a", 1, 0.6, 100.3)],
        us(1700, 100): [("IS", "b", 10, 2.0, 100.1), ("MO", "b", 1, 2.0, 100.1)],
        us(1800, 200): [("MO", "a", 1, 0.7, 100.3)],
        us(1800, 600): [("CO", "a", 1, 0.4, 100.3)],
    }
    assert sorted(got) == sorted(want), (sorted(set(got) ^ set(want)))
    for ts in want:
        assert got[ts] == want[ts], (ts, got[ts], want[ts])
    assert new == reference_book_rows(records, trades)
    # without out-of-K events: the same records less the LO/CO beyond level K
    assert top == top_k_view(new) == reference_book_rows(records, trades, out_of_k=False)
    assert stats["rows_before_first_snapshot"] == 2 and stats["rows_merged"] == 5 and stats["snapshot_rows"] == 2
    assert stats["trades"] == 10 and stats["trades_attached"] == 8 and stats["trades_unattached"] == 1
    assert stats["trades_at_snapshot"] == 1 and stats["trades_identical"] == 1
    assert stats["CO_emptied_top"] == 5 and stats["CO_emptied_out"] == 1 and stats["MO"] == 10
    assert stats["trades_exceeding_decrease"] == 1 and stats["trades_netted_later"] == 1
    # the events give the book at every timestamp but one: between the cancel and
    # the fill at 1800 ms the print has taken 0.7 where the book has lost 0.4
    assert check["counts"]["agree_prices"] == check["counts"]["timestamps"]
    assert check["counts"]["agree_sizes"] == check["counts"]["timestamps"] - 1
    # the stored top-K book is the true one in every record
    c = check["counts"]
    assert c["lob_state_differs"] == 0 and c["records_without_raw_timestamp"] == 0 and c["records"] == len(new)
    assert c["records_before_first_snapshot"] == 0


def test_events_reproduce_the_book():
    """Clean data (every print has its fill in the first row at or after its
    stamp): the events, applied to the book, give the raw book at every
    timestamp, sizes included, and at the end of every stretch between
    snapshots the two full-depth books are the same."""
    seen = defaultdict(int)
    with tempfile.TemporaryDirectory() as tmp:
        for seed in (21, 22, 23):
            records, trades = make_raw(seed, n_rows=3000, clean=True)
            ob, tr = write_raw(tmp, f"c{seed}", records, trades)
            out = os.path.join(tmp, f"c{seed}.jsonl.gz")
            new, stats = build(ob, tr, out)
            assert new == reference_book_rows(records, trades), seed
            r = veb.verify(ob, out)
            c = r["counts"]
            assert c["timestamps"] > 2000 and c["agree_sizes"] == c["agree_prices"] == c["agree_best"] == c["timestamps"], (seed, c)
            assert c["lob_state_differs"] == 0 and c["events_on_absent_level"] == 0, (seed, c)
            assert c["records_without_raw_timestamp"] == 0 and c["records_before_first_snapshot"] == 0
            assert len(r["stretches"]) == stats["snapshot_rows"]
            for s in r["stretches"]:
                assert s["only_in_events_book"] == s["missing_from_events_book"] == s["size_differs"] == 0, (seed, s)
                assert s["first_disagreement_s"] is None
            assert stats["trades_unattached"] == 0 and stats["trades_attached"] + stats["trades_at_snapshot"] == stats["trades"]
            assert stats["records"] == len(new) and stats["rows_before_first_snapshot"] == 3
            for key in ("MO", "CO_top", "CO_out", "LO_top", "LO_out", "IS_top", "IS_out", "CO_emptied_top",
                        "CO_emptied_out", "rows_merged", "trades_identical", "snapshot_rows"):
                seen[key] += stats[key]
            # the paper rules on the same data do not reproduce the book
            paper = os.path.join(tmp, f"p{seed}.jsonl.gz")
            build(ob, tr, paper, rules="paper")
            rp = veb.verify(ob, paper)
            assert rp["counts"]["agree_sizes"] < 0.5 * rp["counts"]["timestamps"], seed
    for key, n in seen.items():
        assert n > 20, (key, dict(seen))                   # the random books exercise every branch


def test_constructor_matches_reference_on_messy_data():
    """Prints stamped before unrelated rows, prints without a fill, snapshots
    with trades waiting: the constructor is the re-stated rule set, record for
    record, with and without out-of-K events."""
    with tempfile.TemporaryDirectory() as tmp:
        tot = defaultdict(int)
        for seed in (31, 32, 33, 34):
            records, trades = make_raw(seed, n_rows=3500)
            ob, tr = write_raw(tmp, f"m{seed}", records, trades)
            out = os.path.join(tmp, f"m{seed}.jsonl.gz")
            new, stats = build(ob, tr, out)
            top, _ = build(ob, tr, os.path.join(tmp, f"t{seed}.jsonl"), out_of_k=False)
            assert new == reference_book_rows(records, trades), seed
            assert top == top_k_view(new) == reference_book_rows(records, trades, out_of_k=False), seed
            r = veb.verify(ob, out)
            c = r["counts"]
            assert c["lob_state_differs"] == 0 and c["records_without_raw_timestamp"] == 0, (seed, c)
            # every trade print after the first snapshot is one MO event
            assert c["MO"] == stats["trades"] == stats["trades_attached"] + stats["trades_unattached"] + stats["trades_at_snapshot"]
            for key in ("trades_unattached", "trades_attached", "trades_identical"):
                tot[key] += stats[key]
            # a longer wait attaches no fewer trades; a zero wait writes a print without a fill at once
            _, s0 = build(ob, tr, os.path.join(tmp, f"w{seed}.jsonl"), attach_wait_ms=0.0)
            assert s0["trades_attached"] <= stats["trades_attached"] and s0["MO"] == stats["MO"]
            assert reference_book_rows(records, trades, wait_ms=0.0) == read_rows(os.path.join(tmp, f"w{seed}.jsonl"))
        assert tot["trades_unattached"] > 5 and tot["trades_attached"] > 300 and tot["trades_identical"] > 20, dict(tot)


def test_chunk_size_and_default_rules():
    """The record of a timestamp does not depend on where a chunk ends, and
    the default rule set is "paper"."""
    with tempfile.TemporaryDirectory() as tmp:
        records, trades = make_raw(41, n_rows=1500)
        ob, tr = write_raw(tmp, "k", records, trades)
        outs = []
        for chunk in (1, 7, 193, 100000):
            out = os.path.join(tmp, f"k{chunk}.jsonl")
            with contextlib.redirect_stdout(io.StringIO()):
                ecc.process_data_files_chunked(orderbook_file=ob, trades_file=tr, k_levels=K, chunksize=chunk,
                                               tick_size=TICK, output_file=out, rules="book")
            outs.append(open(out).read())
        assert len(set(outs)) == 1 and outs[0]
        a, b = os.path.join(tmp, "default.jsonl"), os.path.join(tmp, "paper.jsonl")
        with contextlib.redirect_stdout(io.StringIO()):
            ecc.process_data_files_chunked(orderbook_file=ob, trades_file=tr, k_levels=K, tick_size=TICK, output_file=a)
            st = ecc.process_data_files_chunked(orderbook_file=ob, trades_file=tr, k_levels=K, tick_size=TICK,
                                                output_file=b, rules="paper")
        assert open(a).read() == open(b).read() != outs[0] and st == {}
        try:
            ecc.EventConstructor(rules="other")
        except ValueError:
            pass
        else:
            raise AssertionError("an unknown rule set was accepted")


def test_no_snapshot_writes_nothing():
    """A file without a snapshot row has no known book: no record is written."""
    with tempfile.TemporaryDirectory() as tmp:
        records = [((1_700_000_000_000 + 10 * i) * 1_000_000, "u", [[100.5, 1.0 + i]], [[100.0, 2.0 + i]]) for i in range(20)]
        ob, tr = write_raw(tmp, "n", records, [(1_700_000_000_050, 100.5, 0.5, False)])
        new, stats = build(ob, tr, os.path.join(tmp, "n.jsonl"))
        assert new == [] and stats["records"] == 0 and stats["rows_before_first_snapshot"] == 20
        assert stats["snapshot_rows"] == 0 and stats["trades"] == 0


TESTS = [
    test_hand_built_records,
    test_events_reproduce_the_book,
    test_constructor_matches_reference_on_messy_data,
    test_chunk_size_and_default_rules,
    test_no_snapshot_writes_nothing,
]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok  ", t.__name__)
