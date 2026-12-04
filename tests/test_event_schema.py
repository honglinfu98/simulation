"""Checks for the 68-type event vocabulary: out-of-K events in the constructor,
the loader's vocabularies and caches, and the consumers of type names.

Run:  PYTHONPATH=. python3 tests/test_event_schema.py     (or pytest tests/test_event_schema.py)

The constructor is checked on randomized books against (a) an independent
re-statement of the construction rules that sorts the full book at every
record, and (b) the constructor as committed before the out-of-K types
(commit 5cd534e, read through git; skipped when git or the commit is missing).
"""
from __future__ import annotations

import bisect
import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from volume_set_mtpp.process import event_construction_chunked as ecc
from volume_set_mtpp.training import data_loader as dl

REPO = Path(__file__).resolve().parent.parent
OLD_CONSTRUCTOR_COMMIT = "5cd534e"   # last commit with the 62-type constructor
K = 10
TICK = 0.01
N62 = [f"{c}_{s}_L{l}" for c in ("LO", "CO") for s in "ba" for l in range(1, 11)] + \
      ["MO_b_L1", "MO_a_L1"] + [f"IS_{s}_L{l}" for s in "ba" for l in range(1, 11)]
N68 = N62 + ["LO_b_OUT", "LO_a_OUT", "CO_b_OUT", "CO_a_OUT", "IS_b_OUT", "IS_a_OUT"]


# ---------------------------------------------------------------------------
# Synthetic raw data: a random book process written in the raw file formats
# ---------------------------------------------------------------------------

def _px(t: int) -> float:
    return float(f"{t / 100:.2f}")


def make_raw(seed: int, n_records: int = 1500, depth: int = 30):
    """records: (ts_ns, 's' | 'u', asks [[price, vol], ...], bids [[...]]);
    trades: (date_ms, price, amount, sell).  Prices move on a 0.01 grid."""
    rng = random.Random(seed)

    def vol():
        return float(f"{rng.uniform(0.05, 9.0):.4f}")

    bid = {t: vol() for t in range(10000 - depth + 1, 10001)}
    ask = {t: vol() for t in range(10004, 10004 + depth)}
    ms = 1_700_000_000_000 + seed * 86_400_000
    records = [(ms * 1_000_000, "s", [[_px(t), v] for t, v in sorted(ask.items())],
                [[_px(t), v] for t, v in sorted(bid.items(), reverse=True)])]
    trades = []
    for _ in range(n_records):
        prev_ms = ms
        ms += 0 if rng.random() < 0.03 else rng.randint(1, 150)
        if rng.random() < 0.01:                              # feed restart: full snapshot
            for book, sgn in ((bid, -1), (ask, +1)):
                for t in list(book):
                    if rng.random() < 0.1:
                        del book[t]
                edge = min(book) if sgn < 0 else max(book)
                for j in range(1, 4):
                    book[edge + sgn * j] = vol()
            records.append((ms * 1_000_000, "s", [[_px(t), v] for t, v in sorted(ask.items())],
                            [[_px(t), v] for t, v in sorted(bid.items(), reverse=True)]))
            continue
        upd = {"b": {}, "a": {}}

        def refill():                                        # keep both sides deeper than K
            for book, sgn in ((bid, -1), (ask, +1)):
                while len(book) < K + 16:
                    edge = min(book) if sgn < 0 else max(book)
                    t = edge + sgn * rng.randint(1, 3)
                    book[t] = vol()
                    upd["b" if sgn < 0 else "a"][t] = book[t]

        for _ in range(rng.choice([1, 1, 1, 2, 2, 3, 5])):
            refill()
            side = rng.choice("ba")
            book, sgn = (bid, -1) if side == "b" else (ask, +1)
            ranked = sorted(book, reverse=(side == "b"))
            best_bid, best_ask = max(bid), min(ask)
            spread = best_ask - best_bid
            op = rng.random()
            if op < 0.30 and len(ranked) > K:                # change at a level beyond K
                t = rng.choice(ranked[K:])
                new = rng.choice([0.0, float(f"{book[t] * 0.5:.4f}"), float(f"{book[t] + vol():.4f}")])
            elif op < 0.42:                                  # new price beyond the K-th level
                t = ranked[-1] + sgn * rng.randint(1, 4)
                if len(ranked) > K + 3 and rng.random() < 0.5:
                    gaps = [p for p in range(min(ranked[K], ranked[-1]), max(ranked[K], ranked[-1]))
                            if p not in book]
                    if gaps:
                        t = rng.choice(gaps)
                new = vol()
            elif op < 0.72:                                  # change within the top K
                t = rng.choice(ranked[:K])
                new = rng.choice([0.0, float(f"{book[t] * 0.5:.4f}"), float(f"{book[t] + vol():.4f}")])
            elif op < 0.84 and spread > 1:                   # inside the spread
                j = rng.randint(1, spread - 1)
                t = best_bid + j if side == "b" else best_ask - j
                new = vol()
            elif op < 0.88:                                  # pull several best levels at once
                for t in ranked[:rng.randint(2, 14)]:
                    upd[side][t] = 0.0
                    book.pop(t, None)
                continue
            elif op < 0.92 and len(ranked) > 3:              # new price in a gap of the top K
                lo_t, hi_t = min(ranked[0], ranked[min(K, len(ranked)) - 1]), \
                    max(ranked[0], ranked[min(K, len(ranked)) - 1])
                gaps = [p for p in range(lo_t, hi_t) if p not in book]
                if not gaps:
                    continue
                t, new = rng.choice(gaps), vol()
            else:                                            # trade at the touch
                t = ranked[0]
                amount = float(f"{book[t] * rng.choice([0.3, 0.6, 1.0]):.4f}")
                if amount <= 0:
                    continue
                trades.append((rng.randint(prev_ms + 1, ms) if ms > prev_ms else ms,
                               _px(t), amount, side == "b"))
                if rng.random() < 0.2:                       # the same print twice
                    trades.append(trades[-1])
                new = float(f"{max(book[t] - amount - rng.choice([0.0, 0.0, 0.01]), 0.0):.4f}")
            if new <= 0.0:
                if t in book:
                    del book[t]
                    upd[side][t] = 0.0
            else:
                book[t] = new
                upd[side][t] = new
        refill()
        records.append((ms * 1_000_000, "u", [[_px(t), v] for t, v in upd["a"].items()],
                        [[_px(t), v] for t, v in upd["b"].items()]))
    return records, sorted(trades, key=lambda r: r[0])


def write_raw(tmp: str, name: str, records, trades):
    ob = os.path.join(tmp, f"{name}_book.csv")
    tr = os.path.join(tmp, f"{name}_trades.csv")
    with open(ob, "w") as f:
        f.write("timestamp;type;asks;bids\n")
        for ts, kind, asks, bids in records:
            f.write(f"{ts};{kind};{json.dumps(asks)};{json.dumps(bids)}\n")
    with open(tr, "w") as f:
        f.write("date,price,amount,sell\n")
        for ms, price, amount, sell in trades:
            f.write(f"{ms},{price},{amount},{sell}\n")
    return ob, tr


def run_constructor(module, ob, tr, out, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        module.process_data_files_chunked(orderbook_file=ob, trades_file=tr, k_levels=K, chunksize=257,
                                          tick_size=TICK, output_file=out, jsonl_format=True, **kw)
    return read_rows(out)


def read_rows(path):
    """[(timestamp, sorted [(type, side, level, volume, price)], bids, asks)]"""
    rows = []
    op = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    with op as f:
        for line in f:
            d = json.loads(line)
            evs = sorted((e["event_type"], e["side"], e["level"], e["volume"], e["price"]) for e in d["events"])
            assert d["event_count"] == len(evs) and all(e["timestamp"] == d["timestamp"] for e in d["events"])
            rows.append((d["timestamp"], evs, d["lob_state"]["bids"], d["lob_state"]["asks"]))
    return rows


def reference_rows(records, trades, out_of_k=True):
    """The construction rules, re-stated without the constructor's top-K cache:
    the full book is sorted at every record."""
    by_ns = defaultdict(list)
    for ms, price, amount, sell in trades:
        by_ns[ms * 1_000_000].append((float(price), float(amount), bool(sell)))
    times = sorted(by_ns)
    bids, asks = {}, {}
    prev, first, rows = None, True, []
    for ts, kind, asks_u, bids_u in records:
        deltas = {"b": {}, "a": {}}
        if kind == "u" and not first:
            for side, book, ups in (("b", bids, bids_u), ("a", asks, asks_u)):
                for p, v in ups:
                    p, v = float(p), float(v)
                    old = book.get(p, 0.0)
                    if v == 0.0:
                        book.pop(p, None)
                        if old != 0.0:
                            deltas[side][p] = deltas[side].get(p, 0.0) - old
                    else:
                        book[p] = v
                        if abs(v - old) > 1e-12:
                            deltas[side][p] = deltas[side].get(p, 0.0) + (v - old)
        else:
            bids = {float(p): float(v) for p, v in bids_u if float(v) > 0}
            asks = {float(p): float(v) for p, v in asks_u if float(v) > 0}
            first = False
        state = (ts, max(bids) if bids else None, min(asks) if asks else None)
        if prev is None or prev[0] == ts:
            prev = state
            continue
        evs = set()
        traded = defaultdict(float)
        for t_ns in times[bisect.bisect_right(times, prev[0]):bisect.bisect_right(times, ts)]:
            for price, amount, sell in by_ns[t_ns]:
                side = "b" if sell else "a"
                evs.add(("MO", side, 1, amount, price))
                traded[(price, side)] += amount
        for side, book in (("b", bids), ("a", asks)):
            rank = {p: i + 1 for i, p in enumerate(sorted(book, reverse=(side == "b")))}
            for p, dv in deltas[side].items():
                if p not in book:                 # the change emptied the level: no rank, no event
                    continue
                level = rank[p]
                if level > K:
                    if not out_of_k:
                        continue
                    level = K + 1
                if dv < 0:
                    rest = -dv - traded.get((p, side), 0.0)
                    if rest > 1e-12:
                        evs.add(("CO", side, level, float(rest), p))
                elif level <= K and prev[1] is not None and prev[2] is not None and prev[1] < p < prev[2]:
                    ticks = (p - prev[1]) / TICK if side == "b" else (prev[2] - p) / TICK
                    evs.add(("IS", side, max(1, int(round(ticks))), float(dv), p))
                else:
                    evs.add(("LO", side, level, float(dv), p))
        if evs:
            top_b = [[p, round(bids[p], 8)] for p in sorted(bids, reverse=True)[:K]]
            top_a = [[p, round(asks[p], 8)] for p in sorted(asks)[:K]]
            rows.append((ts, sorted(evs), top_b, top_a))
        prev = state
    return rows


def legacy_view(rows):
    """Drop LO/CO beyond level K and the records left without events."""
    out = []
    for ts, evs, b, a in rows:
        kept = [e for e in evs if not (e[0] in ("LO", "CO") and e[2] > K)]
        if kept:
            out.append((ts, kept, b, a))
    return out


def old_constructor(tmp):
    """The constructor module as committed before the out-of-K types, or None."""
    try:
        src = subprocess.run(
            ["git", "show", f"{OLD_CONSTRUCTOR_COMMIT}:volume_set_mtpp/process/event_construction_chunked.py"],
            cwd=REPO, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    path = os.path.join(tmp, "ecc_old.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("ecc_old", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ecc_old"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_days(tmp, seeds=(1, 2, 3), n_records=1500):
    """Event files of `seeds` days in two directories: new/ (out-of-K events)
    and old/ (out_of_k=False).  Returns (new_dir, old_dir, per-day rows)."""
    new_dir, old_dir = os.path.join(tmp, "new"), os.path.join(tmp, "old")
    days = []
    for s in seeds:
        records, trades = make_raw(s, n_records=n_records)
        ob, tr = write_raw(tmp, f"d{s}", records, trades)
        name = f"events_test_xyzusd_2026-01-{s:02d}.jsonl.gz"
        new = run_constructor(ecc, ob, tr, os.path.join(new_dir, name))
        old = run_constructor(ecc, ob, tr, os.path.join(old_dir, name), out_of_k=False)
        days.append((records, trades, ob, tr, new, old))
    return new_dir, old_dir, days


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------

def test_constructor_hand_built_records():
    """One record per rule, on a book of 25 levels per side with a 30-tick spread."""
    bids = [[_px(10000 - i), 1.0] for i in range(25)]       # 100.00 .. 99.76
    asks = [[_px(10030 + i), 1.0] for i in range(25)]       # 100.30 .. 100.54
    t0 = 1_700_000_000_000
    ns = lambda i: (t0 + 100 * i) * 1_000_000
    records = [
        (ns(0), "s", asks, bids),
        (ns(1), "u", [], [[99.85, 3.0]]),                   # rank 16 bid grows      -> LO b 11
        (ns(2), "u", [], [[99.85, 2.5]]),                   # ... shrinks            -> CO b 11
        (ns(3), "u", [], [[99.85, 0]]),                     # ... is emptied         -> nothing
        (ns(4), "u", [[100.60, 4.0]], []),                  # new ask beyond the book -> LO a 11
        (ns(5), "u", [[100.50, 0.4]], [[99.95, 2.0]]),      # CO a 11 with LO b 6
        (ns(6), "u", [], [[100.15, 1.5]]),                  # 15 ticks inside        -> IS b 15
        (ns(7), "u", [], [[99.92, 0.5]]),                   # rank 10 after the IS   -> CO b 10
        (ns(8), "u", [], [[99.91, 0.5]]),                   # pushed to rank 11      -> CO b 11
        (ns(9), "u", [[100.30, 0.25]], [[99.80, 7.0]]),     # trade 0.75 at the ask  -> MO a 1, LO b 11
        (ns(10), "u", [], [[100.00, 0]]),                   # top-K level emptied    -> nothing
    ]
    trades = [(t0 + 850, 100.30, 0.75, False)]
    with tempfile.TemporaryDirectory() as tmp:
        ob, tr = write_raw(tmp, "hand", records, trades)
        new = run_constructor(ecc, ob, tr, os.path.join(tmp, "new.jsonl"))
        old = run_constructor(ecc, ob, tr, os.path.join(tmp, "old.jsonl"), out_of_k=False)

    def near(a, b):
        return [(x[0], x[1], x[2], round(x[3], 9), x[4]) for x in a] == b
    got = {ts: evs for ts, evs, _, _ in new}
    assert sorted(got) == [ns(i) for i in (1, 2, 4, 5, 6, 7, 8, 9)], sorted(got)
    assert near(got[ns(1)], [("LO", "b", 11, 2.0, 99.85)])
    assert near(got[ns(2)], [("CO", "b", 11, 0.5, 99.85)])
    assert near(got[ns(4)], [("LO", "a", 11, 4.0, 100.6)])
    assert near(got[ns(5)], [("CO", "a", 11, 0.6, 100.5), ("LO", "b", 6, 1.0, 99.95)])
    assert near(got[ns(6)], [("IS", "b", 15, 1.5, 100.15)])
    assert near(got[ns(7)], [("CO", "b", 10, 0.5, 99.92)])
    assert near(got[ns(8)], [("CO", "b", 11, 0.5, 99.91)])
    assert near(got[ns(9)], [("LO", "b", 11, 6.0, 99.8), ("MO", "a", 1, 0.75, 100.3)])
    # without out-of-K events: only the records that carry a top-K event, and only those events
    assert [(ts, [e[:3] for e in evs]) for ts, evs, _, _ in old] == [
        (ns(5), [("LO", "b", 6)]), (ns(6), [("IS", "b", 15)]), (ns(7), [("CO", "b", 10)]),
        (ns(9), [("MO", "a", 1)])]
    assert legacy_view(new) == old
    assert new == reference_rows(records, trades) and old == reference_rows(records, trades, out_of_k=False)


def test_more_than_k_prices_inside_the_spread():
    """Twelve bids land inside a 30-tick spread in one record.  The ten best
    are IS at their tick distance; the two that rest at ranks 11 and 12 of the
    updated book are out-of-K LOs, so the top-K events are those of the
    construction without out-of-K events."""
    bids = [[_px(10000 - i), 1.0] for i in range(25)]
    asks = [[_px(10030 + i), 1.0] for i in range(25)]
    t0 = 1_700_000_000_000
    inside = [[_px(10000 + j), 2.0] for j in range(1, 13)]   # 100.01 .. 100.12
    records = [(t0 * 1_000_000, "s", asks, bids), ((t0 + 100) * 1_000_000, "u", [], inside)]
    with tempfile.TemporaryDirectory() as tmp:
        ob, tr = write_raw(tmp, "wide", records, [])
        new = run_constructor(ecc, ob, tr, os.path.join(tmp, "new.jsonl"))
        old = run_constructor(ecc, ob, tr, os.path.join(tmp, "old.jsonl"), out_of_k=False)
    assert len(new) == len(old) == 1
    assert [e[:3] for e in new[0][1]] == [("IS", "b", j) for j in range(3, 13)] + [("LO", "b", 11)] * 2
    assert sorted(e[4] for e in new[0][1] if e[0] == "LO") == [100.01, 100.02]
    assert [e[:3] for e in old[0][1]] == [("IS", "b", j) for j in range(3, 13)]
    assert legacy_view(new) == old == reference_rows(records, [], out_of_k=False)
    assert new == reference_rows(records, [])


def test_constructor_matches_reference_and_old_constructor():
    seen = defaultdict(int)
    with tempfile.TemporaryDirectory() as tmp:
        old_mod = old_constructor(tmp)
        for seed in (11, 12, 13, 14):
            records, trades = make_raw(seed, n_records=2500)
            ob, tr = write_raw(tmp, f"r{seed}", records, trades)
            new = run_constructor(ecc, ob, tr, os.path.join(tmp, f"new{seed}.jsonl.gz"))
            old = run_constructor(ecc, ob, tr, os.path.join(tmp, f"old{seed}.jsonl"), out_of_k=False)
            assert new == reference_rows(records, trades), seed
            assert old == reference_rows(records, trades, out_of_k=False), seed
            # the new stream restricted to the old events is the old stream, record for record
            assert legacy_view(new) == old, seed
            assert len(new) > len(old)
            if old_mod is not None:
                assert run_constructor(old_mod, ob, tr, os.path.join(tmp, f"head{seed}.jsonl")) == old, seed
            for _, evs, _, _ in new:
                for e in evs:
                    seen[(e[0], "out" if e[2] > K else "top")] += 1
    for key in (("LO", "out"), ("CO", "out"), ("IS", "out"), ("LO", "top"), ("CO", "top"), ("IS", "top"),
                ("MO", "top")):
        assert seen[key] > 20, (key, dict(seen))          # the random books exercise every branch
    if old_mod is None:
        print("      (git or commit %s unavailable: comparison with the old constructor skipped)"
              % OLD_CONSTRUCTOR_COMMIT)


def test_event_order_is_deterministic():
    """Events of one record that share type, side and level are written in
    price / volume order, whatever the hash order of the event set."""
    E, S = ecc.Event, ecc.Side
    evs = [E(ecc.EventType.LO, S.BID, 11, v, p, 7) for p, v in ((99.5, 2.0), (99.1, 1.0), (99.5, 1.0), (99.3, 4.0))]
    evs += [E(ecc.EventType.MO, S.ASK, 1, 0.5, 100.2, 7), E(ecc.EventType.CO, S.ASK, 11, 1.0, 101.0, 7),
            E(ecc.EventType.IS, S.BID, 30, 1.0, 100.0, 7), E(ecc.EventType.LO, S.BID, 3, 1.0, 99.9, 7)]
    want = [("MO", "a", 1, 100.2, 0.5), ("CO", "a", 11, 101.0, 1.0), ("LO", "b", 3, 99.9, 1.0),
            ("LO", "b", 11, 99.1, 1.0), ("LO", "b", 11, 99.3, 4.0), ("LO", "b", 11, 99.5, 1.0),
            ("LO", "b", 11, 99.5, 2.0), ("IS", "b", 30, 100.0, 1.0)]
    for seed in range(5):
        random.Random(seed).shuffle(evs)
        for order in (sorted(set(evs), key=E.sort_key), sorted(evs)):
            assert [(e.event_type.value, e.side.value, e.level, e.price, e.volume) for e in order] == want


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

def test_vocabulary():
    assert dl.TOTAL_EVENT_TYPES == 68 and dl.LEGACY_EVENT_TYPES == 62
    assert dl._fixed_bfnx_event_names(68) == N68 and dl._fixed_bfnx_event_names(62) == N62
    m = dl.create_event_mapping(schema=68)
    assert m.num_events == 68 and [m.idx_to_event[i] for i in range(68)] == N68
    assert dl.create_event_mapping(schema=62).num_events == 62

    ev = lambda c, s, l: {"event_type": c, "side": s, "level": l, "volume": 1.0}
    c68, c62 = dl.EventColumns(68), dl.EventColumns(62)
    for c in ("LO", "CO", "IS"):
        for s in "ba":
            for l in range(1, 11):
                assert c68.column(ev(c, s, l)) == c62.column(ev(c, s, l)) == N62.index(f"{c}_{s}_L{l}")
            for l in (11, 12, 57, 4000):
                if c != "IS" and l != 11:
                    continue                       # the constructor writes K + 1 for LO/CO
                assert c68.column(ev(c, s, l)) == N68.index(f"{c}_{s}_OUT")
                assert c68.name(ev(c, s, l)) == f"{c}_{s}_OUT"
                assert c62.column(ev(c, s, l)) == (dl._UNTYPED if c == "IS" else dl._IGNORED)
    for s in "ba":
        assert c68.column(ev("MO", s, 1)) == c62.column(ev("MO", s, 1)) == N62.index(f"MO_{s}_L1")
    assert c68.column(ev("XX", "b", 1)) == dl._UNTYPED and c62.name(ev("IS", "b", 11)) is None


def test_schema_resolution():
    saved = os.environ.pop(dl.EVENT_SCHEMA_ENV, None)
    try:
        dl.set_default_event_schema(None)
        assert dl.resolve_event_schema() == 68 and dl.resolve_event_schema(62) == 62
        os.environ[dl.EVENT_SCHEMA_ENV] = "62"
        assert dl.resolve_event_schema() == 62 and dl.resolve_event_schema(68) == 68
        assert len(dl._fixed_bfnx_event_names()) == 62
        dl.set_default_event_schema(68)                       # a checkpoint's vocabulary beats the environment
        assert dl.resolve_event_schema() == 68
        dl.set_default_event_schema(None)
        del os.environ[dl.EVENT_SCHEMA_ENV]
        for bad in (63, 0, "70"):
            try:
                dl.resolve_event_schema(bad)
            except ValueError:
                continue
            raise AssertionError(bad)
        # a checkpoint is loaded in the vocabulary it was trained on
        assert dl.resolve_split({"split_mode": "intraday"})["event_schema"] == 62       # before the 68 types
        assert dl.resolve_split({"split_mode": "intraday", "event_schema": 68})["event_schema"] == 68
        assert dl.checkpoint_event_schema({"config": {}}) == 62
        assert dl.checkpoint_event_schema({"config": {"event_schema": 68}}) == 68
        assert dl.checkpoint_event_schema({"config": {}, "event_mapping": dl.create_event_mapping(schema=68)}) == 68
        with contextlib.redirect_stdout(io.StringIO()):
            assert dl.use_checkpoint_event_schema({"config": {}}) == 62 and dl.resolve_event_schema() == 62
    finally:
        dl.set_default_event_schema(None)
        os.environ.pop(dl.EVENT_SCHEMA_ENV, None)
        if saved is not None:
            os.environ[dl.EVENT_SCHEMA_ENV] = saved


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def reference_arrays(rows_per_file, names, pool_from=None):
    """The loader's row rule, re-stated: every record is a row, a type outside
    `names` sets no mark, the last event of a type gives its volume (the sum for
    columns >= pool_from).  rows_per_file: read_rows() output per file."""
    idx = {n: i for i, n in enumerate(names)}
    marks, vols, dts = [], [], []
    for rows in rows_per_file:
        ts = np.array([r[0] / 1e9 for r in rows], dtype=np.float64)
        dt = np.zeros(len(rows), dtype=np.float32)
        dt[1:] = np.diff(ts).astype(np.float32)
        dts.append(np.clip(dt, 0.0, None))
        for _, evs, _, _ in rows:
            m, raw = np.zeros(len(names), np.float32), np.zeros(len(names), np.float64)
            for c, s, l, v, _p in evs:
                name = f"{c}_{s}_L{l}"
                if l > K and c != "MO" and f"{c}_{s}_OUT" in idx:
                    name = f"{c}_{s}_OUT"
                col = idx.get(name)
                if col is None:
                    continue
                m[col] = 1.0
                raw[col] = raw[col] + v if (pool_from is not None and col >= pool_from) else v
            marks.append(m)
            vols.append(np.log1p(raw).astype(np.float32))
    return np.stack(marks), np.stack(vols), np.concatenate(dts)


def file_order_rows(directory):
    """read_rows keeps file order of the events inside a record (needed for
    the last-volume rule), so re-read without sorting."""
    out = []
    for fp in dl._selected_jsonl_files(directory):
        rows = []
        with dl._open_jsonl(fp) as f:
            for line in f:
                d = json.loads(line)
                rows.append((d["timestamp"], [(e["event_type"], e["side"], e["level"], e["volume"], e["price"])
                                              for e in d["events"]], None, None))
        out.append(rows)
    return out


def quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        res = fn(*a, **kw)
    return res, buf.getvalue()


def test_loader_dense_and_compact():
    with tempfile.TemporaryDirectory() as tmp:
        new_dir, old_dir, _ = build_days(tmp)
        new_rows, old_rows = file_order_rows(new_dir), file_order_rows(old_dir)
        want68 = reference_arrays(new_rows, N68, pool_from=62)
        want62 = reference_arrays(old_rows, N62)
        n68, n62 = len(want68[0]), len(want62[0])
        assert n68 > n62 > 500
        assert want68[0][:, 62:].sum(0).min() > 20            # all six out-of-K types occur
        # at least one record pools several prices of one out-of-K type
        assert any(sum(1 for e in evs if e[0] == "LO" and e[1] == "b" and e[2] > K) > 1
                   for rows in new_rows for _, evs, _, _ in rows)

        for directory, schema, want in ((new_dir, 68, want68), (old_dir, 62, want62), (new_dir, 62, want62)):
            cache = os.path.join(tmp, f"cache_{os.path.basename(directory)}_{schema}")
            (td, mk, vol, _st, lf, em, fl), log = quiet(dl.load_bfnx_tensors, directory, None, cache,
                                                        False, schema)
            assert em.num_events == schema and tuple(mk.shape) == (len(want[0]), schema)
            assert np.array_equal(mk.numpy(), want[0]) and np.array_equal(vol.numpy(), want[1])
            assert np.array_equal(td.numpy(), want[2]) and int(fl.sum()) == len(want[0])
            assert "WARNING" not in log, log
            # second call reads the cache
            (td2, mk2, vol2, _s2, lf2, em2, fl2), log = quiet(dl.load_bfnx_tensors, directory, None, cache,
                                                              False, schema)
            assert "Loading tensorized BFNX cache" in log and torch.equal(mk2, mk) and em2.num_events == schema

            store, _ = quiet(dl.load_compact_store, directory, None, cache, False, schema)
            assert store.n == len(want[0]) and store.num_channels == schema
            assert np.array_equal(store.dense("marks", 0, store.n).numpy(), want[0])
            assert np.array_equal(store.dense("volumes", 0, store.n).numpy(), want[1])
            assert np.array_equal(store.time_deltas.numpy(), want[2])
            assert torch.equal(store.lob_features, lf) and store.file_lengths == fl.tolist()
            assert store.count_genuine(0, store.n) == int((want[0].sum(1) > 0).sum())
            lo, hi = 37, 37 + 300                                 # an unaligned slice
            assert np.array_equal(store.dense("volumes", lo, hi).numpy(), want[1][lo:hi])

            # the day caches: layout per vocabulary, never shared
            sub = "day_v1" if schema == 62 else "day_v2"
            files = sorted(os.listdir(os.path.join(cache, sub)))
            assert len(files) == 3
            with np.load(os.path.join(cache, sub, files[0]), allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                n0 = store.file_lengths[0]
                if schema == 62:
                    bits = (want[0][:n0].astype(np.int64) << np.arange(62, dtype=np.int64)).sum(1)
                    assert z["mark_bits"].dtype == np.int64 and np.array_equal(z["mark_bits"], bits)
                    assert "mark_bytes" not in z.files and meta["version"] == 1
                else:
                    assert z["mark_bytes"].dtype == np.uint8 and z["mark_bytes"].shape == (n0, 9)
                    packed = np.packbits(want[0][:n0].astype(bool), axis=1, bitorder="little")
                    assert np.array_equal(z["mark_bytes"], packed) and meta["version"] == 2
                assert meta["schema"] == schema
                assert (meta["out_of_k_orders"] > 0) == (directory == new_dir)

            # batches: the compact dataset against the dense one, every split
            for split in ("train", "val", "test"):
                a = quiet(dl.TensorBFNXEventDataset, td, mk, vol, _st, lf, em, 16, 16,
                          split, (0.7, 0.15, 0.15), fl)[0]
                b = quiet(dl.CompactBFNXEventDataset, store, 16, 16, split, "intraday")[0]
                assert len(a) == len(b) > 0 and torch.equal(a.starts, b.starts)
                for i in (0, len(a) // 2, len(a) - 1):
                    x, y = a[i], b[i]
                    assert set(x) == set(y)
                    for key in x:
                        assert torch.equal(x[key].float(), y[key].float()), (schema, split, key)

        # the two vocabularies do not share a tensor cache, and the 62-type
        # cache keeps the name it had before the 68 types existed
        files = dl._selected_jsonl_files(old_dir)
        h = hashlib.sha1()
        h.update(os.path.abspath(old_dir).encode())
        h.update(str(None).encode())
        for path in files:
            st = os.stat(path)
            h.update(os.path.basename(path).encode())
            h.update(str(st.st_size).encode())
            h.update(str(int(st.st_mtime_ns)).encode())
        old_name = os.path.join(tmp, "c", f"bfnx_tensor_cache_{h.hexdigest()[:16]}.pt")
        assert dl._cache_path(old_dir, files, None, os.path.join(tmp, "c"), 62) == old_name
        assert dl._cache_path(old_dir, files, None, os.path.join(tmp, "c"), 68) != old_name


def test_version1_day_cache_still_loads():
    """A day cache written before the 68 types (no 'schema' key in its meta,
    one int64 word per row) is valid for the 62-type vocabulary and is not
    rebuilt."""
    with tempfile.TemporaryDirectory() as tmp:
        _new_dir, old_dir, _ = build_days(tmp, seeds=(5,), n_records=600)
        cache = os.path.join(tmp, "cache")
        store, _ = quiet(dl.load_compact_store, old_dir, None, cache, False, 62)
        fp = dl._selected_jsonl_files(old_dir)[0]
        cp = dl.day_cache_path(fp, cache, 62)
        with np.load(cp, allow_pickle=False) as z:
            payload = {k: z[k] for k in z.files}
        meta = json.loads(str(payload["meta"]))
        for key in ("schema", "out_of_k_orders"):
            del meta[key]
        payload["meta"] = np.array(json.dumps(meta))
        np.savez(cp, **payload)
        assert dl._day_cache_valid(fp, cp, 62) and not dl._day_cache_valid(fp, cp, 68)
        again, log = quiet(dl.load_compact_store, old_dir, None, cache, False, 62)
        assert "(0 day caches built)" in log
        assert torch.equal(again.dense("marks", 0, again.n), store.dense("marks", 0, store.n))
        assert torch.equal(again.dense("volumes", 0, again.n), store.dense("volumes", 0, store.n))


def test_old_files_in_the_68_vocabulary_warn():
    """Files built without out-of-K events load in the 68-type vocabulary (IS
    improvements beyond K ticks become IS_*_OUT) and the loader says that the
    LO/CO out-of-K types are empty."""
    with tempfile.TemporaryDirectory() as tmp:
        _new_dir, old_dir, _ = build_days(tmp, seeds=(6,), n_records=900)
        for loader in (dl.load_bfnx_tensors, dl.load_compact_store):
            res, log = quiet(loader, old_dir, None, os.path.join(tmp, "cache"), False, 68)
            marks = res[1] if loader is dl.load_bfnx_tensors else res.dense("marks", 0, res.n)
            assert "WARNING" in log and "LO_*_OUT and CO_*_OUT types are empty" in log, log
            assert float(marks[:, 62:66].sum()) == 0.0 and float(marks[:, 66:].sum()) > 0.0
            assert float((marks.sum(1) == 0).sum()) == 0.0        # no untyped arrival is left


def test_dataloaders_and_env_override():
    """create_bfnx_dataloaders: 68 by default, 62 on request or through the
    environment; a BFNX_CACHE_FILE cache keeps its own vocabulary."""
    saved = os.environ.pop(dl.EVENT_SCHEMA_ENV, None)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            new_dir, _old_dir, _ = build_days(tmp, seeds=(7, 8, 9), n_records=700)
            cache = os.path.join(tmp, "cache")
            kw = dict(batch_size=4, sequence_length=16, stride=16, cache_dir=cache)
            (tr, _va, _te, em), _ = quiet(dl.create_bfnx_dataloaders, new_dir, **kw)
            assert em.num_events == 68 and next(iter(tr))["input_marks"].shape[-1] == 68
            (tr, _va, _te, em), _ = quiet(dl.create_bfnx_dataloaders, new_dir, event_schema=62, **kw)
            assert em.num_events == 62 and next(iter(tr))["input_marks"].shape[-1] == 62
            os.environ[dl.EVENT_SCHEMA_ENV] = "62"
            (tr, _va, te, em), _ = quiet(dl.create_bfnx_dataloaders, new_dir, split_mode="day",
                                         split_days="1,1,1", **kw)
            assert em.num_events == 62 and next(iter(te))["target_marks"].shape[-1] == 62
            del os.environ[dl.EVENT_SCHEMA_ENV]
            (tr, _va, te, em), _ = quiet(dl.create_bfnx_dataloaders, new_dir, split_mode="day",
                                         split_days="1,1,1", **kw)
            assert em.num_events == 68 and next(iter(te))["target_marks"].shape[-1] == 68

            # a cache named by BFNX_CACHE_FILE carries its vocabulary
            c62 = dl._cache_path(new_dir, dl._selected_jsonl_files(new_dir), None, cache, 62)
            os.environ["BFNX_CACHE_FILE"] = c62
            try:
                (res, _) = quiet(dl.load_bfnx_tensors, new_dir, None, cache)
                assert res[5].num_events == 62 and res[1].shape[1] == 62
                try:
                    quiet(dl.load_bfnx_tensors, new_dir, None, cache, False, 68)
                except ValueError:
                    pass
                else:
                    raise AssertionError("a 62-type cache was accepted as 68")
            finally:
                del os.environ["BFNX_CACHE_FILE"]
    finally:
        os.environ.pop(dl.EVENT_SCHEMA_ENV, None)
        if saved is not None:
            os.environ[dl.EVENT_SCHEMA_ENV] = saved


# ---------------------------------------------------------------------------
# Consumers of type names
# ---------------------------------------------------------------------------

def test_consumers_of_type_names():
    from volume_set_mtpp.evaluation.book_replay import Book, parse_vocab, replay
    from volume_set_mtpp.evaluation.stylized_facts import build_sign_vectors
    from volume_set_mtpp.models.ss2p2i_decoder import price_direction_signs

    idx = {str(i): n for i, n in enumerate(N68)}
    vocab = parse_vocab(idx, 68)
    assert all(v is not None for v in vocab)
    assert vocab[:62] == parse_vocab({str(i): n for i, n in enumerate(N62)}, 62)
    assert vocab[62:] == [("LO", "b", 11), ("LO", "a", 11), ("CO", "b", 11), ("CO", "a", 11),
                          ("IS", "b", 11), ("IS", "a", 11)]

    # out-of-K LO/CO leave the replayed top-10 ladder as it is
    book = Book([10.0] * 10, [10.0] * 10, [10.0] * 10, spread_ticks=1)
    before = (list(book.bid), list(book.ask), book.mid, dict(book.invalid))
    book.apply_event_set([("LO", "b", 11, 5.0), ("CO", "a", 11, 5.0), ("CO", "b", 11, 50.0), ("LO", "a", 11, 1.0)])
    assert (list(book.bid), list(book.ask), book.mid, dict(book.invalid)) == before
    # an IS out-of-K improves the touch by K + 1 = 11 ticks when the spread allows
    wide = Book([10.0] * 10, [10.0] * 10, [10.0] * 10, spread_ticks=40)
    wide.apply_event_set([("IS", "b", 11, 3.0)])
    assert wide.spread == 29 and wide.bid[0] == 3.0
    narrow = Book([10.0] * 10, [10.0] * 10, [10.0] * 10, spread_ticks=5)
    narrow.apply_event_set([("IS", "a", 11, 3.0)])
    assert narrow.spread == 1
    # replay of a stream made only of out-of-K LO/CO: the mid never moves
    marks = np.zeros((50, 68), bool)
    marks[np.arange(50), 62 + np.arange(50) % 4] = True
    rep = replay(marks, np.full(50, 0.1), np.zeros((50, 68)), idx, burn_in=0, depth_profile=np.full(10, 10.0))
    assert len(set(rep["mid"].tolist())) == 1 and not any(rep["invalid"].values())

    sign, moving = build_sign_vectors(idx, 68)
    s62, m62 = build_sign_vectors({str(i): n for i, n in enumerate(N62)}, 62)
    assert np.array_equal(sign[:62], s62) and np.array_equal(moving[:62], m62)
    # out-of-K LO/CO do not move the quote; an out-of-K IS improves it by more
    # than K ticks, so it is price-moving like every other IS type
    assert not moving[62:66].any() and not sign[62:66].any()
    assert moving[66:].all() and sign[66:].tolist() == [1.0, -1.0]
    assert moving[42:62].all() and np.array_equal(np.abs(sign[42:62]), np.ones(20))
    signs = price_direction_signs(N68)
    assert torch.equal(signs[:62], price_direction_signs(N62))
    assert signs[62:].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, -1.0]


def test_models_take_68_types():
    """Decoders are built from the vocabulary size; the interference decoder
    derives its type signs from the 68 names."""
    from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
    torch.manual_seed(0)
    B, N = 2, 24
    types = torch.randint(0, 68, (B, N + 1))
    marks = torch.nn.functional.one_hot(types, 68).float()
    dt = torch.rand(B, N + 1) * 0.1
    batch = {"input_times": dt[:, :N], "input_marks": marks[:, :N], "input_volumes": torch.zeros(B, N, 68),
             "input_state": torch.ones(B, N, dtype=torch.long), "input_lob_features": torch.zeros(B, N, 6),
             "target_lob_features": torch.zeros(B, 6), "target_time": dt[:, N], "target_marks": marks[:, N],
             "target_volumes": torch.zeros(B, 68)}
    for decoder_type in ("ss2p2", "ss2p2i"):
        cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=16,
                   decoder_type=decoder_type, s2p2_layers=2, s2p2_scan=True, s2p2_readout="output",
                   ss2p2_wnorm_cap=14.0, target_rate=40.0, mark_head="categorical", intf_mode="full",
                   intf_memories=[2.0, 20.0], intf_q0=0.06, intf_signed_fraction=0.2,
                   quad_compensator=True, quad_nodes=8, quad_nodes_eval=32, s2p2_consistent_query=True)
        model = create_volume_set_mtpp(68, cfg, torch.device("cpu"), use_volume=False)
        loss, _ = model.compute_loss(batch, torch.device("cpu"))
        assert torch.isfinite(loss)
        loss.backward()
        if decoder_type == "ss2p2i":
            assert model.decoder.type_signs.tolist()[62:] == [0.0, 0.0, 0.0, 0.0, 1.0, -1.0]
            assert model.decoder.amp_raw.shape[0] == 68


def test_compare_event_builds_script():
    """scripts/compare_event_builds.py: equal streams pass, every kind of change
    to the top-K stream is reported, a change to an out-of-K LO is not."""
    spec = importlib.util.spec_from_file_location("compare_event_builds", REPO / "scripts" / "compare_event_builds.py")
    ceb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ceb)

    def load(path):
        with gzip.open(path, "rt") as f:
            return [json.loads(line) for line in f]

    def dump(path, rows):
        with gzip.open(path, "wt") as f:
            for d in rows:
                f.write(json.dumps(d) + "\n")
        return path

    def is_out(e):
        return e["event_type"] in ("LO", "CO") and e["level"] > K

    with tempfile.TemporaryDirectory() as tmp:
        new_dir, old_dir, days = build_days(tmp, seeds=(5,), n_records=800)
        name = "events_test_xyzusd_2026-01-05.jsonl.gz"
        old_path, new_path = os.path.join(old_dir, name), os.path.join(new_dir, name)
        new_rows, old_rows = days[0][4], days[0][5]
        new, old = load(new_path), load(old_path)

        r = ceb.compare(old_path, new_path)
        assert r["identical"] and r["difference"] is None
        assert r["new_arrivals"] == len(new_rows) and r["old_arrivals"] == len(old_rows)
        assert r["new_arrivals_top_k_view"] == len(old_rows)
        assert r["added_arrivals"] == len(new_rows) - len(old_rows) > 0
        assert r["events"]["LO"]["out"] > 0 and r["events"]["CO"]["out"] > 0 and r["events"]["MO"]["out"] == 0
        assert sum(v["top"] + v["out"] for v in r["events"].values()) == sum(len(evs) for _, evs, _, _ in new_rows)
        assert r["out_of_k_only_arrivals"] == sum(
            all(e[0] != "MO" and e[2] > K for e in evs) for _, evs, _, _ in new_rows)

        # NEW covers the start of the day only: equal with --prefix, different without
        cut = dump(os.path.join(tmp, "cut.jsonl.gz"), new[:300])
        r = ceb.compare(old_path, cut, prefix=True)
        assert r["identical"] and r["new_arrivals"] == 300 and r["old_arrivals"] == r["new_arrivals_top_k_view"]
        r = ceb.compare(old_path, cut)
        assert not r["identical"] and "more records" in r["difference"]["reason"]

        i_top = next(i for i, d in enumerate(new) if i > 50 and any(not is_out(e) for e in d["events"]))
        i_out = next(i for i, d in enumerate(new) if i > 50 and any(is_out(e) for e in d["events"]))

        def changed(mutate, base=new):
            rows = json.loads(json.dumps(base))
            mutate(rows)
            return rows

        def bump_top(rows):
            next(e for e in rows[i_top]["events"] if not is_out(e))["volume"] += 1.0

        def bump_out(rows):
            next(e for e in rows[i_out]["events"] if is_out(e))["volume"] += 1.0

        def bump_book(rows):
            rows[i_top]["lob_state"]["bids"][0][1] += 1.0

        def shift_time(rows):
            rows[i_top]["timestamp"] += 1

        cases = {
            "top-K event volume": (old, changed(bump_top), "events differs"),
            "top-K book": (old, changed(bump_book), "top-K book differs"),
            "timestamp": (old, changed(shift_time), "timestamp differs"),
            "record missing in NEW": (old, new[:i_top] + new[i_top + 1:], "differs"),
            "record missing in OLD": (old[:-1], new, "OLD ends before NEW"),
            "record added to OLD": (old + [changed(shift_time)[i_top]], new, "more records"),
        }
        for label, (o, n, reason) in cases.items():
            r = ceb.compare(dump(os.path.join(tmp, "o.jsonl.gz"), o), dump(os.path.join(tmp, "n.jsonl.gz"), n))
            assert not r["identical"] and reason in r["difference"]["reason"], (label, r["difference"])
        # with --prefix a record missing at the end of OLD is still a difference
        r = ceb.compare(dump(os.path.join(tmp, "o.jsonl.gz"), old[:-1]), new_path, prefix=True)
        assert not r["identical"]
        # an out-of-K LO/CO is outside the compared stream
        r = ceb.compare(old_path, dump(os.path.join(tmp, "n.jsonl.gz"), changed(bump_out)))
        assert r["identical"]

        # command line: exit status and --json
        out_json = os.path.join(tmp, "stats", "day.json")
        cmd = [sys.executable, str(REPO / "scripts" / "compare_event_builds.py")]
        ok = subprocess.run(cmd + [old_path, new_path, "--json", out_json], capture_output=True, text=True)
        assert ok.returncode == 0 and "IDENTICAL" in ok.stdout, ok.stdout + ok.stderr
        with open(out_json) as f:
            saved = json.load(f)
        assert saved["identical"] and saved["new_arrivals"] == len(new_rows)
        bad = subprocess.run(cmd + [old_path, dump(os.path.join(tmp, "n.jsonl.gz"), changed(bump_top))],
                             capture_output=True, text=True)
        assert bad.returncode == 1 and "DIFFERENT" in bad.stdout, bad.stdout + bad.stderr


TESTS = [
    test_constructor_hand_built_records,
    test_more_than_k_prices_inside_the_spread,
    test_constructor_matches_reference_and_old_constructor,
    test_event_order_is_deterministic,
    test_compare_event_builds_script,
    test_vocabulary,
    test_schema_resolution,
    test_loader_dense_and_compact,
    test_version1_day_cache_still_loads,
    test_old_files_in_the_68_vocabulary_warn,
    test_dataloaders_and_env_override,
    test_consumers_of_type_names,
    test_models_take_68_types,
]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok  ", t.__name__)
