#!/usr/bin/env python3
"""Feed restarts in the raw order book and what they leave in the built events.

A raw order-book file (`timestamp;type;asks;bids`) carries a full snapshot row
(type `s`) whenever the provider's feed restarts. The event constructor
(volume_set_mtpp/process/event_construction_chunked.py) replaces the book at a
snapshot and emits no book events for it, but it does emit every trade that
printed since the previous book row as a market order stamped at the snapshot.
After a long interruption that is one event row holding hundreds of market
orders at a single instant: a "trade block" that no trader produced.

Per built day file this script reports
  snapshots        snapshot rows in the raw file (the first row of the day is not counted)
  down_s           seconds between each snapshot and the raw row before it, summed
  down_ge1/10/60   how many of those pauses lasted at least 1 s / 10 s / 60 s
  block_rows       event rows stamped exactly at a snapshot (the trade blocks)
  block_mo         market orders inside those rows
  block_mo_max     the largest block
  mo, events, rows totals of the day, for the shares
and, with --list, one line per snapshot (time, pause, block size) for masking.

Usage (one SGE array task = one slice of the day files):
    python3 feed_restart_rows.py --sets krkn_btcusd_oct,cbse_btc_7d --ntasks 24 --task 3 \
        --out /SAN/medic/TFOW/reviewer_data/restarts/part_3.tsv --list /SAN/medic/TFOW/reviewer_data/restarts/list_3.tsv
"""
import argparse
import datetime as dt
import gzip
import os
import re
import time
from pathlib import Path

NAME = re.compile(r"^events_([a-z0-9]+)_([a-z0-9]+)_(\d{4}-\d{2}-\d{2})\.jsonl(\.gz)?$")
HEAD = b'{"timestamp": '
EC = b', "event_count": '
MO = b'"event_type": "MO"'
NS = 1_000_000_000
COLS = ["set", "venue", "symbol", "day", "snapshots", "down_s", "down_ge1", "down_ge10", "down_ge60",
        "block_rows", "block_mo", "block_mo_max", "block_events", "mo", "events", "rows", "raw_rows", "seconds"]


def hms(ns):
    return dt.datetime.fromtimestamp(ns / NS, dt.timezone.utc).strftime("%H:%M:%S.%f")[:12]


def raw_snapshots(path):
    """-> {snapshot timestamp: pause in ns since the previous raw row}, number of raw rows."""
    snaps = {}
    prev = None
    n = 0
    with gzip.open(path, "rb") as f:
        for line in f:
            try:
                c = line.index(b";")
                t = int(line[:c])
            except ValueError:
                continue                      # header
            n += 1
            if line[c + 1:c + 2] == b"s" and prev is not None:
                snaps[t] = t - prev
            prev = t
    return snaps, n


def scan(ev_path, raw_path):
    snaps, raw_rows = raw_snapshots(raw_path)
    rows = events = mo = 0
    blocks = {}                               # snapshot ts -> (event_count, market orders)
    opener = gzip.open if ev_path.endswith(".gz") else open
    with opener(ev_path, "rb") as f:
        for line in f:
            if line[:14] != HEAD:
                continue
            try:
                c = line.index(b",", 14)
                t = int(line[14:c])
                n = int(line[c + 17:line.index(b",", c + 17)]) if line[c:c + 17] == EC else 0
            except ValueError:
                continue
            m = line.count(MO)
            rows += 1
            events += n
            mo += m
            if t in snaps:
                blocks[t] = (n, m)
    pauses = list(snaps.values())
    return {
        "snapshots": len(snaps), "down_s": f"{sum(pauses) / NS:.1f}",
        "down_ge1": sum(1 for p in pauses if p >= NS), "down_ge10": sum(1 for p in pauses if p >= 10 * NS),
        "down_ge60": sum(1 for p in pauses if p >= 60 * NS),
        "block_rows": len(blocks), "block_mo": sum(m for _n, m in blocks.values()),
        "block_mo_max": max((m for _n, m in blocks.values()), default=0),
        "block_events": sum(n for n, _m in blocks.values()),
        "mo": mo, "events": events, "rows": rows, "raw_rows": raw_rows,
    }, snaps, blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="/SAN/medic/TFOW/data/events")
    ap.add_argument("--raw", default="/SAN/medic/TFOW/data/full_order_book")
    ap.add_argument("--sets", required=True, help="comma list of event set names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--list", default="", help="also write one line per snapshot to this file")
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--task", type=int, default=1)
    args = ap.parse_args()
    files = []
    for st in args.sets.split(","):
        d = Path(args.events) / st
        for e in os.scandir(d):
            if NAME.match(e.name) and e.is_file() and not e.is_symlink():
                files.append((e.stat().st_size, st, e.name))
    files.sort(key=lambda x: (-x[0], x[1], x[2]))
    mine = [x for i, x in enumerate(files) if i % args.ntasks == (args.task - 1)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lst = open(args.list, "w") if args.list else None
    if lst:
        lst.write("set\tsymbol\tday\tsnapshot_utc\tpause_s\tblock_events\tblock_mo\n")
    t0 = time.time()
    with open(out.with_suffix(".tmp"), "w") as fh:
        fh.write("\t".join(COLS) + "\n")
        for _size, st, name in mine:
            m = NAME.match(name)
            venue, sym, day = m.group(1), m.group(2), m.group(3)
            raw_dir = Path(args.raw) / venue / "spot" / sym
            raw_name = f"full_order_book_{venue}_spot_{sym}_{day}.csv.gz"
            raw_path = raw_dir / day[:7] / raw_name
            if not raw_path.exists():
                raw_path = raw_dir / raw_name
            t1 = time.time()
            if not raw_path.exists():
                r, snaps, blocks = {k: "" for k in COLS}, {}, {}
                r["snapshots"] = "NO_RAW"
            else:
                r, snaps, blocks = scan(str(Path(args.events) / st / name), str(raw_path))
            r.update(set=st, venue=venue, symbol=sym, day=day, seconds=f"{time.time() - t1:.0f}")
            fh.write("\t".join(str(r.get(k, "")) for k in COLS) + "\n")
            fh.flush()
            if lst:
                for t in sorted(snaps):
                    n, mo = blocks.get(t, (0, 0))
                    lst.write(f"{st}\t{sym}\t{day}\t{hms(t)}\t{snaps[t] / NS:.3f}\t{n}\t{mo}\n")
                lst.flush()
    os.replace(out.with_suffix(".tmp"), out)
    print(f"task {args.task}/{args.ntasks}: {len(mine)} of {len(files)} files in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
