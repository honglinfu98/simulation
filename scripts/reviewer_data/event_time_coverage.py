#!/usr/bin/env python3
"""Time coverage INSIDE each built event day file (stdlib only).

The day-level audit (audit_tfow_data.py) only says that a day file exists. A
build that is killed at its wall-time limit leaves a file that stops part-way
through the day, and a feed outage leaves a silent stretch. This script reads
every row of every `events_<venue>_<symbol>_<day>.jsonl[.gz]` and reports, per
file: rows, events (sum of event_count), first and last row time, how far those
are from 00:00 and 24:00 UTC of the named day, the longest silence, and the
silences of at least --gap-s seconds.

Rows start with `{"timestamp": <epoch ns>, "event_count": <n>, ...`.

Usage (one SGE array task = one slice of the file list):
    python3 event_time_coverage.py --events /SAN/medic/TFOW/data/events \
        --out /SAN/medic/TFOW/reviewer_data/timecov/part_3.tsv --ntasks 20 --task 3
Merge and summarise the parts:
    python3 event_time_coverage.py --summarise /SAN/medic/TFOW/reviewer_data/timecov

With --raw the same scan runs over the provider's order-book files instead
(`<root>/<venue>/spot/<pair>/[<YYYY-MM>/]full_order_book_<venue>_spot_<pair>_<day>.csv.gz`,
rows `timestamp;type;asks;bids`, type `s` = full snapshot, `u` = update). The
`events` column then holds the number of snapshot rows. A raw file that starts
or stops part-way through the day is a gap at the provider, not a build fault.
    python3 event_time_coverage.py --raw --events /SAN/medic/TFOW/data/full_order_book \
        --out /SAN/medic/TFOW/reviewer_data/timecov_raw/part_3.tsv --ntasks 48 --task 3
"""
import argparse
import datetime as dt
import gzip
import os
import re
import sys
import time
from pathlib import Path

NAME = re.compile(r"^events_([a-z0-9]+)_([a-z0-9]+)_(\d{4}-\d{2}-\d{2})\.jsonl(\.gz)?$")
RAW_NAME = re.compile(r"^full_order_book_([a-z0-9]+)_spot_([a-z0-9]+)_(\d{4}-\d{2}-\d{2})\.csv\.gz$")
HEAD = b'{"timestamp": '
EC = b', "event_count": '
EC_RE = re.compile(rb'"event_count": (\d+)')
NS = 1_000_000_000
COLS = ["set", "venue", "symbol", "day", "bytes", "rows", "events", "first_utc", "last_utc",
        "start_off_s", "end_off_s", "span_h", "max_gap_s", "max_gap_from_utc",
        "n_gaps", "gap_total_s", "gaps", "backward", "bad_rows", "last_row_complete", "seconds"]


def iso(ns):
    if ns is None:
        return ""
    return dt.datetime.fromtimestamp(ns / NS, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def list_files(root: Path):
    """Regular day files only (links are views of another set), largest first."""
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for e in os.scandir(d):
            if e.is_symlink() or not e.is_file():
                continue
            if NAME.match(e.name):
                out.append((e.stat().st_size, d.name, e.name))
    out.sort(key=lambda x: (-x[0], x[1], x[2]))
    return out


def list_raw(root: Path, venues=None):
    """Raw order-book day files, largest first: (size, 'venue/pair', path relative to root)."""
    out = []
    for dirpath, _dirs, names in os.walk(root):
        for n in names:
            m = RAW_NAME.match(n)
            if not m or (venues and m.group(1) not in venues):
                continue
            full = os.path.join(dirpath, n)
            out.append((os.path.getsize(full), f"{m.group(1)}/{m.group(2)}", os.path.relpath(full, root)))
    out.sort(key=lambda x: (-x[0], x[2]))
    return out


def rows_raw(path: str):
    """Yield (timestamp ns, 1 if snapshot row else 0) for a raw order-book file; None for an unparsable row."""
    with gzip.open(path, "rb") as f:
        for line in f:
            try:
                c = line.index(b";")
                yield int(line[:c]), 1 if line[c + 1:c + 2] == b"s" else 0, line
            except ValueError:
                if not line.startswith(b"timestamp"):      # the header row
                    yield None, 0, line


def rows_events(path: str):
    """Yield (timestamp ns, event_count) for a built event file; None for an unparsable row."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        for line in f:
            if line[:14] != HEAD:
                yield None, 0, line
                continue
            try:
                c = line.index(b",", 14)
                t = int(line[14:c])
                if line[c:c + 17] == EC:
                    n = int(line[c + 17:line.index(b",", c + 17)])
                else:
                    m = EC_RE.search(line)
                    n = int(m.group(1)) if m else 0
            except ValueError:
                yield None, 0, line
                continue
            yield t, n, line


def scan(path: str, day: dt.date, gap_ns: int, keep_gaps: int = 12, raw: bool = False):
    rows = events = bad = backward = n_gaps = 0
    first = last = None
    max_gap = gap_total = 0
    max_gap_from = None
    gaps = []
    line = b""
    for t, n, line in (rows_raw(path) if raw else rows_events(path)):
        if t is None:
            bad += 1
            continue
        rows += 1
        events += n
        if first is None:
            first = t
        else:
            g = t - last
            if g < 0:
                backward += 1
            elif g > max_gap:
                max_gap, max_gap_from = g, last
            if g >= gap_ns:
                n_gaps += 1
                gap_total += g
                gaps.append((g, last))
                if len(gaps) > 4 * keep_gaps:
                    gaps = sorted(gaps, reverse=True)[:keep_gaps]
        last = t
    day0 = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp()) * NS
    day1 = day0 + 86400 * NS
    gaps = sorted(gaps, reverse=True)[:keep_gaps]
    gap_txt = ";".join(f"{iso(a)[11:]}+{g / NS:.0f}s" for g, a in sorted(gaps, key=lambda x: x[1]))
    return {
        "rows": rows, "events": events,
        "first_utc": iso(first), "last_utc": iso(last),
        "start_off_s": "" if first is None else f"{(first - day0) / NS:.1f}",
        "end_off_s": "" if last is None else f"{(day1 - last) / NS:.1f}",
        "span_h": "" if first is None else f"{(last - first) / NS / 3600:.3f}",
        "max_gap_s": f"{max_gap / NS:.1f}", "max_gap_from_utc": iso(max_gap_from),
        "n_gaps": n_gaps, "gap_total_s": f"{gap_total / NS:.0f}", "gaps": gap_txt,
        "backward": backward, "bad_rows": bad,
        "last_row_complete": int(line.endswith(b"\n") if raw else line.endswith((b"}\n", b"}"))) if rows else 0,
    }


def run(args):
    want = set(args.sets.split(",")) if args.sets else None
    if args.raw:                                   # --sets then names venues, e.g. cbse,krkn
        files = list_raw(Path(args.events), want)
    else:
        files = list_files(Path(args.events))
        if want:
            files = [x for x in files if x[1] in want]
    mine = [x for i, x in enumerate(files) if i % args.ntasks == (args.task - 1)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    t0 = time.time()
    with open(tmp, "w") as fh:
        fh.write("\t".join(COLS) + "\n")
        for size, st, name in mine:
            m = (RAW_NAME if args.raw else NAME).match(os.path.basename(name))
            venue, sym, day = m.group(1), m.group(2), dt.date.fromisoformat(m.group(3))
            path = str(Path(args.events) / name) if args.raw else str(Path(args.events) / st / name)
            t1 = time.time()
            try:
                r = scan(path, day, int(args.gap_s * NS), args.keep_gaps, args.raw)
            except (OSError, EOFError) as e:      # unreadable or truncated gzip
                r = {k: "" for k in COLS}
                r.update(rows=-1, gaps=f"READ_ERROR {type(e).__name__}: {e}")
            r.update(set="raw" if args.raw else st, venue=venue, symbol=sym, day=day.isoformat(), bytes=size,
                     seconds=f"{time.time() - t1:.0f}")
            fh.write("\t".join(str(r.get(k, "")) for k in COLS) + "\n")
            fh.flush()
    os.replace(tmp, out)
    print(f"task {args.task}/{args.ntasks}: {len(mine)} of {len(files)} files in {time.time() - t0:.0f}s -> {out}")


def summarise(args):
    d = Path(args.summarise)
    rows = []
    for p in sorted(d.glob("part_*.tsv")):
        with open(p) as fh:
            head = fh.readline().rstrip("\n").split("\t")
            rows += [dict(zip(head, ln.rstrip("\n").split("\t"))) for ln in fh]
    w = sys.stdout.write
    w("\t".join(COLS) + "\n")
    for r in sorted(rows, key=lambda r: (r["set"], r["symbol"], r["day"])):
        w("\t".join(r.get(k, "") for k in COLS) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="/SAN/medic/TFOW/data/events")
    ap.add_argument("--out", default="timecov_part.tsv")
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--task", type=int, default=1)
    ap.add_argument("--sets", default="", help="comma list of set names; default all")
    ap.add_argument("--gap-s", type=float, default=60.0, help="report silences at least this long")
    ap.add_argument("--keep-gaps", type=int, default=12,
                    help="how many of the longest silences to list per file (n_gaps and gap_total_s count all)")
    ap.add_argument("--raw", action="store_true",
                    help="scan raw order-book files under --events (the full_order_book root) instead of built events")
    ap.add_argument("--summarise", default="", help="directory of part_*.tsv to merge to stdout")
    args = ap.parse_args()
    if args.summarise:
        summarise(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
