#!/usr/bin/env python3
"""Inventory + integrity audit of the TFOW project store (/SAN/medic/TFOW/data).

Written for the ICLR-2027 revision: the reviewers asked for more assets, longer
periods and day-level splits, so we need to know exactly which raw days, trade
days and built event sets exist before planning experiments or downloads.

    python3 audit_tfow_data.py --base /SAN/medic/TFOW/data \
        --out /SAN/medic/TFOW/reviewer_data/DATA_AUDIT.md \
        --gzip-check "full_order_book/cbse/spot/btcusdt/2026-01,trades/cbse/spot/btcusdt/2026-01"

Stdlib only. The listing pass is metadata-only (cheap); --gzip-check runs a full
`gzip -t` over the named sub-trees (comma list, relative to --base), so keep it
to the files an experiment will actually read.
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
EVENT_RE = re.compile(r"events_([a-z0-9]+)_([a-z0-9]+)_(\d{4}-\d{2}-\d{2})")


def human(n):
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024 or unit == "T":
            return f"{n:.0f}{unit}" if unit in ("B", "K") else f"{n:.1f}{unit}"
        n /= 1024.0


def day_runs(days):
    """Sorted dates -> compact 'YYYY-MM-DD..DD' runs and the internal gaps."""
    if not days:
        return "", []
    days = sorted(days)
    runs, gaps = [], []
    start = prev = days[0]
    for d in days[1:]:
        if (d - prev).days == 1:
            prev = d
            continue
        runs.append((start, prev))
        g = prev + dt.timedelta(days=1)
        while g < d:
            gaps.append(g)
            g += dt.timedelta(days=1)
        start = prev = d
    runs.append((start, prev))
    txt = ", ".join(f"{a.isoformat()}" if a == b else f"{a.isoformat()}..{b.isoformat()}" for a, b in runs)
    return txt, gaps


def scan_raw(root: Path):
    """root = <base>/<kind>. -> {(venue, inst, symbol): {date: (path, size)}}, strays."""
    cov = defaultdict(dict)
    strays = []
    if not root.is_dir():
        return cov, strays
    for venue in sorted(p for p in root.iterdir() if p.is_dir()):
        for inst in sorted(p for p in venue.iterdir() if p.is_dir()):
            for sym in sorted(p for p in inst.iterdir() if p.is_dir()):
                for dirpath, _dirs, files in os.walk(sym):
                    for fn in files:
                        p = Path(dirpath) / fn
                        m = DATE_RE.search(fn)
                        if not fn.endswith(".csv.gz") or not m:
                            strays.append(str(p))
                            continue
                        try:
                            size = p.stat().st_size
                        except OSError:
                            strays.append(str(p) + " (stat failed)")
                            continue
                        d = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                        cov[(venue.name, inst.name, sym.name)][d] = (str(p), size)
    return cov, strays


def scan_events(root: Path):
    """-> {set: {symbol: {date: size}}}, {set: other_file_count}."""
    sets = {}
    other = {}
    if not root.is_dir():
        return sets, other
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        per = defaultdict(dict)
        n_other = 0
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if not e.is_file():
                continue
            m = EVENT_RE.search(e.name)
            if m and e.name.endswith((".jsonl.gz", ".jsonl")):
                y, mo, da = (int(x) for x in m.group(3).split("-"))
                per[m.group(2)][dt.date(y, mo, da)] = e.stat().st_size
            else:
                n_other += 1
        sets[d.name] = per
        other[d.name] = n_other
    return sets, other


def gzip_ok(path):
    r = subprocess.run(["gzip", "-t", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/SAN/medic/TFOW/data")
    ap.add_argument("--out", default="/SAN/medic/TFOW/reviewer_data/DATA_AUDIT.md")
    ap.add_argument("--gzip-check", default="", help="comma list of sub-trees (relative to --base) to gzip -t")
    ap.add_argument("--tiny-bytes", type=int, default=64, help="flag raw files at or below this size")
    ap.add_argument("--empty-event-bytes", type=int, default=1024,
                    help="a built event day file at or below this size holds no rows (an empty gzip is about 60 bytes)")
    args = ap.parse_args()
    base = Path(args.base)
    t0 = time.time()
    L = []
    w = L.append

    w(f"# TFOW data audit ({dt.datetime.utcnow().isoformat(timespec='seconds')}Z)")
    w("")
    w(f"Base: `{base}`. Listing pass is metadata-only; integrity pass = `gzip -t` on the sub-trees named at the end.")
    w("")

    fob, fob_strays = scan_raw(base / "full_order_book")
    trd, trd_strays = scan_raw(base / "trades")

    # ---------------- raw coverage -------------------------------------------
    w("## 1. Raw order books and trades, by venue / symbol")
    w("")
    w("`fob` = full_order_book files, `trd` = trades files. Gaps = days missing INSIDE the covered span. "
      "`fob-only` / `trd-only` = days present in one tree but not the other (event construction needs both).")
    w("")
    w("| venue | inst | symbol | fob days | fob span | fob gaps | fob size | trd days | fob-only | trd-only | tiny/zero |")
    w("|---|---|---|---:|---|---|---:|---:|---:|---:|---:|")
    keys = sorted(set(fob) | set(trd))
    tot_fob = tot_trd = 0
    problems = []
    summary = {}
    for k in keys:
        f = fob.get(k, {})
        t = trd.get(k, {})
        fd, td = set(f), set(t)
        span, gaps = day_runs(list(fd))
        fsize = sum(s for _p, s in f.values())
        tsize = sum(s for _p, s in t.values())
        tot_fob += fsize
        tot_trd += tsize
        tiny = [p for p, s in list(f.values()) + list(t.values()) if s <= args.tiny_bytes]
        fob_only = sorted(fd - td)
        trd_only = sorted(td - fd)
        gap_txt = "-" if not gaps else (", ".join(g.isoformat() for g in gaps[:6]) + (f" (+{len(gaps)-6})" if len(gaps) > 6 else ""))
        w(f"| {k[0]} | {k[1]} | {k[2]} | {len(fd)} | {span or '-'} | {gap_txt} | {human(fsize)} | {len(td)} | "
          f"{len(fob_only)} | {len(trd_only)} | {len(tiny)} |")
        if gaps:
            problems.append(f"{'/'.join(k)}: {len(gaps)} internal fob gap day(s): {', '.join(g.isoformat() for g in gaps[:12])}")
        if fob_only and fd:
            problems.append(f"{'/'.join(k)}: {len(fob_only)} fob day(s) without trades, e.g. {fob_only[0].isoformat()}")
        if tiny:
            problems.append(f"{'/'.join(k)}: {len(tiny)} tiny/zero-byte file(s), e.g. {tiny[0]}")
        summary["/".join(k)] = {"fob_days": len(fd), "trd_days": len(td), "fob_bytes": fsize, "trd_bytes": tsize,
                                "first": min(fd).isoformat() if fd else None, "last": max(fd).isoformat() if fd else None,
                                "gaps": [g.isoformat() for g in gaps]}
    w("")
    w(f"Totals: full_order_book {human(tot_fob)} in {sum(len(v) for v in fob.values())} files; "
      f"trades {human(tot_trd)} in {sum(len(v) for v in trd.values())} files.")
    w("")
    strays = fob_strays + trd_strays
    w(f"Stray / non-day files under the raw trees: {len(strays)}" + ("" if not strays else ""))
    for s in strays[:20]:
        w(f"- `{s}`")
    if len(strays) > 20:
        w(f"- ... and {len(strays) - 20} more")
    w("")

    # ---------------- per-day sizes for the benchmark venue ------------------
    w("## 2. Coinbase benchmark pairs: per-month raw size (activity proxy)")
    w("")
    w("| symbol | month | fob days | fob size | mean fob/day | trd days | trd size |")
    w("|---|---|---:|---:|---:|---:|---:|")
    for k in keys:
        if k[0] != "cbse":
            continue
        f, t = fob.get(k, {}), trd.get(k, {})
        months = sorted({d.strftime("%Y-%m") for d in set(f) | set(t)})
        for mo in months:
            fm = [s for d, (_p, s) in f.items() if d.strftime("%Y-%m") == mo]
            tm = [s for d, (_p, s) in t.items() if d.strftime("%Y-%m") == mo]
            w(f"| {k[2]} | {mo} | {len(fm)} | {human(sum(fm))} | {human(sum(fm) / max(len(fm), 1))} | {len(tm)} | {human(sum(tm))} |")
    w("")

    # ---------------- built event sets ----------------------------------------
    ev, ev_other = scan_events(base / "events")
    w("## 3. Built event sets (`events/<set>/events_<venue>_<symbol>_<day>.jsonl.gz`)")
    w("")
    w(f"`usable` = day files larger than {args.empty_event_bytes} bytes. A failed build can leave an empty file "
      "that still looks like a built day; those days are listed under `empty`.")
    w("")
    w("| set | symbol | day files | usable | span | gaps | size | empty |")
    w("|---|---|---:|---:|---|---|---:|---|")
    for name in sorted(ev):
        per = ev[name]
        if not per:
            w(f"| {name} | (no `events_*` day files; {ev_other.get(name, 0)} other files) | 0 | 0 | - | - | - | - |")
            continue
        for sym in sorted(per):
            days = per[sym]
            span, gaps = day_runs(list(days))
            empty = sorted(d for d, s in days.items() if s <= args.empty_event_bytes)
            gap_txt = "-" if not gaps else f"{len(gaps)}: " + ", ".join(g.isoformat() for g in gaps[:5]) + (" ..." if len(gaps) > 5 else "")
            empty_txt = "-" if not empty else ", ".join(d.isoformat() for d in empty[:6]) + (" ..." if len(empty) > 6 else "")
            w(f"| {name} | {sym} | {len(days)} | {len(days) - len(empty)} | {span} | {gap_txt} | "
              f"{human(sum(days.values()))} | {empty_txt} |")
            if empty:
                problems.append(f"events/{name}/{sym}: {len(empty)} empty day file(s): "
                                + ", ".join(d.isoformat() for d in empty[:12]))
    w("")

    # ---------------- raw days with no built events ---------------------------
    built = defaultdict(set)   # (venue, symbol) -> dates with a built event file in ANY set
    for name, per in ev.items():
        for e in os.scandir(base / "events" / name):
            m = EVENT_RE.search(e.name)
            if m and e.is_file() and e.stat().st_size > args.empty_event_bytes:
                y, mo, da = (int(x) for x in m.group(3).split("-"))
                built[(m.group(1), m.group(2))].add(dt.date(y, mo, da))
    w("## 4. Raw days that have no built event file yet")
    w("")
    w("A day counts as buildable when both its order-book and its trades file exist, and as built when some set "
      "holds a non-empty event file for it. "
      "Building is the expensive step (up to ~20 CPU-hours for a dense 24 h Coinbase BTC day).")
    w("")
    w("| venue | symbol | buildable days | already built | to build | to-build span |")
    w("|---|---|---:|---:|---:|---|")
    for k in keys:
        if k[1] != "spot":
            continue
        f, t = fob.get(k, {}), trd.get(k, {})
        buildable = set(f) & set(t)
        if not buildable:
            continue
        b = built.get((k[0], k[2]), set())
        todo = sorted(buildable - b)
        span, _ = day_runs(todo)
        w(f"| {k[0]} | {k[2]} | {len(buildable)} | {len(buildable & b)} | {len(todo)} | {span or '-'} |")
    w("")

    # ---------------- tokens ---------------------------------------------------
    tok = base / "tokens"
    if tok.is_dir():
        w("## 5. Token sets (MarS-style order tokens)")
        w("")
        for d in sorted(p for p in tok.iterdir() if p.is_dir()):
            names = [e.name for e in os.scandir(d) if e.is_file()]
            size = sum(e.stat().st_size for e in os.scandir(d) if e.is_file())
            per = defaultdict(set)
            for n in names:
                m = EVENT_RE.search(n)
                if m:
                    y, mo, da = (int(x) for x in m.group(3).split("-"))
                    per[m.group(2)].add(dt.date(y, mo, da))
            desc = "; ".join(f"{s}: {len(v)} days {min(v).isoformat()}..{max(v).isoformat()}" for s, v in sorted(per.items()))
            bundles = sorted(n for n in names if "bundle" in n)
            w(f"- `{d.name}`: {len(names)} files, {human(size)}. {desc}. Bundles: {', '.join(bundles) or 'none'}")
        w("")

    # ---------------- integrity -------------------------------------------------
    w("## 6. Integrity (`gzip -t`)")
    w("")
    checked = bad = 0
    for sub in [s.strip() for s in args.gzip_check.split(",") if s.strip()]:
        root = base / sub
        files = sorted(str(p) for p in root.rglob("*.gz")) if root.is_dir() else []
        nb = 0
        t1 = time.time()
        for p in files:
            checked += 1
            if not gzip_ok(p):
                bad += 1
                nb += 1
                problems.append(f"GZIP_INVALID {p}")
        w(f"- `{sub}`: {len(files)} files, {nb} invalid ({time.time() - t1:.0f}s)" if files else f"- `{sub}`: NOT FOUND or empty")
    if not args.gzip_check:
        w("- (no sub-trees requested)")
    w("")
    w(f"Checked {checked} files, {bad} invalid.")
    w("")

    # ---------------- problems ---------------------------------------------------
    w("## 7. Findings that need attention")
    w("")
    if problems:
        for p in problems:
            w(f"- {p}")
    else:
        w("- none")
    w("")
    w(f"_Audit wall time {time.time() - t0:.0f}s._")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"raw": summary, "problems": problems}, indent=1))
    print(f"wrote {out} ({len(L)} lines), problems={len(problems)}, gzip_checked={checked}, gzip_bad={bad}")


if __name__ == "__main__":
    sys.exit(main())
