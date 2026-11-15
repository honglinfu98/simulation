"""Plant the seven worked wash sequences of the appendix into a real events day.

The planted file keeps every original row and adds synthetic rows whose
types, sides, sizes and timings follow the worked order sequences, scaled to
the pair (tick from the best quotes, size from the median market-order
volume).  Prices use the best quotes of the preceding original row.  The
event side of a market order is the side of the book it hits, as in the
constructor, so a self-match is IS_s followed by MO_s at the same price.

    python -m volume_set_mtpp.evaluation.wash_plant \
        --events /SAN/.../events_krkn_funusd_2026-10-25.jsonl.gz \
        --out-dir experiments/wash/krkn_oct14/funusd/data/planted --n 20 --seed 1

Writes <out-dir>/<same file name> and <out-dir>/plant_log.json with, per
planted instance, the pattern name and the absolute ns timestamps of every
planted row (the detector maps them back to scored rows).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from volume_set_mtpp.evaluation.wash_meta import load_meta, tick_size

PATTERNS = ["self_match", "ping_pong", "prearranged", "scheduled", "clocked", "marking", "mirror"]
NS = 1_000_000_000


def _row(t_ns: int, etype: str, side: str, level: int, vol: float, price: float, lob: dict) -> dict:
    return {"timestamp": int(t_ns), "event_count": 1,
            "events": [{"event_type": etype, "side": side, "level": int(level), "volume": float(vol),
                        "price": float(price), "timestamp": int(t_ns)}],
            "lob_state": lob}


def make_instance(pattern: str, t0: int, bb: float, ba: float, tick: float, v: float, lob: dict,
                  rng: np.random.Generator, side: str) -> List[dict]:
    """Rows of one planted instance starting at absolute time t0 (ns)."""
    o = "a" if side == "b" else "b"
    best = {"b": bb, "a": ba}
    ms = NS // 1000
    rows: List[dict] = []
    if pattern == "self_match":
        # IS_s inside the spread, then MO_s at the same price and size 5 ms later
        p = bb + tick if side == "b" else ba - tick
        rows.append(_row(t0, "IS", side, 1, v, p, lob))
        rows.append(_row(t0 + 5 * ms, "MO", side, 1, v, p, lob))
    elif pattern == "ping_pong":
        # 8 rounds: hit the ask, 300 ms later hit the bid, same size, net zero
        for k in range(8):
            s = "a" if k % 2 == 0 else "b"
            rows.append(_row(t0 + k * 300 * ms, "MO", s, 1, v, best[s], lob))
    elif pattern == "prearranged":
        # small IS_s just inside the far quote, taken 3 ms later at that price
        p = ba - tick if side == "a" else bb + tick
        rows.append(_row(t0, "IS", side, 1, 0.25 * v, p, lob))
        rows.append(_row(t0 + 3 * ms, "MO", side, 1, 0.25 * v, p, lob))
    elif pattern == "scheduled":
        # 20 same-side MOs 1.5 s apart, then 20 mirrored MOs on the other side
        for k in range(20):
            rows.append(_row(t0 + int(k * 1.5 * NS), "MO", side, 1, v, best[side], lob))
        t1 = t0 + int(20 * 1.5 * NS) + 2 * NS
        for k in range(20):
            rows.append(_row(t1 + int(k * 1.5 * NS), "MO", o, 1, v, best[o], lob))
    elif pattern == "clocked":
        # 30 alternating MOs, gap 2.000 s +/- 2 ms, constant size
        t = t0
        for k in range(30):
            s = side if k % 2 == 0 else o
            rows.append(_row(t, "MO", s, 1, 0.5 * v, best[s], lob))
            t += int((2.0 + rng.normal(0.0, 0.002)) * NS)
    elif pattern == "marking":
        # t0 is the hour boundary: three lifts in the last 10 s, unwound 3 s after
        for dt in (-10.0, -5.0, -2.0):
            rows.append(_row(t0 + int(dt * NS), "MO", "a", 1, 5 * v, ba, lob))
        rows.append(_row(t0 + 3 * NS, "MO", "b", 1, 15 * v, bb, lob))
    elif pattern == "mirror":
        # MO_s then the opposite MO 2 ms later, before any LO/CO can react
        rows.append(_row(t0, "MO", side, 1, v, best[side], lob))
        rows.append(_row(t0 + 2 * ms, "MO", o, 1, v, best[o], lob))
    else:
        raise ValueError(pattern)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=20, help="instances per pattern (marking: hourly boundaries used)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-sep", type=float, default=150.0, help="seconds between instance anchors")
    args = ap.parse_args()
    src = Path(args.events)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    meta = load_meta(src, out_dir / ".meta")
    ts = meta["ts_ns"]; bb = meta["bb"].copy(); ba = meta["ba"].copy()
    tick = tick_size(meta)
    # fallback when the file carries no book ladders: forward-fill the last
    # level-1 price seen on each side, and open a one-tick spread if needed
    if not np.isfinite(bb).any() or not np.isfinite(ba).any():
        for arr, sd in ((bb, 0), (ba, 1)):
            m = (meta["level"] == 1) & (meta["side"] == sd) & np.isfinite(meta["price"])
            last = np.nan
            for i in range(ts.size):
                if m[i]:
                    last = meta["price"][i]
                arr[i] = last
        bad = ~(ba > bb)
        ba[bad] = bb[bad] + tick
    mo = meta["etype"] == 2
    v = float(np.nanmedian(meta["vol"][mo])) if mo.any() else float(np.nanmedian(meta["vol"]))
    n = ts.size
    t_start, t_end = ts[int(0.03 * n)], ts[int(0.97 * n)]

    # read the original rows (we need lob_state dicts for the planted rows)
    rows: List[dict] = []
    with gzip.open(src, "rt") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    assert len(rows) == n, (len(rows), n)

    # anchors: well separated, inside the day, with a proper two-sided book
    used: List[int] = []
    def pick_anchor(need_spread: bool) -> int | None:
        for _ in range(2000):
            i = int(rng.integers(int(0.03 * n), int(0.97 * n)))
            if not (np.isfinite(bb[i]) and np.isfinite(ba[i])) or ba[i] <= bb[i]:
                continue
            if need_spread and (ba[i] - bb[i]) < 1.5 * tick:
                continue
            if all(abs(ts[i] - ts[j]) > args.min_sep * NS for j in used):
                used.append(i); return i
        return None

    planted: List[dict] = []
    log: List[dict] = []
    day0 = (ts[0] // (24 * 3600 * NS)) * (24 * 3600 * NS)
    hours = [day0 + h * 3600 * NS for h in range(1, 24) if t_start < day0 + h * 3600 * NS < t_end]
    rng.shuffle(hours)
    for pat in PATTERNS:
        if pat == "marking":
            for h in hours[: args.n]:
                i = int(np.searchsorted(ts, h - 11 * NS)) - 1
                if i < 1 or not (np.isfinite(bb[i]) and np.isfinite(ba[i])):
                    continue
                inst = make_instance(pat, int(h), bb[i], ba[i], tick, v, rows[i].get("lob_state", {}), rng, "a")
                planted += inst
                log.append({"pattern": pat, "anchor_row": i, "t_ns": [r["timestamp"] for r in inst],
                            "types": [f"{r['events'][0]['event_type']}_{r['events'][0]['side']}" for r in inst]})
            continue
        for k in range(args.n):
            i = pick_anchor(need_spread=pat in ("self_match", "prearranged"))
            if i is None:
                break
            side = "b" if rng.random() < 0.5 else "a"
            t0 = int(ts[i]) + 1_000_000  # 1 ms after the anchor row
            inst = make_instance(pat, t0, bb[i], ba[i], tick, v, rows[i].get("lob_state", {}), rng, side)
            planted += inst
            log.append({"pattern": pat, "anchor_row": i, "side": side, "t_ns": [r["timestamp"] for r in inst],
                        "types": [f"{r['events'][0]['event_type']}_{r['events'][0]['side']}" for r in inst]})

    # merge: planted rows must not collide with original timestamps
    orig_ts = set(int(r["timestamp"]) for r in rows)
    for r in planted:
        while r["timestamp"] in orig_ts:
            r["timestamp"] += 1; r["events"][0]["timestamp"] = r["timestamp"]
        orig_ts.add(r["timestamp"])
    merged = sorted(rows + planted, key=lambda r: r["timestamp"])
    # refresh the log timestamps from the (possibly shifted) planted rows, in order
    it = iter(planted)
    for e in log:
        e["t_ns"] = [next(it)["timestamp"] for _ in e["t_ns"]]

    dst = out_dir / src.name
    with gzip.open(dst, "wt") as f:
        for r in merged:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    summary = {"source": str(src), "planted_file": str(dst), "tick": tick, "mo_median_vol": v,
               "n_original": n, "n_planted_rows": len(planted),
               "instances": {p: sum(1 for e in log if e["pattern"] == p) for p in PATTERNS},
               "log": log}
    (out_dir / "plant_log.json").write_text(json.dumps(summary, indent=1))
    print(f"planted {len(planted)} rows in {len(log)} instances -> {dst}; tick={tick:.3g} v={v:.4g} "
          f"{summary['instances']}")


if __name__ == "__main__":
    main()
