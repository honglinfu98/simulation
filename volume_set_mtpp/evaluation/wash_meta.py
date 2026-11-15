"""Per-row metadata for the wash detector, parsed once from an events JSONL file.

The GPU scores (``wash_score.py``) carry types, volumes and compensator masses
but no prices.  Size and price matching for the self-match and pre-arranged
queries, the planter, and the sequence printer all need the first event's
price and the best quotes at each row, so this module extracts them once and
caches them next to the scores as ``<stem>.meta.npz``:

    ts_ns   [N] int64    absolute timestamp of the row
    price   [N] float64  price of the first event in the set
    side    [N] int8     0 = bid, 1 = ask (first event)
    level   [N] int16    level of the first event
    etype   [N] int8     0 LO, 1 CO, 2 MO, 3 IS (first event)
    vol     [N] float64  volume of the first event
    n_ev    [N] int16    events in the set
    bb, ba  [N] float64  best bid / best ask price from lob_state (nan if absent)
    bbv, bav[N] float64  best bid / best ask volume
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict

import numpy as np

ETYPES = {"LO": 0, "CO": 1, "MO": 2, "IS": 3}


def _open(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "rt")


def parse_meta(events_path: Path) -> Dict[str, np.ndarray]:
    ts, price, side, level, etype, vol, n_ev, bb, ba, bbv, bav = ([] for _ in range(11))
    with _open(events_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            evs = r.get("events") or []
            e0 = evs[0] if evs else {}
            ts.append(int(r["timestamp"]))
            price.append(float(e0.get("price", np.nan)))
            side.append(1 if e0.get("side") == "a" else 0)
            level.append(int(e0.get("level", 0)))
            etype.append(ETYPES.get(e0.get("event_type"), -1))
            vol.append(float(e0.get("volume", np.nan)))
            n_ev.append(len(evs))
            ls = r.get("lob_state") or {}
            bids = ls.get("bids") or []
            asks = ls.get("asks") or []
            bb.append(float(bids[0][0]) if bids else np.nan)
            bbv.append(float(bids[0][1]) if bids else np.nan)
            ba.append(float(asks[0][0]) if asks else np.nan)
            bav.append(float(asks[0][1]) if asks else np.nan)
    return {
        "ts_ns": np.asarray(ts, dtype=np.int64), "price": np.asarray(price), "side": np.asarray(side, dtype=np.int8),
        "level": np.asarray(level, dtype=np.int16), "etype": np.asarray(etype, dtype=np.int8),
        "vol": np.asarray(vol), "n_ev": np.asarray(n_ev, dtype=np.int16),
        "bb": np.asarray(bb), "ba": np.asarray(ba), "bbv": np.asarray(bbv), "bav": np.asarray(bav),
    }


def load_meta(events_path: Path, cache_dir: Path | None = None) -> Dict[str, np.ndarray]:
    """Parse (or load the cached) metadata for one events file."""
    events_path = Path(events_path)
    stem = events_path.name.replace(".jsonl.gz", "").replace(".jsonl", "")
    cache_dir = Path(cache_dir) if cache_dir else events_path.parent
    cache = cache_dir / f"{stem}.meta.npz"
    if cache.exists() and cache.stat().st_mtime >= events_path.stat().st_mtime:
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    m = parse_meta(events_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, **m)
    tmp.replace(cache)
    return m


def tick_size(meta: Dict[str, np.ndarray]) -> float:
    """Smallest positive difference between consecutive distinct best quotes."""
    q = np.concatenate([meta["bb"], meta["ba"]])
    q = np.unique(q[np.isfinite(q)])
    if q.size < 2:
        p = meta["price"][np.isfinite(meta["price"])]
        q = np.unique(p)
    d = np.diff(q)
    d = d[d > 0]
    if d.size == 0:
        return 1e-8
    # the tick is the mode of the small differences; use the 5th percentile to
    # be robust to a few sub-tick quotes in the raw feed
    return float(np.quantile(d, 0.05))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events", nargs="+")
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args()
    for e in a.events:
        m = load_meta(Path(e), Path(a.cache_dir) if a.cache_dir else None)
        print(f"{e}: rows={m['ts_ns'].size} tick={tick_size(m):.3g} "
              f"MO median vol={np.nanmedian(m['vol'][m['etype'] == 2]) if (m['etype'] == 2).any() else float('nan'):.4g}")
