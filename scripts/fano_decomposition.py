#!/usr/bin/env python3
"""How much of the real Fano factor at long windows is the event rate changing
between stretches of the day, and how much is clustering inside a stretch.

Reads the test stream exactly as stylized_facts.py does (real_stream, first
--max-real-windows windows of the test split), counts arrivals per 1 s bucket,
cuts the stream into consecutive segments of --segment seconds, and for every
window length m reports

  pooled   Var / Mean of the m-second counts over all windows of all segments
           (what the "real" column of the report measures: there the segments
           are 600 s bootstrap draws from the whole stream)
  within   the same with each segment's own mean removed (unbiased within-
           segment variance): the dispersion a rollout from ONE state of the
           market has to produce
  between  pooled - within: variation of the segment rate across the day

Usage: fano_decomposition.py --checkpoint CKPT --data-dir DATA --cache-dir CACHE
       [--max-files 7] [--segments 600,1800,3600]
"""
import argparse

import numpy as np
import torch

from volume_set_mtpp.training.data_loader import create_bfnx_dataloaders, resolve_split
from volume_set_mtpp.evaluation.stylized_facts import real_stream


def decompose(counts: np.ndarray, seg: int, m: int):
    n_seg = len(counts) // seg
    n_w = seg // m
    if n_seg < 2 or n_w < 2:
        return None
    x = counts[:n_seg * seg].reshape(n_seg, seg)[:, :n_w * m].reshape(n_seg, n_w, m).sum(axis=2)   # [segments, windows]
    mu = x.mean()
    pooled = x.var()
    within = x.var(axis=1, ddof=1).mean()
    return pooled / mu, within / mu, (pooled - within) / mu, n_seg, n_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--max-files", type=int, default=7)
    ap.add_argument("--seq-length", type=int, default=1024)
    ap.add_argument("--max-real-windows", type=int, default=4096)
    ap.add_argument("--segments", default="600,1800,3600")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    dl = dict(num_workers=0)
    if args.cache_dir:
        dl["cache_dir"] = args.cache_dir
    dl.update(resolve_split(ck["config"], None, None))
    _tr, val_loader, test_loader, _em = create_bfnx_dataloaders(
        args.data_dir, 256, args.seq_length, args.seq_length, args.max_files, **dl)
    loader = test_loader if args.split == "test" else val_loader
    marks, dt = real_stream(loader, args.seq_length, args.max_real_windows)
    t = np.cumsum(dt)
    counts = np.bincount(np.floor(t).astype(np.int64), weights=marks.sum(axis=1).astype(float))
    T = len(counts)
    print(f"{args.split} stream: {len(dt)} arrivals over {T} s ({T / 3600:.2f} h), mean rate {counts.mean():.2f} ev/s")

    r600 = counts[:(T // 600) * 600].reshape(-1, 600).mean(axis=1)
    q = np.percentile(r600, [0, 5, 25, 50, 75, 95, 100])
    print(f"rate of consecutive 600 s segments (ev/s): min {q[0]:.1f}  5% {q[1]:.1f}  25% {q[2]:.1f}  "
          f"median {q[3]:.1f}  75% {q[4]:.1f}  95% {q[5]:.1f}  max {q[6]:.1f}   sd {r600.std():.1f}  n {len(r600)}")
    print(f"rate of the first 3 segments (where the rollouts are started): {[round(float(v), 1) for v in r600[:3]]}")

    for seg in [int(s) for s in args.segments.split(",")]:
        print(f"\nsegments of {seg} s")
        print(f"{'window':>8} {'pooled':>10} {'within':>10} {'between':>10} {'within/pooled':>14} {'windows/seg':>12}")
        for m in (1, 2, 5, 10, 20, 50, 100, 200, 300, 600, 1200):
            d = decompose(counts, seg, m)
            if d is None:
                continue
            pooled, within, between, n_seg, n_w = d
            print(f"{str(m) + ' s':>8} {pooled:>10.1f} {within:>10.1f} {between:>10.1f} {within / pooled:>14.3f} {n_w:>12}")

    # Fano of the whole stream as one piece, for window lengths up to an hour
    print("\nwhole stream as one piece (no segments)")
    for m in (1, 10, 50, 100, 300, 600, 1800, 3600):
        nb = (T // m) * m
        if nb < 2 * m:
            continue
        agg = counts[:nb].reshape(-1, m).sum(axis=1)
        print(f"{str(m) + ' s':>8} Fano {agg.var() / agg.mean():>10.1f}   ({len(agg)} windows)")


if __name__ == "__main__":
    main()
