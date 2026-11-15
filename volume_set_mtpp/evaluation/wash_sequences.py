"""Extract the order sequences behind wash-detector alarms (documentation stage).

Reads a pair's ``scores/*.npz`` (from wash_score.py), the ``detect/alarms.csv``
and ``detect/summary.json`` (from wash_detect.py) and the matching
``events_*.jsonl.gz`` day files (for prices), and prints, for the strongest
alarms, the surrounding order sequence in the same layout as the worked
examples of the appendix:

    +0.000s  MO  a  L1  size 100.0  @ 0.4710
    +0.004s  MO  b  L1  size 100.0  @ 0.4690

Selection:
  * the K most extreme triggered gaps per ordering query (smallest U = 1-exp(-g),
    i.e. mirror arrivals the model thought most unlikely that early), and
  * the K lowest / highest second-order EMA states per subset on suspect days,
each printed with ``--context`` events before and after.

Usage:
  python -m volume_set_mtpp.evaluation.wash_sequences --base experiments/wash/krkn_oct/funusd \
      --events-dir /SAN/medic/TFOW/data/events/krkn_funusd_oct --suspect 26-29 --top 3 --context 6
Output: <base>/detect/sequences.md and sequences.json
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from volume_set_mtpp.evaluation.wash_detect import (Day, TRIGGER_QUERIES, PRICE_MATCHED, MIRROR_HORIZON_S, CLOCK_W,
                                                    _inst, parse_days, GAMMAS, ema, residuals, load_meta_for)


def load_events(path: Path) -> List[dict]:
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def fmt_row(r: dict, t_ref: float, mark: str = "") -> str:
    evs = r["events"]
    parts = []
    for e in evs[:4]:
        parts.append(f"{e['event_type']}_{e['side']}L{e['level']} {e['volume']:.4g}@{e['price']:.6g}")
    if len(evs) > 4:
        parts.append(f"(+{len(evs) - 4} more)")
    return f"{(r['timestamp'] / 1e9 - t_ref):+10.3f}s  {' | '.join(parts)}{mark}"


def window_text(rows: List[dict], center: int, ctx: int, marks: Dict[int, str]) -> str:
    lo, hi = max(0, center - ctx), min(len(rows), center + ctx + 1)
    t_ref = rows[center]["timestamp"] / 1e9
    return "\n".join(fmt_row(rows[i], t_ref, marks.get(i, "")) for i in range(lo, hi))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="experiments/wash/<venue>/<pair>")
    ap.add_argument("--events-dir", required=True)
    ap.add_argument("--suspect", required=True)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--context", type=int, default=6)
    args = ap.parse_args()
    base = Path(args.base)
    sus_days = parse_days(args.suspect)
    score_files = sorted((base / "scores").glob("*.npz"))
    out_md, out_json = [], []
    pair = base.name
    out_md.append(f"# Suspicious order sequences: {pair}\n")
    for sf in score_files:
        d = Day(sf)
        if d.day not in sus_days:
            continue
        ev_path = Path(args.events_dir) / (sf.stem + ".jsonl.gz")
        if not ev_path.exists():
            print(f"events file missing for {sf.name}: {ev_path}"); continue
        rows = load_events(ev_path)
        assert len(rows) == d.t.shape[0], (len(rows), d.t.shape)
        d.attach_meta(load_meta_for(ev_path, base / "detect" / "meta"))
        out_md.append(f"\n## {d.date}\n")
        # ---- ordering queries: most unlikely-early mirrors -------------------
        for qname, (trig, A, B) in TRIGGER_QUERIES.items():
            for s in ("b", "a"):
                tq = d.triggered(_inst(trig, s), _inst(A, s), [_inst(x, s) for x in B] if B else None,
                                 price_match=qname in PRICE_MATCHED)
                if tq["g"].size == 0:
                    continue
                U = 1 - np.exp(-tq["g"])
                # rank by U among the cases the query is after: matched self-matches,
                # price-matched pre-arranged prints, A-first mirrors within the horizon
                cand = np.ones(U.size, dtype=bool)
                if qname == "self_match":
                    cand = tq["a_first"] & tq["size_ok"] & tq["price_ok"]
                elif qname == "mirror":
                    cand = tq["a_first"] & (tq["wall"] <= MIRROR_HORIZON_S)
                elif qname in ("prearranged", "ping_pong"):
                    cand = tq["a_first"]
                if not cand.any():
                    continue
                Ur = np.where(cand, U, np.inf)
                order = np.argsort(Ur)[: args.top]
                order = order[np.isfinite(Ur[order])]
                targets = [_inst(A, s)] + ([_inst(x, s) for x in B] if B else [])
                for k in order:
                    tr = int(tq["rows"][k])
                    hit = int(tq["hit"][k])
                    label = f"{qname} ({s}): trigger {_inst(trig, s)} -> next of {targets}; U={U[k]:.2e}, " \
                            f"A first={bool(tq['a_first'][k])}, winner surprise={tq['surprise'][k]:.2f} nats, " \
                            f"wall gap={tq['wall'][k]:.3f}s, same size={bool(tq['size_ok'][k])}, " \
                            f"same price={bool(tq['price_ok'][k])}"
                    txt = window_text(rows, tr, args.context, {tr: "   <- trigger", hit: "   <- hit"})
                    out_md.append(f"### {label}\n```\n{txt}\n```\n")
                    out_json.append({"date": d.date, "query": qname, "side": s, "trigger_row": tr, "hit_row": hit,
                                     "U": float(U[k]), "a_first": bool(tq["a_first"][k]),
                                     "surprise": float(tq["surprise"][k]), "wall_gap_s": float(d.t[hit] - d.t[tr])})
        # ---- scheduled runs: least likely same-side runs ----------------------
        rn = d.runs()
        if rn["p"].size:
            for k in np.argsort(rn["p"])[: args.top]:
                r0, r1 = int(rn["r0"][k]), int(rn["r1"][k])
                label = f"scheduled run ({'ask' if rn['ask'][k] else 'bid'} side): {int(rn['length'][k])} MOs over " \
                        f"{d.t[r1] - d.t[r0]:.1f}s, survival p={rn['p'][k]:.2e}, mirrored={bool(rn['mirrored'][k])}"
                txt = window_text(rows, r0, args.context, {r0: "   <- run start", r1: "   <- run end"})
                out_md.append(f"### {label}\n```\n{txt}\n```\n")
                out_json.append({"date": d.date, "query": "scheduled", "row": r0, "row_end": r1,
                                 "p": float(rn["p"][k]), "length": int(rn["length"][k]), "mirrored": bool(rn["mirrored"][k])})
        # ---- ping-pong alternation runs: largest summed surprise --------------
        al = d.alternations()
        if al["length"].size:
            for k in np.argsort(-al["surprise_sum"])[: args.top]:
                r0, r1 = int(al["r0"][k]), int(al["r1"][k])
                label = f"alternation run: {int(al['length'][k])} MOs flipping side every step over " \
                        f"{d.t[r1] - d.t[r0]:.2f}s, summed surprise={al['surprise_sum'][k]:.2f} nats"
                txt = window_text(rows, r0, args.context, {r0: "   <- run start", r1: "   <- run end"})
                out_md.append(f"### {label}\n```\n{txt}\n```\n")
                out_json.append({"date": d.date, "query": "alternation", "row": r0, "row_end": r1,
                                 "length": int(al["length"][k]), "surprise_sum": float(al["surprise_sum"][k])})
        # ---- clocked windows: most regular MO spacing -------------------------
        cw = d.clocked_windows()
        if cw["flag"].size:
            for k in np.argsort(cw["cv"])[: args.top]:
                r0 = int(cw["r0"][k])
                label = f"clocked window: size {cw['size'][k]:.4g} x{int(cw['n_mo'][k])}, cv={cw['cv'][k]:.3f}, " \
                        f"mean gap={cw['mean_gap'][k]:.3f}s, flagged={bool(cw['flag'][k])}"
                txt = window_text(rows, r0, args.context, {r0: "   <- window start"})
                out_md.append(f"### {label}\n```\n{txt}\n```\n")
                out_json.append({"date": d.date, "query": "clocked", "row": r0, "cv": float(cw["cv"][k]),
                                 "same": float(cw["same"][k]), "flag": bool(cw["flag"][k])})
        # ---- second-order states: most extreme per MO subset ----------------
        for sname in ("MO_b", "MO_a", "IS_b", "IS_a"):
            g, rows_idx = d.subset_gaps(sname)
            if g.size < 10:
                continue
            _, r2 = residuals(g, None)
            r2 = np.minimum(r2, np.quantile(r2, 0.999))
            st = ema(r2, GAMMAS[0])
            for tag, order in (("lowest d2 (over-regular / too early)", np.argsort(st)[: args.top]),
                               ("highest d2 (burst next to lull)", np.argsort(-st)[: args.top])):
                for k in order:
                    c = int(rows_idx[k])
                    label = f"{sname} {tag}: d2={st[k]:.2f}, last gap du={g[k]:.3f}, U'={1 - np.exp(-g[k]):.2e}"
                    txt = window_text(rows, c, args.context, {c: "   <- state extreme here"})
                    out_md.append(f"### {label}\n```\n{txt}\n```\n")
                    out_json.append({"date": d.date, "subset": sname, "kind": tag, "row": c,
                                     "d2": float(st[k]), "du": float(g[k])})
    (base / "detect" / "sequences.md").write_text("\n".join(out_md))
    (base / "detect" / "sequences.json").write_text(json.dumps(out_json, indent=1))
    print(f"wrote {base / 'detect' / 'sequences.md'} ({len(out_json)} sequences)")


if __name__ == "__main__":
    main()
