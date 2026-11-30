#!/usr/bin/env python3
"""One table across the caps of the physics_mimic cap sweep
(run_physics_mimic_zmax.sh).

Reads EXP/<group>/intf-full-s<seed>/ for every group (z6, z10, z14, ...) and
prints one row per rollout set found:
  cal       rollouts at the calibrated kappa (sf_r1..3, mean over rollout seeds)
  best-k    calibration failed; one rollout at the probed kappa closest to the
            target (sf_bestk_r1).  Not a calibrated result.
  kappa=1   calibration failed and no probe was available (sf_uncal_r1)
  selfread  same checkpoint, channel read as its self terms, recalibrated
with the simulated and real event rate and the Fano factor at each window.
Missing pieces are reported as such; nothing is required.

Usage: physics_mimic_zmax_table.py EXP
"""
import glob
import json
import os
import re
import sys


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def num(x, w=8, nd=1):
    return f"{'-':>{w}}" if x is None else f"{x:>{w}.{nd}f}"


def natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def status_of(d):
    last = None
    try:
        with open(os.path.join(d, "master.log")) as f:
            for line in f:
                if line.startswith("DONE"):
                    last = line.strip()
    except Exception:
        return "no master.log"
    if last is None:
        return "no DONE line (running, or stopped by the time limit)"
    m = re.search(r"STATUS=(\d+)(?: stage=(\S+))?", last)
    if not m:
        return "DONE (status unreadable)"
    return "ok" if m.group(1) == "0" else f"failed at {m.group(2) or '?'}"


def rollouts(d, pattern):
    out = []
    for sub in sorted(glob.glob(os.path.join(d, pattern)), key=natural):
        if not os.path.isdir(sub):
            continue
        for jp in glob.glob(os.path.join(sub, "stylized_facts_*.json")):
            j = load(jp)
            if j is not None:
                out.append(j)
    return out


def summarise(js):
    """Mean over the rollouts of one set: kappa, rates, Fano by window."""
    scales = js[0]["facts_real"]["f4_scales"]

    def col(side, i):
        return mean([j[side]["f5_fano_vs_scale"][i] for j in js
                     if len(j[side].get("f5_fano_vs_scale", [])) > i])

    rate = "F0 mean event rate (ev/s)"
    return {
        "n": len(js),
        "k": mean([j.get("rate_scale_k") for j in js]),
        "sim_rate": mean([j["headline"][rate]["model"] for j in js]),
        "real_rate": mean([j["headline"][rate]["real"] for j in js]),
        "scales": scales,
        "model": [col("facts_model", i) for i in range(len(scales))],
        "real": [col("facts_real", i) for i in range(len(scales))],
    }


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    exp = sys.argv[1]
    groups = sorted({os.path.basename(os.path.dirname(os.path.dirname(p)))
                     for p in glob.glob(os.path.join(exp, "*", "intf-full-s[0-9]*", ""))}, key=natural)
    if not groups:
        print(f"no <group>/intf-full-s<seed> folders under {exp}")
        return
    sets = (("cal", "sf_r[0-9]*"), ("best-k", "sf_bestk_r[0-9]*"),
            ("kappa=1", "sf_uncal_r[0-9]*"), ("selfread", "sf_selfread_r[0-9]*"))
    rows, real_rows, scales = [], {}, None
    print("physics_mimic cap sweep: Fano factor of the event count, model against real")
    print("(cal = calibrated kappa, mean over rollout seeds; best-k and kappa=1 are uncalibrated")
    print(" diagnostics of a checkpoint whose calibration failed; selfread = cross terms off)")
    print()
    print("task status and prediction on the test split:")
    for g in groups:
        for d in sorted(glob.glob(os.path.join(exp, g, "intf-full-s[0-9]*")), key=natural):
            tag = os.path.basename(d)
            gen = load(os.path.join(d, f"genuine_{tag}.json")) or {}
            print(f"  {g:<5} {tag:<13} {status_of(d):<52} "
                  f"NLL {num(gen.get('overall_nll_per_event'), 7, 3)}  "
                  f"timeNLL {num(gen.get('time_nll_per_event'), 7, 3)}  "
                  f"KS {num(gen.get('time_rescaling_ks'), 6, 3)}  "
                  f"mean_u {num(gen.get('compensator_mean_u'), 6, 3)}")
            for name, pat in sets:
                js = rollouts(d, pat)
                if not js:
                    continue
                s = summarise(js)
                scales = scales or s["scales"]
                rows.append((g, tag, name, s))
                real_rows.setdefault(g, []).append(s)
    print()
    if not rows:
        print("no rollouts found")
        return
    head = (f"{'cap':<5} {'checkpoint':<13} {'set':<9} {'n':>2} {'kappa':>7} {'rate':>8} "
            + " ".join(f"{'F@' + str(s) + 's':>8}" for s in scales))
    print(head)
    print("-" * len(head))
    last_g = None
    for g, tag, name, s in rows:
        if g != last_g and last_g is not None:
            print()
        last_g = g
        print(f"{g:<5} {tag:<13} {name:<9} {s['n']:>2} {num(s['k'], 7, 4)} {num(s['sim_rate'])} "
              + " ".join(num(v) for v in s["model"]))
    print()
    for g in groups:
        ss = real_rows.get(g)
        if not ss:
            continue
        real = [mean([s["real"][i] for s in ss if len(s["real"]) > i]) for i in range(len(scales))]
        print(f"{g:<5} {'real data':<13} {'':<9} {'':>2} {'':>7} {num(mean([s['real_rate'] for s in ss]))} "
              + " ".join(num(v) for v in real))
    print()
    print("model / real at the longest window (calibrated sets only):")
    for g, tag, name, s in rows:
        if name == "cal" and s["model"][-1] is not None and s["real"][-1]:
            print(f"  {g:<5} {tag:<13} {s['model'][-1] / s['real'][-1]:.3f}  "
                  f"(rate model / real {s['sim_rate'] / s['real_rate']:.3f})")


if __name__ == "__main__":
    main()
