#!/usr/bin/env python3
"""Per-checkpoint summary of the interference-channel run (ss2p2i_cbse.sh).

Reads ROOT/<arm>-s<seed>/ and prints, for every checkpoint found:
  prediction   streaming test metrics (genuine_<tag>.json)
  selection    best validation loss, test loss (carried state)
  channel      last validation-epoch diagnostics on REAL data: time-averaged
               Z_r^2 and D_r, their ratio minus one (zero in expectation when
               marks follow the mark head), the self-term branching n_q
  simulation   calibration constant, simulated vs real rate, Fano factor at
               1 / 2 / 5 / 10 / 20 / 50 s (model and real, equal durations),
               thinning acceptance, cross/self ratio in the model's own samples
Missing pieces are reported as such; nothing is required.

Usage: ss2p2i_summary.py ROOT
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


def fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(fmt(v, nd) for v in x) + "]"
    try:
        return f"{float(x):.{nd}g}"
    except Exception:
        return str(x)


def last_channel_line(train_log, tag="Val"):
    best = None
    try:
        with open(train_log) as f:
            for line in f:
                m = re.match(r"CHANNEL\[%s epoch (\d+)\] (\{.*\})" % tag, line.strip())
                if m:
                    best = (int(m.group(1)), json.loads(m.group(2)))
    except Exception:
        return None
    return best


def sf_block(path):
    d = load(path)
    if d is None:
        return None
    h = d.get("headline", {})
    fano = h.get("F5 Fano at scales", {})
    rate = h.get("F0 mean event rate (ev/s)", {})
    return {"k": d.get("rate_scale_k"), "mode": d.get("intf_mode"),
            "rate_model": rate.get("model"), "rate_real": rate.get("real"),
            "fano_model": fano.get("model"), "fano_real": fano.get("real"),
            "thin": d.get("thinning_stats") or {}}


def main():
    root = sys.argv[1]
    dirs = sorted(d for d in glob.glob(os.path.join(root, "*-s[0-9]*")) if os.path.isdir(d))
    if not dirs:
        print(f"no checkpoints under {root}")
        return 1
    print(f"ROOT {root}")
    print("Fano scales (s): 1, 2, 5, 10, 20, 50")
    for d in dirs:
        tag = os.path.basename(d)
        print(f"\n== {tag}")
        g = load(os.path.join(d, f"genuine_{tag}.json"))
        if g:
            print("  prediction   timeNLL %s  markNLL %s  mean_u %s  KS %s  acc %s  (n=%s)" % (
                fmt(g.get("time_nll_per_event"), 5), fmt(g.get("mark_nll_per_event"), 5),
                fmt(g.get("compensator_mean_u"), 4), fmt(g.get("time_rescaling_ks"), 3),
                fmt(g.get("genuine_mark_accuracy"), 4), g.get("n_genuine_events")))
        else:
            print("  prediction   missing")
        t = load(os.path.join(d, "train", "test_results.json"))
        if t:
            print("  selection    best val loss %s  test loss %s" % (
                fmt(t.get("best_val_loss"), 7), fmt(t.get("test_loss"), 7)))
        ch = last_channel_line(os.path.join(d, "train.log"))
        if ch:
            ep, c = ch
            print("  channel      (val, epoch %d, read as '%s') E[Z^2] %s  E[D] %s  cross/self %s" % (
                ep, c.get("mode"), fmt(c.get("z2")), fmt(c.get("d")), fmt(c.get("cross_over_self"))))
            print("               n_q %s  n_q_eff %s  mean slope %s  capped %s  amplitudes/alpha (signed types) %s" % (
                fmt(c.get("n_q")), fmt(c.get("n_q_eff")), fmt(c.get("mean_slope")),
                fmt(c.get("capped_fraction")), fmt(c.get("amp_signed_mean"))))
        for sub in sorted(glob.glob(os.path.join(d, "sf_*r[0-9]*"))):
            if not os.path.isdir(sub):
                continue
            s = sf_block(os.path.join(sub, f"stylized_facts_{tag}.json"))
            name = os.path.basename(sub)
            if s is None:
                print(f"  {name:12s} missing")
                continue
            th = s["thin"]
            print("  %-12s k %s  rate %s (real %s)  Fano model %s" % (
                name, fmt(s["k"], 4), fmt(s["rate_model"], 4), fmt(s["rate_real"], 4), fmt(s["fano_model"])))
            print("  %-12s %s Fano real  %s" % ("", " " * 38, fmt(s["fano_real"])))
            if th:
                print("  %-12s accept %s  max rate/ceiling %s  gaps > 200 proposals %s  burn-in %s s  "
                      "arrivals 1st half / 2nd half %s  (read as '%s')" % (
                    "", fmt(th.get("accept_rate")), fmt(th.get("max_rate_over_ceiling"), 4),
                    th.get("gaps_over_200_proposals"), fmt(th.get("burn_in")),
                    fmt(th.get("first_half_over_second_half"), 4), s["mode"]))
                if th.get("sim_z2") is not None:
                    print("  %-12s in the model's own samples: E[Z^2] %s  E[D] %s  cross/self %s" % (
                        "", fmt(th.get("sim_z2")), fmt(th.get("sim_d")), fmt(th.get("sim_cross_over_self"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
