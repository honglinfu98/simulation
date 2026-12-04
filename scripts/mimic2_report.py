#!/usr/bin/env python3
"""mimic2 against physics_mimic: prediction on the test split, Fano factor of
the event count in rollouts, and the field diagnostics of mimic2.

Usage: mimic2_report.py MIMIC2_ROOT [OTHER ...]

MIMIC2_ROOT holds mimic2-s<seed>/ or mimic3-s<seed>/ task folders
(ss2p2i_book.sh, arms mimic2 and mimic3; mimic3 is the mimic2 decoder with
centred jumps, the reference amplitude and the click of homodyne counting).
Every OTHER is a run on the same data whose rows are printed beside them:
either a physics_mimic cap sweep (run_physics_mimic_zmax.sh:
<group>/intf-full-s<seed>/, rows pm-<group>) or another root of mimic2 /
mimic3 task folders (rows under the model's name; a name already used by
MIMIC2_ROOT gets a prime).  Missing pieces are reported as such.

Rollout sets:  cal = calibrated kappa, mean over rollout seeds;  best-k and
kappa=1 = uncalibrated diagnostics of a checkpoint whose calibration failed.
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics_mimic_zmax_table import load, mean, natural, num, rollouts, status_of, summarise  # noqa: E402

SETS = (("cal", "sf_r[0-9]*"), ("best-k", "sf_bestk_r[0-9]*"), ("kappa=1", "sf_uncal_r[0-9]*"))
MODEL_DIRS = "mimic[0-9]-s[0-9]*"       # task folders of the mimic2 decoder: mimic2-s<seed>, mimic3-s<seed>


def model_of(d):
    """Model name of a task folder: its tag without the seed (mimic3-s2 -> mimic3)."""
    return re.sub(r"-s\d+$", "", os.path.basename(d.rstrip("/")))


def tasks(root, pattern):
    return sorted((d for d in glob.glob(os.path.join(root, pattern)) if os.path.isdir(d)), key=natural)


def last_channel_line(d):
    """The last CHANNEL[...] diagnostics line of train.log (validation split), as a dict."""
    found = None
    try:
        with open(os.path.join(d, "train.log")) as f:
            for line in f:
                m = re.match(r"CHANNEL\[(.*?)\] (\{.*\})\s*$", line)
                if m:
                    found = (m.group(1), m.group(2))
    except Exception:
        return None, None
    if found is None:
        return None, None
    try:
        return found[0], json.loads(found[1])
    except Exception:
        return found[0], None


def sim_stats(d):
    """Sampler statistics of the first calibrated rollout that recorded them."""
    for sub in sorted(glob.glob(os.path.join(d, "sf_r[0-9]*.log")), key=natural):
        last = None
        try:
            with open(sub) as f:
                for line in f:
                    if line.startswith("THINNING_EXACT {"):
                        last = line[len("THINNING_EXACT "):]
        except Exception:
            continue
        if last:
            try:
                return json.loads(last)
            except Exception:
                pass
    return None


def fmt_list(xs, nd=3):
    return "[" + ", ".join("-" if x is None else f"{x:.{nd}g}" for x in xs) + "]"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    groups = [(model_of(d), d) for d in tasks(root, MODEL_DIRS)]
    main_models = {g for g, _ in groups}        # the models of MIMIC2_ROOT: they set the statistic of the Fano table
    field_models = set(main_models)             # every row of the mimic2 decoder (field diagnostics are printed)
    notes = []
    for other in sys.argv[2:]:
        for g in sorted({os.path.basename(os.path.dirname(p.rstrip("/")))
                         for p in glob.glob(os.path.join(other, "*", "intf-full-s[0-9]*", ""))}, key=natural):
            groups += [(f"pm-{g}", d) for d in tasks(os.path.join(other, g), "intf-full-s[0-9]*")]
        for d in tasks(other, MODEL_DIRS):      # another run of the mimic2 decoder on the same data
            g = model_of(d)
            while g in main_models:
                g += "'"
            if g not in field_models:
                notes.append(f"{g} = the checkpoints in {other}")
            field_models.add(g)
            groups.append((g, d))
    if not groups:
        print(f"no task folders under {root}")
        return

    for n in notes:
        print(n)
    print("prediction on the test split, per checkpoint (pm-z<cap> = physics_mimic at that cap):")
    print(f"  {'model':<8} {'checkpoint':<13} {'status':<34} {'NLL':>7} {'timeNLL':>8} {'markNLL':>8} "
          f"{'KS':>6} {'mean_u':>7} {'ACC':>6} {'tMAE':>7}")
    pred = {}
    for g, d in groups:
        tag = os.path.basename(d)
        gen = load(os.path.join(d, f"genuine_{tag}.json")) or {}
        row = [gen.get(k) for k in ("overall_nll_per_event", "time_nll_per_event", "mark_nll_per_event",
                                    "time_rescaling_ks", "compensator_mean_u", "genuine_mark_accuracy",
                                    "time_mae_seconds")]
        pred.setdefault(g, []).append(row)
        print(f"  {g:<8} {tag:<13} {status_of(d)[:34]:<34} {num(row[0], 7, 3)} {num(row[1], 8, 3)} "
              f"{num(row[2], 8, 3)} {num(row[3], 6, 3)} {num(row[4], 7, 3)} {num(row[5], 6, 3)} {num(row[6], 7, 4)}")
    print()
    print("mean over checkpoints:")
    for g, rows in pred.items():
        m = [mean([r[i] for r in rows]) for i in range(7)]
        print(f"  {g:<8} {'n=' + str(sum(r[0] is not None for r in rows)):<13} {'':<34} {num(m[0], 7, 3)} "
              f"{num(m[1], 8, 3)} {num(m[2], 8, 3)} {num(m[3], 6, 3)} {num(m[4], 7, 3)} {num(m[5], 6, 3)} {num(m[6], 7, 4)}")
    print()

    # One table holds one statistic.  stylized_facts.py computes the facts
    # inside sequences of the rollout duration since 2026-12-02 (summary key
    # "statistics"); files written before that hold the pooled value.  The
    # table takes the statistic of the mimic2 rows; rows scored with the other
    # one are named below it and left out, also from the "real" row.
    rows, scales, duration = [], None, None
    for g, d in groups:
        for name, pat in SETS:
            js = rollouts(d, pat)
            if not js:
                continue
            s = summarise(js)
            scales = scales or s["scales"]
            kind = "+".join(sorted({j.get("statistics") or "pooled" for j in js}))
            rows.append((g, os.path.basename(d), name, s, kind))
            if g in main_models and duration is None:
                duration = js[0].get("rollout_duration")
    main_kind = next((r[4] for r in rows if r[0] in main_models), rows[0][4] if rows else None)
    left_out = [r for r in rows if r[4] != main_kind]
    rows = [r[:4] for r in rows if r[4] == main_kind]
    real = [r[3] for r in rows]
    if not rows:
        print("no rollouts found")
    else:
        if main_kind == "within sequence":
            what = (f"inside sequences of {duration:.0f} s" if duration else "inside sequences") \
                + " (real: consecutive pieces of the test stream)"
        else:
            what = f"{main_kind.upper()} over sequences (stylized_facts.py before 2026-12-02)"
        print(f"Fano factor of the event count in rollouts, model against real, {what}:")
        head = (f"  {'model':<8} {'checkpoint':<13} {'set':<8} {'n':>2} {'kappa':>7} {'rate':>8} "
                + " ".join(f"{'F@' + str(s) + 's':>8}" for s in scales))
        print(head)
        print("  " + "-" * (len(head) - 2))
        last = None
        for g, tag, name, s in rows:
            if g != last and last is not None:
                print()
            last = g
            print(f"  {g:<8} {tag:<13} {name:<8} {s['n']:>2} {num(s['k'], 7, 4)} {num(s['sim_rate'])} "
                  + " ".join(num(v) for v in s["model"]))
        r = [mean([s["real"][i] for s in real if len(s["real"]) > i]) for i in range(len(scales))]
        print()
        print(f"  {'real':<8} {'test split':<13} {'':<8} {'':>2} {'':>7} {num(mean([s['real_rate'] for s in real]))} "
              + " ".join(num(v) for v in r))
        print()
        print("model / real, Fano at the shortest and the longest window, and rate (calibrated sets):")
        for g, tag, name, s in rows:
            if name == "cal" and s["model"][-1] is not None and s["real"][-1]:
                print(f"  {g:<8} {tag:<13} F@{scales[0]}s {s['model'][0] / s['real'][0]:.3f}   "
                      f"F@{scales[-1]}s {s['model'][-1] / s['real'][-1]:.3f}   rate {s['sim_rate'] / s['real_rate']:.3f}")
    if left_out:
        by = {}
        for g, tag, name, _s, kind in left_out:
            by.setdefault((g, kind), []).append(f"{tag} {name}")
        print()
        print(f"left out of the Fano table (their rollouts were scored with other statistics than '{main_kind}'):")
        for (g, kind), items in by.items():
            print(f"  {g:<8} {kind}: {', '.join(items)}")
    print()

    print("field of the mimic2 decoder, per checkpoint (teacher-forced on the validation split, last epoch printed):")
    for g, d in groups:
        if g not in field_models:
            continue
        tag = os.path.basename(d)
        where, c = last_channel_line(d)
        if not c:
            print(f"  {g} {tag}: no diagnostics line in train.log")
            continue
        print(f"  {g} {tag}  [{where}]")
        print(f"    gain s {c.get('gain'):.5g}   dark rate {c.get('dark_rate'):.4g}/s   data rate {c.get('data_rate'):.4g}/s"
              f"   ceiling {c.get('ceiling'):.4g}/s")
        print(f"    branching ratio n {c.get('n_branch'):.4f}   dark / (1 - n) {c.get('stationary_rate'):.4g}/s"
              f"   field share of the compensator {c.get('field_share'):.4f}"
              f"   dark share at events {c.get('dark_share_at_events', float('nan')):.4f}")
        print(f"    mean 1 / (1 + |psi|^2) at events {c.get('mean_inv_norm'):.4f}"
              f"   channel share of the energy added {c.get('channel_energy_in_share'):.4f}")
        if c.get("click_rule"):
            # state after an arrival: the click (L_e + beta_e) Psi, factor f on every mode, then the jump (M6h)
            print(f"    click rule M6h: n from the click {c.get('n_branch_click', float('nan')):+.4f}, from the jump "
                  f"{c.get('n_branch_jump', float('nan')):+.4f}   sign reversed (f < 0) at "
                  f"{c.get('click_flip_share', float('nan')):.4f} of typed arrivals   |f| < 0.5 at "
                  f"{c.get('click_small_share', float('nan')):.4f}, |f| > 2 at {c.get('click_large_share', float('nan')):.4f}"
                  f"   mean log |f| {c.get('click_mean_log_abs_factor', float('nan')):+.3f}")
        print(f"    per-mode lists: the first {c.get('channel_modes')} entries are the channel modes, "
              f"the next {c.get('background_modes')} the background modes")
        print(f"    memories (s)              {fmt_list(c.get('memories', []))}")
        print(f"    released energy by mode   {fmt_list(c.get('energy_out_share', []))}")
        print(f"    mean |psi_j|^2 at events  {fmt_list(c.get('mean_left_energy', []))}")
        print(f"    channel cross / self      {fmt_list(c.get('channel_cross_over_self', []))}")
        print(f"    background cross / self   {fmt_list(c.get('background_cross_over_self', []))}")
        print(f"    signed amplitudes / alpha {fmt_list(c.get('amp_signed_mean', []))}")
        st = sim_stats(d)
        if st:
            print(f"    in its own samples: rate {st.get('rate'):.4g}/s   branching ratio {st.get('sim_n_branch'):.4f}"
                  f"   largest rate {st.get('max_rate'):.4g}/s   first half / second half "
                  f"{st.get('first_half_over_second_half'):.3f}")


if __name__ == "__main__":
    main()
