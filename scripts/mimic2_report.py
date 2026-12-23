#!/usr/bin/env python3
"""mimic2 against physics_mimic: prediction on the test split, Fano factor of
the event count in rollouts, and the field diagnostics of mimic2.

Usage: mimic2_report.py MIMIC2_ROOT [OTHER ...]

MIMIC2_ROOT holds mimic2-s<seed>/, mimic3-s<seed>/, mimic4-s<seed>/ or
mimic5-s<seed>/ task folders (ss2p2i_book.sh, arms mimic2, mimic3, mimic4 and
mimic5; mimic3 is the mimic2 decoder with centred jumps, the reference
amplitude and the click of homodyne counting; mimic4 is one emitter and one
detector per event type, mimic4_decoder.py, whose diagnostics are printed in
their own form; mimic5 is mimic3 with the sorter tied to the two sides of the
book, whose per-mode lists are printed block by block).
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
MODEL_DIRS = "mimic[0-9]*-s[0-9]*"      # task folders: mimic2-s<seed>, mimic3-s<seed>, ..., mimic6_exact-s<seed>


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


def type_names(k):
    """Names of the fixed vocabulary in its order (data_loader._fixed_bfnx_event_names)."""
    names = [f"{t}_{s}_L{l}" for t in ("LO", "CO") for s in ("b", "a") for l in range(1, 11)]
    names += ["MO_b_L1", "MO_a_L1"]
    names += [f"IS_{s}_L{l}" for s in ("b", "a") for l in range(1, 11)]
    if k == 68:
        names += ["LO_b_OUT", "LO_a_OUT", "CO_b_OUT", "CO_a_OUT", "IS_b_OUT", "IS_a_OUT"]
    return names if len(names) == k else [f"type{i}" for i in range(k)]


def quantiles(xs, nd=3):
    """Smallest value, quartiles and largest value of a list, as text."""
    v = sorted(x for x in xs if x is not None)
    if not v:
        return "-"
    pick = lambda q: v[min(len(v) - 1, int(round(q * (len(v) - 1))))]
    return " / ".join(f"{pick(q):.{nd}g}" for q in (0.0, 0.25, 0.5, 0.75, 1.0))


def print_sides_modes(c):
    """Per-mode lists of a checkpoint with the sorter "sides" (mimic5): every
    mode is even or odd under the exchange of bid and ask, and the lists are
    printed block by block, each block ordered by memory."""
    R, P = int(c.get("channel_modes", 0)), int(c.get("background_modes", 0))
    par = c.get("mode_parity", [])
    if len(par) != R + P:
        print("    sorter SIDES: no parity list in the diagnostics line")
        return
    mem, out = c.get("memories", []), c.get("energy_out_share", [])
    left = c.get("mean_left_energy", [])
    blocks = [("channel, even modes", [j for j in range(R) if par[j] > 0]),
              ("channel, odd modes", [j for j in range(R) if par[j] < 0]),
              ("background, even modes", [j for j in range(R, R + P) if par[j] > 0]),
              ("background, odd modes", [j for j in range(R, R + P) if par[j] < 0])]
    pick = lambda xs, idx: [xs[j] for j in idx] if len(xs) == R + P else []
    share = lambda idx: sum(pick(out, idx)) if len(out) == R + P else float("nan")
    print(f"    sorter SIDES: {R + P} modes, each even or odd under bid <-> ask; one reference amplitude per pair")
    print("    released energy by block: " + "   ".join(f"{name} {share(idx):.4f}" for name, idx in blocks)
          + f"   (odd modes together {c.get('odd_energy_out_share', float('nan')):.4f})")
    for name, idx in blocks:
        channel = idx and idx[0] < R
        own = [j if channel else j - R for j in idx]          # index inside the channel / background lists
        cross = c.get("channel_cross_over_self" if channel else "background_cross_over_self", [])
        print(f"    {name}")
        print(f"      memories (s)              {fmt_list(pick(mem, idx))}")
        print(f"      released energy by mode   {fmt_list(pick(out, idx))}")
        print(f"      mean |psi_j|^2 at events  {fmt_list(pick(left, idx))}")
        print(f"      cross / self              {fmt_list([cross[j] for j in own] if len(cross) > max(own, default=-1) else [])}")
        if channel:
            amp = c.get("amp_signed_mean", [])
            print(f"      signed amplitudes / alpha {fmt_list([amp[j] for j in own] if len(amp) > max(own, default=-1) else [])}")


def print_mimic4(g, tag, where, c, st):
    """Diagnostics of a mimic4 checkpoint (one emitter and one detector per type)."""
    nan = float("nan")
    k = int(c.get("emitters", 0))
    mem, ref = c.get("memories", []), c.get("reference_rates", [])
    exc, cnt = c.get("excitation", []), c.get("type_counts", [])
    print(f"  {g} {tag}  [{where}]")
    print(f"    emitters {k} (one per type, no gain)   reference rate {c.get('dark_rate', nan):.4g}/s   "
          f"data rate {c.get('data_rate', nan):.4g}/s   ceiling {c.get('ceiling', nan):.4g}/s")
    print(f"    branching ratio n {c.get('n_branch', nan):.4f} = click {c.get('n_branch_click', nan):+.4f} "
          f"+ kicks {c.get('n_branch_jump', nan):+.4f}   reference / (1 - n) {c.get('stationary_rate', nan):.4g}/s"
          f"   emitters' share of the compensator {c.get('field_share', nan):.4f}"
          f"   reference share at events {c.get('dark_share_at_events', nan):.4f}")
    print(f"    click on the emitter of the type that arrived (f = x/c after over before): f < 0 at "
          f"{c.get('click_flip_share', nan):.4f} of typed arrivals   |f| < 0.5 at {c.get('click_small_share', nan):.4f}, "
          f"|f| > 2 at {c.get('click_large_share', nan):.4f}   mean log |f| {c.get('click_mean_log_abs_factor', nan):+.3f}")
    print(f"    excitation at events, sum over emitters of x_e^2: {c.get('mean_excitation', nan):.4g} of {k}")
    print("    over the emitters: smallest / 25% / median / 75% / largest")
    print(f"      memory tau_e (s)                  {quantiles(mem)}")
    print(f"      reference rate beta_e^2 (/s)      {quantiles(ref)}")
    print(f"      reference arrivals per memory     {quantiles([a * b for a, b in zip(mem, ref)])}")
    print(f"      lowest rate of the emitter (/s)   {quantiles(c.get('rate_band_low', []))}")
    print(f"      highest rate of the emitter (/s)  {quantiles(c.get('rate_band_high', []))}")
    print(f"      excitation x_e^2 at events        {quantiles(exc)}")
    print(f"      rms kick per arrival, table       {quantiles(c.get('kick_rms_table', []))}")
    print(f"      rms kick per arrival, network     {quantiles(c.get('kick_rms_network', []))}")
    if cnt and len(cnt) == len(mem) == len(ref) == len(exc):
        names, total = type_names(len(cnt)), max(sum(cnt), 1.0)
        top = sorted(range(len(cnt)), key=lambda i: -cnt[i])[:10]
        print("    the ten most frequent types:  type, share of typed arrivals, memory (s), reference rate (/s), x_e^2 at events")
        for i in top:
            print(f"      {names[i]:<9} {cnt[i] / total:7.4f} {mem[i]:10.4g} {ref[i]:10.4g} {exc[i]:8.4f}")
    if st:
        print(f"    in its own samples: rate {st.get('rate'):.4g}/s   branching ratio {st.get('sim_n_branch'):.4f}"
              f"   largest rate {st.get('max_rate'):.4g}/s   first half / second half "
              f"{st.get('first_half_over_second_half'):.3f}   clock (kappa) {st.get('clock', nan):.4f}"
              f"   accepted proposals {st.get('accept_rate', nan):.3f}")


def print_mimic6(g, tag, where, c, st):
    """Diagnostics of a mimic6 checkpoint (colour = type: one light, a prism, a reference per colour)."""
    nan = float("nan")
    k = int(c.get("colours", 0))
    mem, ref = c.get("memories", []), c.get("reference_rates", [])
    exc, cnt = c.get("colour_excitation", []), c.get("type_counts", [])
    print(f"  {g} {tag}  [{where}]")
    print(f"    colours {k} (one per type), {len(mem)} memories each = {c.get('modes', 0)} modes   gain s {c.get('gain', nan):.5g}"
          f"   reference rate {c.get('dark_rate', nan):.4g}/s   data rate {c.get('data_rate', nan):.4g}/s")
    print(f"    branching ratio n {c.get('n_branch', nan):.4f} = click {c.get('n_branch_click', nan):+.4f} "
          f"+ kicks {c.get('n_branch_jump', nan):+.4f}   reference / (1 - n) {c.get('stationary_rate', nan):.4g}/s"
          f"   field's share of the compensator {c.get('field_share', nan):.4f}"
          f"   reference share at events {c.get('dark_share_at_events', nan):.4f}")
    print(f"    click (every colour is multiplied by f; rule {'on' if c.get('click_rule') else 'OFF'}): f < 0 at "
          f"{c.get('click_flip_share', nan):.4f} of typed arrivals   |f| < 0.5 at {c.get('click_small_share', nan):.4f}, "
          f"|f| > 2 at {c.get('click_large_share', nan):.4f}   mean log |f| {c.get('click_mean_log_abs_factor', nan):+.3f}")
    print(f"    ground amplitude at the end of a gap (1 = the references did not move it): mean |g - 1| "
          f"{c.get('ground_mean_abs_shift', nan):.4g}   |g - 1| > 0.5 at {c.get('ground_far_share', nan):.4g} of gaps, "
          f"g < 0 at {c.get('ground_flip_share', nan):.4g}")
    print(f"    energy at events {c.get('mean_left_energy', nan):.4g}   mean 1 / (1 + E) {c.get('mean_inv_norm', nan):.4f}")
    print(f"      memories (s)                      {fmt_list(mem)}")
    print(f"      mean sum_c psi_cm^2 at events     {fmt_list(c.get('memory_energy', []))}")
    print(f"      rms kick per arrival, table       {fmt_list(c.get('kick_rms_table', []))}")
    print(f"      rms kick per arrival, network     {fmt_list(c.get('kick_rms_network', []))}")
    print("    over the colours: smallest / 25% / median / 75% / largest")
    print(f"      reference rate s beta_c^2 (/s)    {quantiles(ref)}")
    print(f"      share of the norm at events       {quantiles(exc)}")
    if cnt and len(cnt) == len(ref) == len(exc):
        names, total = type_names(len(cnt)), max(sum(cnt), 1.0)
        top = sorted(range(len(cnt)), key=lambda i: -cnt[i])[:10]
        print("    the ten most frequent types:  type, share of typed arrivals, reference rate (/s), share of the norm at events")
        for i in top:
            print(f"      {names[i]:<9} {cnt[i] / total:7.4f} {ref[i]:10.4g} {exc[i]:10.4g}")
    if st:
        print(f"    in its own samples: rate {st.get('rate'):.4g}/s   branching ratio {st.get('sim_n_branch'):.4f}"
              f"   largest rate {st.get('max_rate'):.4g}/s   first half / second half "
              f"{st.get('first_half_over_second_half'):.3f}   kappa {st.get('kappa', nan):.4f}"
              f"   accepted proposals {st.get('accept_rate', nan):.3f}")


def print_mimic6_exact(g, tag, where, c, st):
    """Diagnostics of a mimic6_exact or mimic6_v4 checkpoint (mimic6 as emitters that each keep
    their own state; mimic6_v4: the kick is a drive pulse and the number of emitters is learned)."""
    nan = float("nan")
    mem, ref = c.get("memories", []), c.get("reference_rates", [])
    cnt = c.get("type_counts", [])
    print(f"  {g} {tag}  [{where}]")
    if c.get("gain_learned"):
        # mimic6_v4: the number of emitters is the learned gain s; round(s) are stored, each with the weight s / round(s)
        cap = c.get("max_emitters")
        at_cap = isinstance(cap, int) and c.get("emitters", 0) >= cap
        print(f"    gain s {c.get('gain', nan):.6g} (learned) = {c.get('emitters', 0)} stored emitters x weight "
              f"{c.get('weight', nan):.6f}   largest count allowed {cap}"
              + ("   THE COUNT IS AT ITS CAP: the weight carries the rest" if at_cap else ""))
        how = "learned"
    else:
        how = "fixed"
    print(f"    emitters {c.get('emitters', 0)} ({how}), colours {c.get('colours', 0)}, {len(mem)} memories each = "
          f"{c.get('modes', 0)} amplitudes per emitter   reference rate {c.get('dark_rate', nan):.4g}/s"
          f"   data rate {c.get('data_rate', nan):.4g}/s   one emitter clicks every {c.get('click_interval_s', nan):.4g} s")
    print(f"    branching ratio n {c.get('n_branch', nan):.4f} = click of one emitter {c.get('n_branch_click', nan):+.4f} "
          f"+ kicks to all {c.get('n_branch_jump', nan):+.4f}   reference / (1 - n) {c.get('stationary_rate', nan):.4g}/s"
          f"   field's share of the compensator {c.get('field_share', nan):.4f}"
          f"   reference share at events {c.get('dark_share_at_events', nan):.4f}")
    print(f"    probability that an emitter is excited at an arrival {c.get('excitation', nan):.4f}   the clicked one: "
          f"before {c.get('clicked_excitation', nan):.4f}, after {c.get('clicked_after', nan):.4f}"
          f"   share of the emitters that could have clicked (1 / (s sum q^2)) {c.get('participation', nan):.4f}")
    print(f"      memories (s)                         {fmt_list(mem)}")
    print(f"      mean share of an emitter's norm      {fmt_list(c.get('memory_energy', []))}")
    print(f"      rms kick per arrival                 {fmt_list(c.get('kick_rms', []))}")
    if c.get("kick_rule") == "drive pulse":
        ps = c.get("pulse_sin2")
        print("    kick: a drive pulse on every emitter (rotation by arctan |k|_S)   mean sin^2 of its angle "
              + (f"{ps:.4g}" if isinstance(ps, (int, float)) else "n/a")
              + " (the excitation one pulse gives an emitter in its ground state)")
    print("    over the colours: smallest / 25% / median / 75% / largest")
    print(f"      reference rate s beta_c^2 (/s)       {quantiles(ref)}")
    if cnt and len(cnt) == len(ref):
        names, total = type_names(len(cnt)), max(sum(cnt), 1.0)
        top = sorted(range(len(cnt)), key=lambda i: -cnt[i])[:10]
        print("    the ten most frequent types:  type, share of typed arrivals, reference rate (/s)")
        for i in top:
            print(f"      {names[i]:<9} {cnt[i] / total:7.4f} {ref[i]:10.4g}")
    if st:
        print(f"    in its own samples: rate {st.get('rate'):.4g}/s   branching ratio {st.get('sim_n_branch'):.4f}"
              f"   largest rate {st.get('max_rate'):.4g}/s   first half / second half "
              f"{st.get('first_half_over_second_half'):.3f}   kappa {st.get('kappa', nan):.4f}"
              f" = {st.get('emitters', 0)} emitters"
              + (f" x weight {st.get('weight'):.5f} (gain {st.get('gain'):.6g})" if c.get("gain_learned") and "weight" in st else "")
              + f"   accepted proposals {st.get('accept_rate', nan):.3f}")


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
    # checkpoints whose prediction metrics follow several paths of clicked emitters (mimic6_v4)
    multi = []
    for g, d in groups:
        tag = os.path.basename(d)
        gen = load(os.path.join(d, f"genuine_{tag}.json")) or {}
        if int(gen.get("label_paths") or 0) > 1:
            multi.append((g, tag, gen))
    if multi:
        print("paths of clicked emitters in the prediction metrics above (a particle filter, resampled every chunk; "
              "the metrics are those of the mixture over the paths):")
        print(f"  {'model':<10} {'checkpoint':<13} {'paths':>5} {'chunk':>6} {'sd of a chunk log w':>20} "
              f"{'log mean w - mean log w':>24} {'the same per event':>19}")
        for g, tag, gen in multi:
            print(f"  {g:<10} {tag:<13} {int(gen['label_paths']):>5} {int(gen.get('path_chunk_events') or 0):>6} "
                  f"{num(gen.get('path_sd_per_chunk'), 20, 4)} {num(gen.get('path_gap_per_chunk'), 24, 5)} "
                  f"{num(gen.get('path_gap_per_event'), 19, 7)}")
        print("  (sd over the paths of the log-likelihood of a chunk; the gap is what one path loses on average, in nats)")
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

    print("field diagnostics, per checkpoint (teacher-forced on the validation split, last epoch printed):")
    for g, d in groups:
        if g not in field_models:
            continue
        tag = os.path.basename(d)
        where, c = last_channel_line(d)
        if not c:
            print(f"  {g} {tag}: no diagnostics line in train.log")
            continue
        if c.get("model") == "mimic4":
            print_mimic4(g, tag, where, c, sim_stats(d))
            continue
        if c.get("model") == "mimic6":
            print_mimic6(g, tag, where, c, sim_stats(d))
            continue
        if c.get("model") in ("mimic6_exact", "mimic6_v4"):
            print_mimic6_exact(g, tag, where, c, sim_stats(d))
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
        if c.get("sorter") == "sides":
            print_sides_modes(c)
        else:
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
