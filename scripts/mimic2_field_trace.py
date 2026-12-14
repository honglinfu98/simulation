#!/usr/bin/env python3
"""What the field of a mimic2 checkpoint does in its own rollouts, mode by
mode, beside what it does on the real test stream.

Input: the per-arrival trace written by stylized_facts.py --field-trace (the
field at the left limit of every simulated arrival and the jump the arrival
makes), and, with --checkpoint and --data-dir, the same quantities on the
first --real-windows windows of the test split, read with real gaps and
carried state (teacher forcing).

For each of the two streams it reports

  A  per mode: mean energy at arrivals, share of the released energy (= share
     of the field-driven arrivals), share of the energy put in, cross / self
     of the energy an arrival adds (2 psi.jump over |jump|^2), and the mean
     jump over its rms.  A jump that follows the centred rule (the jump minus
     its expected value given the past) has cross / self and mean / rms near
     zero on the model's own samples; the CENTRING line gives both for the
     channel modes and for the background modes as groups.
  B  the counts per second: quantiles, share of quiet seconds, share of the
     arrivals in the busiest seconds, Fano factors pooled and within sequence
  C  the state by activity of the second an arrival falls in: mean
     1 / (1 + |psi|^2), energy of the fast and of the slow modes, stored
     arrivals one arrival adds (its branching ratio)
  D  the same by the number of arrivals in the preceding 10 ms: energy one
     arrival adds to the background modes, its own part and the interference
     with the standing field.  Kicks that add in amplitude make the energy
     added grow with that number; centred kicks leave it flat.
  E  activity around burst seconds (count >= 10 x mean): mean count and mean
     slow-mode energy from 5 s before to 50 s after.

A sequence is one simulated rollout (600 s); the real stream is cut into
pieces of the same length.

Checkpoints with the click rule (M6h of mimic2_decoder.py, added 2026-12-03):
an arrival of type e first multiplies the whole field by
f = beta_e / (beta_e + l_e . psi) and then adds the jump, so the trace holds f
(`factor`) next to the jump.  Cross / self in A and D keeps the field at the
left limit, against which a centred jump has mean zero with or without the
click; the share of the energy put in uses the field after the click.  The
jump statistics leave out arrivals with |f| above CLICK_OK (f is recomputed
for the trace, and the jump recovered from it is unreliable where f is
large), and section A2 reports what the click itself does.

Usage:
  mimic2_field_trace.py --trace field_trace.npz [--checkpoint CKPT --data-dir DATA
      --cache-dir CACHE --max-files 7 --real-windows 2048] [--json out.json]
"""
import argparse
import json

import numpy as np

BURST_FACTOR = 10.0          # a burst second holds at least this many times the mean count
SLOW_FROM = 1.0              # "slow" modes: memory of at least this many seconds
K_WINDOW = 0.010             # section D counts the arrivals of the preceding 10 ms
CLICK_OK = 10.0              # jump statistics use arrivals whose click factor has |f| <= this


def fmt(v, w=10):
    if isinstance(v, str):
        return f"{v:>{w}}"
    if v != v:
        return f"{'nan':>{w}}"
    a = abs(v)
    if a != 0 and (a >= 1e5 or a < 1e-3):
        return f"{v:>{w}.2e}"
    return f"{v:>{w}.4g}"


def fano(x):
    m = x.mean()
    return float(x.var() / m) if m > 0 else float("nan")


def analyse(tr, label, tag):
    out = {"label": label}
    mem = np.asarray(tr["memories"], dtype=np.float64)
    R = int(tr["channel_modes"]); nf = len(mem)
    gain = float(tr["gain"]) * float(tr["kappa"]); dark = float(tr["dark"])
    T = float(tr["duration"])
    order = np.lexsort((tr["t"], tr["seq"]))
    seq = np.asarray(tr["seq"])[order].astype(np.int64)
    t = np.asarray(tr["t"], dtype=np.float64)[order]
    keep = t <= T
    seq, t = seq[keep], t[keep]
    left = np.asarray(tr["left"])[order][keep].astype(np.float64)
    jump = np.asarray(tr["jump"])[order][keep].astype(np.float64)
    n_seq = int(seq.max()) + 1 if len(seq) else 0
    M = len(t)
    print(f"\n================ {label}: {M} arrivals, {n_seq} sequences of {T:.0f} s, "
          f"rate {M / max(n_seq * T, 1e-9):.2f} ev/s, gain {gain:.5g}, dark rate {gain * dark:.4g} ev/s")
    if M < 100:
        print("too few arrivals"); return out
    gamma = 2.0 / mem
    e_left = left * left
    l2 = e_left.sum(1)
    # click rule M6h: right = f * left + jump; without it f = 1 and mid is the left limit
    fac = np.asarray(tr["factor"], dtype=np.float64)[order][keep] if "factor" in tr else None
    mid = left if fac is None else left * fac[:, None]         # field the jump is added to
    right = mid + jump
    r2 = (right * right).sum(1)
    inv = 1.0 / (1.0 + l2)
    stored = gain * (np.log1p(r2) - np.log1p(l2))              # stored arrivals this arrival adds
    used = np.ones(M, dtype=bool) if fac is None else np.abs(fac) <= CLICK_OK
    jump = np.where(used[:, None], jump, 0.0)                  # jump statistics: reliable rows only
    self_e = jump * jump
    # cross / self keeps the left limit: 2 psi(t-) . jump has mean zero for a centred jump with or
    # without the click, so it stays the centring check.  The energy the jump really adds
    # interferes with the field after the click (e_in).
    cross_e = 2.0 * left * jump
    cross_mid = 2.0 * mid * jump
    e_in = self_e + cross_mid
    rate_at = gain * ((e_left * gamma).sum(1) * inv + dark)
    # energy released per mode in the gap that ends at each arrival
    same = np.zeros(M, dtype=bool); same[1:] = seq[1:] == seq[:-1]
    gap = np.zeros(M); gap[1:] = t[1:] - t[:-1]
    prev_r = np.zeros_like(right); prev_r[1:] = right[:-1]
    lost = prev_r * prev_r * (-np.expm1(-np.outer(np.clip(gap, 0, None), gamma)))
    lost[~same] = 0.0
    out_share = lost.sum(0) / max(lost.sum(), 1e-300)
    in_share = e_in.sum(0) / e_in.sum()
    mean_j = jump[used].mean(0)
    rms_j = np.sqrt(self_e[used].mean(0))
    out.update(rate=M / (n_seq * T), mean_inv_norm=float(inv.mean()), n_branch=float(stored.mean()),
               channel_energy_in_share=float(e_in[:, :R].sum() / e_in.sum()),
               memories=mem.tolist(), energy_out_share=out_share.tolist(),
               mean_left_energy=e_left.mean(0).tolist(),
               cross_over_self=(cross_e.sum(0) / np.maximum(self_e.sum(0), 1e-300)).tolist(),
               mean_jump_over_rms=(mean_j / np.maximum(rms_j, 1e-300)).tolist())

    print(f"A  per mode   (mean 1/(1+|psi|^2) at arrivals {inv.mean():.4g}; stored arrivals per arrival "
          f"{stored.mean():.4f}; channel share of the energy put in {out['channel_energy_in_share']:.4f})")
    # sorter "sides" (mimic5): every mode is even or odd under the exchange of bid and ask
    par = np.asarray(tr["parity"], dtype=np.float64) if "parity" in tr else None
    if par is not None and len(par) == nf:
        odd = par < 0
        out["odd_energy_out_share"] = float(out_share[odd].sum())
        out["odd_energy_in_share"] = float(in_share[odd].sum())
        print(f"   sorter SIDES: odd modes release {out_share[odd].sum():.4f} of the energy and receive "
              f"{in_share[odd].sum():.4f}; mean |psi|^2 at arrivals, even {e_left[:, ~odd].sum(1).mean():.4g}, "
              f"odd {e_left[:, odd].sum(1).mean():.4g}")
    print(f"   {'mode':>12} {'memory s':>10} {'energy':>10} {'out share':>10} {'in share':>10} {'cross/self':>10} "
          f"{'mean/rms':>10}")
    for j in range(nf):
        kind = "channel" if j < R else "background"
        if par is not None and len(par) == nf:
            kind = ("ch " if j < R else "bg ") + ("even" if par[j] > 0 else "odd")
        print(f"   {kind:>12} {fmt(mem[j])} {fmt(e_left[:, j].mean())} {fmt(out_share[j])} {fmt(in_share[j])} "
              f"{fmt(cross_e[:, j].sum() / max(self_e[:, j].sum(), 1e-300))} {fmt(mean_j[j] / max(rms_j[j], 1e-300))}")

    def group(sl):
        s_self = self_e[:, sl].sum()
        return (float(cross_e[:, sl].sum() / max(s_self, 1e-300)),
                float(np.sqrt((mean_j[sl] ** 2).sum()) / max(np.sqrt(self_e[:, sl].mean(0).sum()), 1e-300)))
    ch, bg = group(slice(0, R)), group(slice(R, nf))
    out["centring"] = {"channel_cross_over_self": ch[0], "channel_mean_over_rms": ch[1],
                       "background_cross_over_self": bg[0], "background_mean_over_rms": bg[1]}
    print(f"CENTRING {tag}: channel modes cross/self {ch[0]:.4g}, |mean jump|/rms {ch[1]:.4g};  "
          f"background modes cross/self {bg[0]:.4g}, |mean jump|/rms {bg[1]:.4g}   "
          f"(both near 0 when the jumps have mean zero given the past)")

    if fac is not None:
        # ---- A2: what the click itself does (M6h), before the jump
        m2 = (mid * mid).sum(1)
        st_click = gain * (np.log1p(m2) - np.log1p(l2))        # stored arrivals the click changes
        a = np.abs(fac)
        q = np.quantile(a, [0.1, 0.5, 0.9])
        slow = mem >= SLOW_FROM
        e_slow_l = e_left[:, slow].sum(1); e_slow_m = (mid[:, slow] ** 2).sum(1)
        click = dict(flip_share=float((fac < 0).mean()), small_share=float((a < 0.5).mean()),
                     near_one_share=float(((fac > 0.9) & (fac < 1.1)).mean()), large_share=float((a > 2.0).mean()),
                     left_out_share=float(1.0 - used.mean()), abs_factor_quantiles=q.tolist(),
                     mean_log_abs_factor=float(np.log(np.maximum(a, 1e-300)).mean()),
                     n_branch_click=float(st_click.mean()), n_branch_jump=float((stored - st_click).mean()),
                     slow_energy_before=float(e_slow_l.mean()), slow_energy_after=float(e_slow_m.mean()),
                     channel_cross_after_click_over_self=float(cross_mid[:, :R].sum() / max(self_e[:, :R].sum(), 1e-300)),
                     background_cross_after_click_over_self=float(cross_mid[:, R:].sum() / max(self_e[:, R:].sum(), 1e-300)))
        out["click"] = click
        print(f"A2 the click before the jump (factor f = beta_e / (beta_e + l_e.psi) on every mode)")
        print(f"   |f| 10 / 50 / 90%: {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g};  mean log |f| {click['mean_log_abs_factor']:.3f}")
        print(f"   share of arrivals with f < 0 (every mode changes sign) {click['flip_share']:.4f};  |f| < 0.5 "
              f"{click['small_share']:.4f};  0.9 < f < 1.1 {click['near_one_share']:.4f};  |f| > 2 {click['large_share']:.4f};  "
              f"|f| > {CLICK_OK:g} (left out of the jump statistics) {click['left_out_share']:.4f}")
        print(f"   stored arrivals per arrival: click {click['n_branch_click']:+.4f}, jump {click['n_branch_jump']:+.4f}, "
              f"together {stored.mean():+.4f};  energy of the slow modes before / after the click "
              f"{fmt(click['slow_energy_before']).strip()} / {fmt(click['slow_energy_after']).strip()}")
        print(f"   jump against the field after the click, cross / self: channel "
              f"{click['channel_cross_after_click_over_self']:.4g}, background "
              f"{click['background_cross_after_click_over_self']:.4g}   (need not be 0: the factor and the jump "
              f"both depend on the type)")
        print(f"CLICK {tag}: sign reversed at {click['flip_share']:.4f} of arrivals, median |f| {q[1]:.3g}, "
              f"stored arrivals per arrival {click['n_branch_click']:+.4f} from the click and "
              f"{click['n_branch_jump']:+.4f} from the jump")

    # ---- B: counts per second
    nT = int(T)
    sec = np.minimum(t.astype(np.int64), nT - 1)
    cnt = np.zeros((n_seq, nT)); np.add.at(cnt, (seq, sec), 1.0)
    flat = cnt.ravel(); mean_c = flat.mean()
    srt = np.sort(flat)[::-1]; cs = np.cumsum(srt) / srt.sum()
    qs = [0, 5, 25, 50, 75, 95, 99, 99.9, 100]
    qv = np.percentile(flat, qs)
    print(f"B  counts per second: mean {mean_c:.2f}")
    print("   quantile " + " ".join(f"{q:>8}%" for q in qs))
    print("   count    " + " ".join(f"{v:>9.1f}" for v in qv))
    top1 = float(cs[max(int(0.01 * len(srt)) - 1, 0)]); top5 = float(cs[max(int(0.05 * len(srt)) - 1, 0)])
    quiet = float((flat < 0.1 * mean_c).mean()); burst_share = float((flat >= BURST_FACTOR * mean_c).mean())
    print(f"   seconds below 0.1 x mean: {quiet:.4f}   seconds at or above {BURST_FACTOR:.0f} x mean: {burst_share:.4f}"
          f"   arrivals in the busiest 1% of seconds: {top1:.4f}, in the busiest 5%: {top5:.4f}")
    fan = {}
    print(f"   {'window':>8} {'Fano pooled':>12} {'Fano within':>12}")
    for m in (1, 2, 5, 10, 20, 50):
        x = cnt[:, :(nT // m) * m].reshape(n_seq, -1, m).sum(2)
        within = float(x.var(axis=1, ddof=1).mean() / x.mean()) if x.shape[1] > 1 else float("nan")
        fan[m] = (fano(x), within)
        print(f"   {str(m) + ' s':>8} {fan[m][0]:>12.1f} {within:>12.1f}")
    out.update(count_quantiles=dict(zip(map(str, qs), qv.tolist())), quiet_share=quiet, burst_second_share=burst_share,
               arrivals_in_top1pct_seconds=top1, arrivals_in_top5pct_seconds=top5,
               fano={str(m): {"pooled": a, "within": b} for m, (a, b) in fan.items()})

    # ---- C: state by the activity of the arrival's own second
    own = cnt[seq, sec]
    fast = e_left[:, mem < SLOW_FROM].sum(1); slow = e_left[:, mem >= SLOW_FROM].sum(1)
    edges = [0, 0.1, 0.5, 2.0, BURST_FACTOR, np.inf]
    print(f"C  state at arrivals by the count of their second (in units of the mean count {mean_c:.1f})")
    print(f"   {'count / mean':>14} {'seconds':>9} {'arrivals':>9} {'1/(1+E)':>10} {'E fast':>10} {'E slow':>10} "
          f"{'stored/arr':>10} {'rate ev/s':>10}")
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        msk = (own >= lo * mean_c) & (own < hi * mean_c)
        smsk = (flat >= lo * mean_c) & (flat < hi * mean_c)
        if not msk.any():
            continue
        row = dict(lo=lo, hi=hi if np.isfinite(hi) else None, seconds=float(smsk.mean()), arrivals=float(msk.mean()),
                   inv_norm=float(inv[msk].mean()), e_fast=float(fast[msk].mean()), e_slow=float(slow[msk].mean()),
                   stored=float(stored[msk].mean()), rate=float(rate_at[msk].mean()))
        rows.append(row)
        print(f"   {f'{lo:g} to {hi:g}':>14} {row['seconds']:>9.4f} {row['arrivals']:>9.4f} {fmt(row['inv_norm'])} "
              f"{fmt(row['e_fast'])} {fmt(row['e_slow'])} {fmt(row['stored'])} {fmt(row['rate'])}")
    out["by_activity"] = rows

    # ---- D: by the number of arrivals in the preceding 10 ms
    key = seq.astype(np.float64) * (4.0 * T + 10.0) + t
    k_prev = np.arange(M) - np.searchsorted(key, key - K_WINDOW, side="left")
    bg_self = self_e[:, R:].sum(1); bg_cross = cross_e[:, R:].sum(1)
    ch_self = self_e[:, :R].sum(1); ch_cross = cross_e[:, :R].sum(1)
    print(f"D  energy one arrival adds, by the number of arrivals in the preceding {K_WINDOW * 1e3:.0f} ms")
    print(f"   {'earlier':>10} {'arrivals':>9} {'bg own':>10} {'bg interf':>10} {'ch own':>10} {'ch interf':>10} "
          f"{'1/(1+E)':>10} {'stored/arr':>10}")
    rows = []
    for lo, hi in ((0, 1), (1, 3), (3, 10), (10, 30), (30, 100), (100, 300), (300, 10 ** 9)):
        msk = (k_prev >= lo) & (k_prev < hi)
        if not msk.any():
            continue
        row = dict(lo=lo, hi=hi, arrivals=float(msk.mean()), bg_self=float(bg_self[msk].mean()),
                   bg_cross=float(bg_cross[msk].mean()), ch_self=float(ch_self[msk].mean()),
                   ch_cross=float(ch_cross[msk].mean()), inv_norm=float(inv[msk].mean()),
                   stored=float(stored[msk].mean()))
        rows.append(row)
        name = f"{lo}" if hi == lo + 1 else (f"{lo}+" if hi >= 10 ** 9 else f"{lo}-{hi - 1}")
        print(f"   {name:>10} {row['arrivals']:>9.4f} {fmt(row['bg_self'])} {fmt(row['bg_cross'])} {fmt(row['ch_self'])} "
              f"{fmt(row['ch_cross'])} {fmt(row['inv_norm'])} {fmt(row['stored'])}")
    out["by_recent_arrivals"] = rows

    # ---- E: around burst seconds
    slow_sum = np.zeros((n_seq, nT)); np.add.at(slow_sum, (seq, sec), slow)
    slow_sec = np.where(cnt > 0, slow_sum / np.maximum(cnt, 1), np.nan)
    b_seq, b_sec = np.nonzero(cnt >= BURST_FACTOR * mean_c)
    lags = [-5, -2, -1, 0, 1, 2, 5, 10, 20, 50]
    print(f"E  around the {len(b_seq)} burst seconds (count >= {BURST_FACTOR:.0f} x mean): count / mean and slow-mode energy")
    rows = []
    if len(b_seq):
        print("   lag s      " + " ".join(f"{g:>9}" for g in lags))
        cl, sl = [], []
        for g in lags:
            s2 = b_sec + g
            ok = (s2 >= 0) & (s2 < nT)
            cl.append(float(cnt[b_seq[ok], s2[ok]].mean() / mean_c) if ok.any() else float("nan"))
            v = slow_sec[b_seq[ok], s2[ok]] if ok.any() else np.array([np.nan])
            sl.append(float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"))
            rows.append(dict(lag=g, count_over_mean=cl[-1], slow_energy=sl[-1]))
        print("   count/mean " + " ".join(fmt(v, 9) for v in cl))
        print("   E slow     " + " ".join(fmt(v, 9) for v in sl))
        print(f"   slow-mode energy over all seconds with arrivals: mean {np.nanmean(slow_sec):.4g}")
    out["around_bursts"] = rows
    return out


def real_trace(args):
    """The same per-arrival quantities on the real test stream (teacher forcing, carried state)."""
    import torch
    from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
    from volume_set_mtpp.training.data_loader import create_bfnx_dataloaders, resolve_split
    from volume_set_mtpp.evaluation.stylized_facts import _packed_to_old
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ck["config"]
    dl = dict(num_workers=0)
    if args.cache_dir:
        dl["cache_dir"] = args.cache_dir
    dl.update(resolve_split(cfg, None, None))
    _tr, _va, test_loader, em = create_bfnx_dataloaders(args.data_dir, 64, args.seq_length, args.seq_length,
                                                        args.max_files, **dl)
    em = ck.get("event_mapping", em)
    model = create_volume_set_mtpp(em.num_events, cfg, device, use_volume=cfg.get("use_volume", True),
                                   intensity_type=cfg.get("intensity_type", "dynamic"))
    model.load_state_dict(ck["model_state_dict"]); model.to(device); model.eval()
    dec = model.decoder
    print(f"checkpoint {args.checkpoint}: background kicks "
          f"{'CENTRED (M6c)' if getattr(dec, 'bg_centre', False) else 'as built (M6, not centred)'}; "
          f"channel jumps centred (M6); type rates "
          f"{'M3h (reference amplitude, dark counts beta_e^2)' if getattr(dec, 'reference', False) else 'M3 (dark counts d_e)'}")
    ds = test_loader.dataset
    starts = ds.starts.tolist()
    n_contig = 1
    while n_contig < len(starts) and starts[n_contig] - starts[n_contig - 1] == args.seq_length:
        n_contig += 1
    W = min(args.real_windows, n_contig)
    nf = int(dec.n)
    click = bool(getattr(dec, "backaction", False))
    print(f"state after an arrival: {'M6h, the click (L_e + beta_e) Psi and then the jump' if click else 'the jump only'}")
    lefts, jumps, gaps, types, facs = [], [], [], [], []
    carry = None
    with torch.no_grad():
        for w in range(W):
            item = ds[w]
            marks = item["input_marks"].float().unsqueeze(0).to(device)
            dts = dec.snap_gaps(item["input_times"].double().clamp_min(0.0).unsqueeze(0).to(device))
            old = None if carry is None else _packed_to_old(dec, carry)
            right, left = dec.get_states_and_event_left_states(marks, torch.cumsum(dts, dim=1).float(),
                                                               old_states=old, gaps=dts)
            carry = right[:, -1]
            lf = left[0, :, -nf:]
            typ = marks[0].argmax(-1)
            lefts.append(lf.float().cpu())
            if click:
                # f recomputed from the left limit as returned (the decoder's own precision
                # inside the window is wider); untyped arrivals leave the field in place
                fac = dec.click_factors(lf, typ)
                fac = torch.where(marks[0].sum(-1) > 0, fac, torch.ones_like(fac))
                facs.append(fac.double().cpu())
                jumps.append((right[0, 1:, -nf:].to(fac.dtype) - fac.unsqueeze(-1) * lf.to(fac.dtype)).float().cpu())
            else:
                jumps.append((right[0, 1:, -nf:] - lf).float().cpu())
            gaps.append(dts[0].double().cpu()); types.append(typ.cpu())
    t = torch.cat(gaps).cumsum(0).numpy()
    T = float(args.piece)
    seq = np.floor(t / T).astype(np.int64)
    full = seq < int(t[-1] // T)                      # whole pieces only
    out = dict(seq=seq[full], t=(t - seq * T)[full], type=torch.cat(types).numpy()[full],
               left=torch.cat(lefts).numpy()[full], jump=torch.cat(jumps).numpy()[full],
               memories=(1.0 / dec.omega).double().cpu().numpy(), channel_modes=int(dec.R),
               gain=float(dec.gain()), dark=float(dec.dark().sum()), kappa=1.0, duration=T)
    if click:
        out["factor"] = torch.cat(facs).numpy()[full]
    if getattr(dec, "sorter", "free") == "sides":
        out["parity"] = dec.mode_parity.double().cpu().numpy()
    return out, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="", help="npz written by stylized_facts.py --field-trace")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--max-files", type=int, default=7)
    ap.add_argument("--seq-length", type=int, default=1024)
    ap.add_argument("--real-windows", type=int, default=2048)
    ap.add_argument("--piece", type=float, default=600.0, help="length of the pieces the real stream is cut into, s")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    res = {}
    if args.checkpoint and args.data_dir:
        tr, W = real_trace(args)
        res["real"] = analyse(tr, f"REAL test stream, first {W} windows, model state under teacher forcing", "real")
        del tr
    if args.trace:
        z = np.load(args.trace)
        tr = {k: z[k] for k in z.files}
        g = int(tr.get("groups", 1))
        res["simulated"] = analyse(tr, f"SIMULATED rollouts ({g} rollout seeds in one batch, kappa {float(tr['kappa']):.4g})",
                                   "simulated")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    print("\nFIELD_TRACE_REPORT_DONE")


if __name__ == "__main__":
    main()
