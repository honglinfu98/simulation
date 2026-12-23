"""Genuine-event prediction metrics for any VolumeSetMTPP checkpoint, computed
CONSISTENTLY so models with different mark heads are comparable.

The gmni-marks data is one-mark-or-empty per slot (~33% empty, 0% multi).  The
comparable mark metric is therefore over GENUINE events only:
  - top-1 mark accuracy: argmax(mark logits) == true mark, on non-empty targets
  - mark perplexity: exp(mean -log p(true mark)) over non-empty targets,
    where p is softmax(logits) for BOTH bernoulli and categorical heads (the
    mark *ranking* is what we score, head-agnostic).
Empty-target positions are excluded identically for every model, so the number
is head-agnostic and fair across the whole comparison.
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from volume_set_mtpp.training.data_loader import (
    create_bfnx_dataloaders, StatefulBFNXLoader, resolve_split)
from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
from volume_set_mtpp.evaluation.world_model_diagnostics import (
    _total_intensity_at_dts, _compensator_at, _survival_quadrature)


def _stream_old_states(decoder, right_last: torch.Tensor):
    """Convert the last packed right state into the decoder's old_states form.

    S2P2-family 'output' readout packs [L layer states | L-1 held anchors]:
    restore layer states [B, L, H]. NHP's packed 6H state passes through; PTP's
    flat state passes through. LSTM carries its (h, c) tuple via
    decoder._last_carry (stashed by get_states). Decoders with no recurrent
    state (SAHP) return None -- scored per fresh chunk (fixed context), still
    on every event.
    """
    if hasattr(decoder, "_initial_layer_states"):
        L, H = decoder.num_layers, decoder.recurrent_hidden_size
        if right_last.shape[-1] == (2 * L - 1) * H:
            return right_last[:, :L * H].reshape(right_last.shape[0], L, H)
        return right_last
    if getattr(decoder, "is_ptp", False):
        return right_last
    if hasattr(decoder, "decay") and hasattr(decoder, "recurrence"):   # NHP packed 6H
        return right_last
    if hasattr(decoder, "init_carry"):                                 # LSTM (h, c)
        return getattr(decoder, "_last_carry", None)
    return None


def _states(decoder, im, ts, it, old=None):
    """Right and event-left states of a chunk with gaps `it`.  A decoder that
    reads gaps directly (mimic2) is given them; `it` must then already be
    snapped to the feed's clock tick (_snap)."""
    if getattr(decoder, "takes_gaps", False):
        return decoder.get_states_and_event_left_states(im, ts, old_states=old, gaps=it)
    return decoder.get_states_and_event_left_states(im, ts, old_states=old)


def _snap(decoder, it):
    return decoder.snap_gaps(it) if hasattr(decoder, "snap_gaps") else it


def _closed_gap_metrics(decoder, right, it, dt_horizon: float, dt_grid: int, dt_grid_min: float,
                        rows: int = 128):
    """Per-gap compensator and E[dt] for a decoder with a closed-form
    compensator (mimic2).  right [B, N, D]: the right state every gap starts
    from; it [B, N]: the realised gaps.

    The compensator of the realised gap is exact.  E[dt] = int_0^inf S(u) du
    with S = exp(-Lambda): Lambda is exact at every grid point (no backbone
    query: between arrivals the rate depends on the field only), the integral
    is a trapezoid on a log grid that starts at min(dt_grid_min, 1e-7) s, and
    the tail beyond the horizon is S / lambda at the horizon, as in the grid
    evaluator.  Returns (u [B, N], e_dt [B, N] or None when dt_grid <= 0).
    """
    u = decoder.closed_gap_compensators(right, it)
    if dt_grid <= 0:
        return u, None
    B, N = it.shape
    w = torch.float32 if it.device.type == "mps" else torch.float64
    grid = torch.logspace(math.log10(min(dt_grid_min, 1e-7)), math.log10(dt_horizon),
                          max(int(dt_grid), 96), device=it.device, dtype=w)
    widths = grid[1:] - grid[:-1]
    e_dt = torch.zeros(B, N, device=it.device, dtype=w)
    for a in range(0, N, rows):
        r = right[:, a:a + rows]
        g = grid.view(1, 1, -1).expand(B, r.shape[1], -1)
        Lam = decoder.closed_gap_compensators(r.unsqueeze(2), g).to(w)           # [B, n, G]
        surv = torch.exp(-Lam)
        lam_end = decoder.field_rate(decoder.field_from_right(r, g[:, :, -1:]))[..., 0].to(w)
        e = 0.5 * grid[0] * (1.0 + surv[..., 0]) + (0.5 * (surv[..., 1:] + surv[..., :-1]) * widths).sum(dim=-1)
        e_dt[:, a:a + rows] = (e + surv[..., -1] / lam_end).clamp(min=1e-6, max=2.0 * dt_horizon)
    return u, e_dt.to(it.dtype)


def _chunk_batch(td, mk, zones, t: int, chunk_events: int, K: int, device):
    """Chunk `t` of every lane: marks [B, N, K], gaps [B, N], valid [B, N]."""
    Bz = len(zones)
    im = torch.zeros(Bz, chunk_events, K, device=device)
    it = torch.zeros(Bz, chunk_events, device=device)
    valid = torch.zeros(Bz, chunk_events, dtype=torch.bool, device=device)
    for z, (lo, hi) in enumerate(zones):
        a = lo + t * chunk_events
        b = min(a + chunk_events, hi)
        if a >= b:
            continue
        n = b - a
        im[z, :n] = mk[a:b].to(device)
        it[z, :n] = td[a:b].to(device)
        valid[z, :n] = True
    return im, it, valid


def _carry_after_chunk(decoder, states, valid):
    """The state handed to the next chunk: the right state after the last
    VALID position of every lane, in the decoder's old_states form."""
    last_idx = valid.long().cumsum(dim=1).argmax(dim=1)                # [B]
    packed_last = states.gather(
        1, (last_idx + 1).view(-1, 1, 1).expand(-1, 1, states.shape[-1])).squeeze(1)
    return _stream_old_states(decoder, packed_last.detach())


def _split_zone(lo: int, hi: int, chunk_events: int, n_seg: int):
    """Cut the zone [lo, hi) into up to `n_seg` contiguous segments that start
    a whole number of chunks after `lo`, so every segment is walked in exactly
    the chunks of the one-lane walk.  Returns [(seg_lo, seg_hi, first_chunk)]."""
    n_chunks = (hi - lo + chunk_events - 1) // chunk_events
    n_seg = max(1, min(int(n_seg), n_chunks))
    cuts = sorted({(i * n_chunks) // n_seg for i in range(n_seg)}) + [n_chunks]
    return [(lo + cuts[i] * chunk_events, min(lo + cuts[i + 1] * chunk_events, hi), cuts[i])
            for i in range(len(cuts) - 1)]


def _carried_into_chunks(decoder, td, mk, zones, want, chunk_events: int, K: int, device):
    """State carried into chunk c of zone z, for every (z, c) in `want`.

    One pass over the zones as lanes that computes the states only, with the
    carry rule of the scoring loop, so a segment that starts at chunk c is
    given exactly the state the one-lane walk has there.  Returns
    {(z, c): state}, or None for a decoder whose carried state is not a
    per-lane tensor (LSTM carry, no recurrent state)."""
    out, carried = {}, None
    last = max(c for _, c in want)
    with torch.no_grad():
        for t in range(last):
            im, it, valid = _chunk_batch(td, mk, zones, t, chunk_events, K, device)
            it = _snap(decoder, it)
            states, _ = _states(decoder, im, torch.cumsum(it, dim=1), it, carried if t > 0 else None)
            carried = _carry_after_chunk(decoder, states, valid)
            if not torch.is_tensor(carried) or carried.shape[0] != len(zones):
                return None
            for z in range(len(zones)):
                if (z, t + 1) in want:
                    out[(z, t + 1)] = carried[z].clone()
    return out


def _first_chunk_states(decoder, im, ts, init, it=None):
    """States of the first chunk when lanes start differently: init[i] is None
    for a cold start (a genuine segment beginning) or the state carried into
    lane i.  Cold and warm lanes are run as two groups and put back in lane
    order."""
    if it is not None and getattr(decoder, "takes_gaps", False):
        out_s = out_l = None
        for idx in ([i for i, s in enumerate(init) if s is None], [i for i, s in enumerate(init) if s is not None]):
            if not idx:
                continue
            ii = torch.tensor(idx, device=im.device)
            old = None if init[idx[0]] is None else torch.stack([init[i] for i in idx]).to(im.device)
            s, l = _states(decoder, im[ii], ts[ii], it[ii], old)
            if out_s is None:
                out_s = s.new_zeros((im.shape[0],) + tuple(s.shape[1:]))
                out_l = l.new_zeros((im.shape[0],) + tuple(l.shape[1:]))
            out_s[ii] = s
            out_l[ii] = l
        return out_s, out_l
    if all(s is None for s in init):
        return decoder.get_states_and_event_left_states(im, ts, old_states=None)
    out_s = out_l = None
    cold = [i for i, s in enumerate(init) if s is None]
    warm = [i for i, s in enumerate(init) if s is not None]
    for idx in (cold, warm):
        if not idx:
            continue
        ii = torch.tensor(idx, device=im.device)
        old = None if idx is cold else torch.stack([init[i] for i in idx]).to(im.device)
        s, l = decoder.get_states_and_event_left_states(im[ii], ts[ii], old_states=old)
        if out_s is None:
            out_s = s.new_zeros((im.shape[0],) + tuple(s.shape[1:]))
            out_l = l.new_zeros((im.shape[0],) + tuple(l.shape[1:]))
        out_s[ii] = s
        out_l[ii] = l
    return out_s, out_l


def _systematic(weights: torch.Tensor) -> torch.Tensor:
    """Systematic resampling, row by row: weights [Z, P] (rows sum to 1) -> indices [Z, P]."""
    Z, P = weights.shape
    pos = (torch.rand(Z, 1, device=weights.device, dtype=weights.dtype)
           + torch.arange(P, device=weights.device, dtype=weights.dtype)) / P
    return torch.searchsorted(weights.cumsum(dim=1).contiguous(), pos.contiguous()).clamp(max=P - 1)


def _path_mixture(out, im, valid, P: int, count_untyped: bool):
    """The predictive quantities of a chunk from P paths of clicked emitters per zone
    (lanes z P + p of `out`): a particle filter inside the chunk.

    The weight of a path before arrival n is its likelihood of the arrivals before n in the
    chunk (the rate of the observed type times the survival of the gap, at every arrival);
    the paths start a chunk with equal weights.  Per arrival [Z, N]: log_time (the log
    density of its time under the mixture), log_mark [Z, N, K] (the log probabilities of the
    types given the time), u (the integrated hazard of the mixture, Exp(1) under the model)
    and e_dt (None without a grid).  tot [Z, P]: the log-likelihood of the chunk along every
    path; log mean exp of it over the paths is the sum over the arrivals of the mixture's
    log densities."""
    Z, N, K = im.shape
    R = out.rates.view(Z, P, N, K)
    comp = out.comp.view(Z, P, N)
    typed = im.sum(dim=-1) > 0
    tgt = im.argmax(dim=-1)
    log_R = torch.log(R)
    lam = R.sum(dim=-1)
    Re = log_R.gather(-1, tgt.view(Z, 1, N, 1).expand(Z, P, N, 1)).squeeze(-1)
    untyped = torch.log(lam) if count_untyped else torch.zeros_like(lam)
    lw = (torch.where(typed.unsqueeze(1), Re, untyped) - comp) * valid.unsqueeze(1).to(comp.dtype)
    cum = lw.cumsum(dim=2)
    before = torch.cat([torch.zeros_like(cum[:, :, :1]), cum[:, :, :-1]], dim=2)
    logW = before - torch.logsumexp(before, dim=1, keepdim=True)              # weights before every arrival
    surv = logW - comp                                                         # log W_p exp(-Lambda_p)
    mix = torch.logsumexp(surv.unsqueeze(-1) + log_R, dim=1)                   # [Z, N, K]
    log_time = torch.logsumexp(mix, dim=-1)
    e_dt = None
    if getattr(out, "e_dt", None) is not None:
        e_dt = (logW.exp() * out.e_dt.view(Z, P, N)).sum(dim=1)
    return SimpleNamespace(log_time=log_time, log_mark=mix - log_time.unsqueeze(-1),
                           u=-torch.logsumexp(surv, dim=1), e_dt=e_dt, tot=cum[:, :, -1])


def _streaming_metrics_ensemble(model, td, mk, zones, K, device, dt_horizon: float, dt_grid: int,
                                dt_grid_min: float, chunk_events: int, n_steps: int, n_expected: int,
                                paths: int = 1):
    """streaming_metrics for a decoder that keeps one state per emitter
    (mimic6_exact, mimic6_v4).  State carried across chunks; per arrival the
    pooled type rates at the left limit, the closed-form compensator of the
    gap and E[gap] from the survival curve on the grid of
    _closed_gap_metrics.

    paths = 1: one lane per zone, everything along one drawn path of clicked
    emitters.  paths = P > 1: P lanes per zone that see the same arrivals and
    draw their own paths, a particle filter (_path_mixture): every quantity is
    that of the mixture over the paths, weighted by their likelihood so far,
    and the paths are resampled with those weights at the end of every chunk.
    The sum of the reported log densities is then an estimate of the
    log-likelihood of the record whose exponential is unbiased, and it tends
    to the exact value as P grows.  Also returned: the spread of the chunk
    log-likelihood over the paths and the gap between log mean and mean log
    (what one path loses on average)."""
    dec = model.decoder
    dec.count_untyped = bool(getattr(model, "count_untyped", False))
    w = torch.float32 if device.type == "mps" else torch.float64
    P = max(1, int(paths))
    Z = len(zones)
    grid = None
    if dt_grid > 0:
        grid = torch.logspace(math.log10(min(dt_grid_min, 1e-7)), math.log10(dt_horizon),
                              max(int(dt_grid), 96), device=device, dtype=w)
    n_ev = correct = 0
    nll_sum = time_nll_sum = dt_err_sum = logdt_err_sum = 0.0
    gap_sum = sd_sum = one_path_sum = 0.0
    n_chunks = 0
    u_all = []
    carried = None
    with torch.no_grad():
        for t in range(n_steps):
            im, it, valid = _chunk_batch(td, mk, zones, t, chunk_events, K, device)
            it = _snap(dec, it)
            if P > 1:
                rp = lambda x: x.repeat_interleave(P, dim=0)                   # lane z P + p
                out = dec.window_terms(rp(im), rp(it), carried, valid=rp(valid), grid=grid)
                ev = (im.sum(dim=-1) > 0) & valid
                tgt = im.argmax(dim=-1)
                mx = _path_mixture(out, im, valid, P, dec.count_untyped)
                lg, tg = mx.log_mark[ev], tgt[ev]
                correct += (lg.argmax(dim=1) == tg).sum().item()
                nll_sum += -lg.gather(1, tg.unsqueeze(1)).sum().item()
                if grid is not None:
                    e_dt = mx.e_dt.clamp(min=1e-6, max=2.0 * dt_horizon)
                    dt_c = it.to(w).clamp_min(1e-8)
                    dt_err_sum += (e_dt - dt_c).abs()[ev].sum().item()
                    logdt_err_sum += (torch.log(e_dt) - torch.log(dt_c)).abs()[ev].sum().item()
                time_nll_sum += (-mx.log_time)[ev].sum().item()
                u_all.append(mx.u[ev].float().cpu())
                n_ev += int(ev.sum().item())
                live = valid.any(dim=1)                                        # zones that still have arrivals
                lme = torch.logsumexp(mx.tot, dim=1) - math.log(P)
                gap_sum += (lme - mx.tot.mean(dim=1))[live].sum().item()
                sd_sum += mx.tot.std(dim=1)[live].sum().item()
                one_path_sum += -mx.tot.mean(dim=1)[live].sum().item()
                n_chunks += int(live.sum().item())
                idx = _systematic(torch.softmax(mx.tot, dim=1))                # resample the paths of every zone
                D = out.carry.shape[-1]
                carried = out.carry.view(Z, P, D).gather(1, idx.unsqueeze(-1).expand(-1, -1, D)).reshape(Z * P, D)
                continue
            out = dec.window_terms(im, it, carried, valid=valid, grid=grid)
            ev = (im.sum(dim=-1) > 0) & valid
            tgt = im.argmax(dim=-1)
            lam_ev = out.rates.sum(dim=-1).clamp_min(1e-8)
            lg, tg = torch.log(out.rates)[ev], tgt[ev]
            correct += (lg.argmax(dim=1) == tg).sum().item()
            nll_sum += F.cross_entropy(lg, tg, reduction="sum").item()
            if grid is not None:
                e_dt = out.e_dt.clamp(min=1e-6, max=2.0 * dt_horizon)
                dt_c = it.to(w).clamp_min(1e-8)
                dt_err_sum += (e_dt - dt_c).abs()[ev].sum().item()
                logdt_err_sum += (torch.log(e_dt) - torch.log(dt_c)).abs()[ev].sum().item()
            time_nll_sum += (-torch.log(lam_ev) + out.comp)[ev].sum().item()
            u_all.append(out.comp[ev].float().cpu())
            n_ev += int(ev.sum().item())
            carried = out.carry
    if n_ev != n_expected:
        raise RuntimeError(f"streaming evaluator lost events: scored {n_ev} of {n_expected}")
    res = dict(n_ev=n_ev, n_expected=n_expected, correct=correct, nll_sum=nll_sum,
               time_nll_sum=time_nll_sum, dt_err_sum=dt_err_sum, logdt_err_sum=logdt_err_sum,
               u=torch.cat(u_all).numpy() if u_all else np.array([]), lanes=Z * P, paths=P)
    if P > 1 and n_chunks > 0:
        res.update(path_chunks=n_chunks, path_chunk_events=int(chunk_events),
                   path_sd_per_chunk=sd_sum / n_chunks,                # sd over paths of a chunk's log-likelihood
                   path_gap_per_chunk=gap_sum / n_chunks,              # log mean w - mean log w over the paths
                   path_gap_sum=gap_sum, path_one_path_nll_sum=one_path_sum)
    return res


def streaming_metrics(model, dataset, batch_size: int, device,
                      dt_horizon: float, dt_grid: int, chunk_events: int = 1024,
                      dt_grid_min: float = 1e-4, lanes: int = 0, max_chunks: int = 0, paths: int = 0):
    """Score EVERY event of the test split, losslessly, with carried state.

    Iterates the split's RAW zones (one contiguous test segment per source
    file) directly -- not through fixed-length window samples -- so remainder
    events at segment ends are scored too, and the ONLY cold starts are the
    genuine segment beginnings (one per file). Each zone is a batch lane;
    zones are walked in chunks of `chunk_events`, the final chunk zero-padded
    (padding is masked out of every metric and only pollutes post-segment
    states that are never read). State is carried across chunks for every
    decoder with a recurrent state (S2P2 family, PTP, NHP, LSTM via (h,c));
    `batch_size` is unused (lanes = zones) and kept for CLI compatibility.

    Per event: mark CE/acc at the anti-leakage left state, time NLL
    -log lambda(t_i^-) + Lambda(gap_i) with per-gap quadrature, compensator
    masses u_i for KS/mean_u, and E[dt] time-MAE (leak-free anchoring).

    lanes > number of zones: every zone is cut into contiguous segments that
    are scored side by side as lanes (about `lanes` in total).  A segment
    starts at a chunk boundary of the one-lane walk, from the state that walk
    carries into that chunk (one states-only pass first), so every event is
    scored with the same history and the same arithmetic as with one lane per
    zone; only the number of sequential steps changes.  lanes <= number of
    zones (default) is the one-lane-per-zone walk.
    max_chunks > 0 scores only the first `max_chunks` chunks of every zone (a
    check of the evaluator on a short stretch; not a result).
    """
    zones = list(getattr(dataset, "zones", []))
    if not zones:
        raise RuntimeError("dataset has no split zones recorded; rebuild loaders")
    if max_chunks > 0:
        zones = [(lo, min(hi, lo + int(max_chunks) * chunk_events)) for lo, hi in zones]
    td, mk = dataset.time_deltas, dataset.marks
    K = mk.shape[1]
    if hasattr(dataset, "count_genuine"):      # compact store: no dense day-sized slice
        n_expected = sum(dataset.count_genuine(lo, hi) for lo, hi in zones)
    else:
        n_expected = sum(int(mk[lo:hi].sum(dim=-1).gt(0).sum()) for lo, hi in zones)
    n_zones, n_events = len(zones), sum(hi - lo for lo, hi in zones)
    n_steps = max((hi - lo + chunk_events - 1) // chunk_events for lo, hi in zones)
    print(f"STREAMING zones={n_zones} events={n_events} genuine={n_expected} "
          f"chunks/lane<= {n_steps} chunk={chunk_events}", flush=True)

    if getattr(model.decoder, "ensemble_window", False):
        # one state per emitter (mimic6_exact): the decoder scores every chunk itself
        if lanes > n_zones:
            print("STREAMING lanes: this decoder draws the clicked emitter at every arrival, so the state "
                  "carried into a chunk exists only once the walk has reached it; scoring one lane per zone",
                  flush=True)
        n_paths = int(paths) if int(paths or 0) > 0 else int(getattr(model.decoder, "eval_paths", 1))
        print(f"STREAMING paths of clicked emitters per zone: {n_paths}"
              + (" (a particle filter, resampled at every chunk)" if n_paths > 1 else " (one drawn path)"), flush=True)
        return _streaming_metrics_ensemble(model, td, mk, zones, K, device, dt_horizon, dt_grid, dt_grid_min,
                                           chunk_events, n_steps, n_expected, paths=n_paths)

    init = None                                 # per-lane start state; None = every lane cold
    if lanes > n_zones:
        per_zone = max(1, int(round(lanes / n_zones)))
        segs = [(z,) + s for z, (lo, hi) in enumerate(zones)
                for s in _split_zone(lo, hi, chunk_events, per_zone)]      # (zone, lo, hi, first chunk)
        want = {(z, c) for z, _, _, c in segs if c > 0}
        got = _carried_into_chunks(model.decoder, td, mk, zones, want, chunk_events, K, device) if want else {}
        if got is None:
            print("STREAMING lanes: this decoder's carried state cannot be split by lane; "
                  "scoring one lane per zone", flush=True)
        else:
            zones = [(lo, hi) for _, lo, hi, _ in segs]
            init = [got[(z, c)] if c > 0 else None for z, _, _, c in segs]
            n_steps = max((hi - lo + chunk_events - 1) // chunk_events for lo, hi in zones)
            print(f"STREAMING lanes={len(zones)} (up to {per_zone} contiguous segments per zone, each "
                  f"started from the state carried to its first chunk) chunks/lane<= {n_steps}", flush=True)
    Bz = len(zones)

    n_ev = correct = 0
    nll_sum = time_nll_sum = dt_err_sum = logdt_err_sum = 0.0
    u_all = []
    carried = None
    with torch.no_grad():
        for t in range(n_steps):
            im, it, valid = _chunk_batch(td, mk, zones, t, chunk_events, K, device)
            it = _snap(model.decoder, it)
            ts = torch.cumsum(it, dim=1)
            if t > 0:
                states, left = _states(model.decoder, im, ts, it, carried)
            elif init is None:                          # cold ONLY at segment starts
                states, left = _states(model.decoder, im, ts, it, None)
            else:
                states, left = _first_chunk_states(model.decoder, im, ts, init, it)
            d = model.get_total_intensity_and_items(left)
            lam_ev = d["total_intensity"].squeeze(-1).clamp_min(1e-8)     # [B,N]
            logits = d["item_logits"]                                     # [B,N,K]

            ev = (im.sum(dim=-1) > 0) & valid                             # genuine events, padding excluded
            tgt = im.argmax(dim=-1)
            lg = logits[ev]
            tg = tgt[ev]
            correct += (lg.argmax(dim=1) == tg).sum().item()
            nll_sum += F.cross_entropy(lg, tg, reduction="sum").item()

            # per-gap compensator: quadrature (below, alongside E[dt]) when
            # dt_grid > 0, endpoint fallback otherwise
            u_i = (it * lam_ev)                                           # [B,N] endpoint fallback

            # E[dt] per event: survival quadrature per position, anchored WITHOUT
            # leakage -- for event j the states/times are sliced to history
            # 0..j-1, so queries beyond t_j cannot resolve to later states
            # (matching the windowed evaluator's last-event semantics exactly).
            B, N = it.shape
            if hasattr(model.decoder, "closed_gap_compensators"):
                # closed-form compensator: exact per-gap masses, no time grid behind them
                u_i, e_dt = _closed_gap_metrics(model.decoder, states[:, :N], it, dt_horizon, dt_grid, dt_grid_min)
                if e_dt is not None:
                    dt_c = it.clamp_min(1e-8)
                    dt_err_sum += (e_dt - dt_c).abs()[ev].sum().item()
                    logdt_err_sum += (torch.log(e_dt.clamp_min(1e-6)) - torch.log(dt_c)).abs()[ev].sum().item()
            elif dt_grid > 0:
                e_dt = torch.zeros(B, N, device=device)
                grid = torch.logspace(math.log10(dt_grid_min), math.log10(dt_horizon), dt_grid, device=device)
                widths = (grid[1:] - grid[:-1]).view(1, -1)
                t_prev = torch.cat([torch.zeros(B, 1, device=device), ts[:, :-1]], dim=1)
                zt = torch.zeros(B, 1, device=device)
                Lam_dt = torch.zeros(B, N, device=device)                 # quadrature Λ(gap_j)
                for j in range(N):
                    q = t_prev[:, j:j + 1] + grid.view(1, -1)             # [B,G]
                    h = model.decoder.get_hidden_h(
                        state_values=states[:, :j + 1], state_times=ts[:, :j] if j > 0 else zt,
                        timestamps=q)
                    lam_q = model.get_total_intensity_and_items(h)["total_intensity"]
                    lam_q = lam_q.squeeze(-1).clamp_min(1e-8)             # [B,G]
                    seg = 0.5 * (lam_q[:, 1:] + lam_q[:, :-1]) * widths
                    Lam = torch.cat([torch.zeros(B, 1, device=device),
                                     torch.cumsum(seg, dim=-1)], dim=-1)
                    surv = torch.exp(-Lam)
                    e = grid[0] + (0.5 * (surv[:, 1:] + surv[:, :-1]) * widths).sum(dim=-1)
                    e = (e + surv[:, -1] / lam_q[:, -1]).clamp(min=1e-6, max=2.0 * dt_horizon)
                    e_dt[:, j] = e
                    # Λ at the realized gap: interpolate the cumulative on the grid
                    dtj = it[:, j]
                    idx = torch.searchsorted(grid, dtj.contiguous()).clamp(1, dt_grid - 1)
                    l_lo = Lam.gather(1, (idx - 1).unsqueeze(1)).squeeze(1)
                    l_hi = Lam.gather(1, idx.unsqueeze(1)).squeeze(1)
                    g_lo, g_hi = grid[idx - 1], grid[idx]
                    frac = ((dtj - g_lo) / (g_hi - g_lo).clamp_min(1e-12)).clamp(0.0, 1.0)
                    lam_j = l_lo + frac * (l_hi - l_lo)
                    over = dtj > grid[-1]                                 # beyond horizon: extend flat
                    if bool(over.any()):
                        lam_j = torch.where(over, Lam[:, -1] + lam_q[:, -1] * (dtj - grid[-1]), lam_j)
                    under = dtj < grid[0]
                    if bool(under.any()):
                        lam_j = torch.where(under, lam_q[:, 0] * dtj, lam_j)
                    Lam_dt[:, j] = lam_j
                u_i = Lam_dt                                              # quadrature per-gap masses
                dt_c = it.clamp_min(1e-8)
                dt_err_sum += (e_dt - dt_c).abs()[ev].sum().item()
                logdt_err_sum += (torch.log(e_dt.clamp_min(1e-6)) - torch.log(dt_c)).abs()[ev].sum().item()
            time_nll = (-torch.log(lam_ev) + u_i)
            time_nll_sum += time_nll[ev].sum().item()
            u_all.append(u_i[ev].detach().cpu())
            n_ev += int(ev.sum().item())

            # carry from the last VALID position per lane (padding pollutes only
            # post-segment states; exhausted lanes' carries are never scored)
            carried = _carry_after_chunk(model.decoder, states, valid)
    if n_ev != n_expected:
        raise RuntimeError(f"streaming evaluator lost events: scored {n_ev} of {n_expected}")
    return dict(n_ev=n_ev, n_expected=n_expected, correct=correct, nll_sum=nll_sum,
                time_nll_sum=time_nll_sum, dt_err_sum=dt_err_sum, logdt_err_sum=logdt_err_sum,
                u=torch.cat(u_all).numpy() if u_all else np.array([]), lanes=Bz)


def _ks_vs_exp1(u: np.ndarray) -> float:
    """KS statistic between samples u and Exp(1).

    Time-rescaling theorem: the compensator masses u_i = int_{t_{i-1}}^{t_i} lambda
    should be i.i.d. Exp(1) iff the model's intensity is correct. KS = max gap
    between the empirical CDF of u and the Exp(1) CDF 1-e^{-u}; 0 = perfect.
    """
    u = np.sort(np.asarray(u, dtype=np.float64))
    n = u.size
    if n == 0:
        return float("nan")
    f_emp_hi = np.arange(1, n + 1) / n
    f_emp_lo = np.arange(0, n) / n
    f_exp = 1.0 - np.exp(-u)
    return float(np.maximum(np.abs(f_emp_hi - f_exp), np.abs(f_exp - f_emp_lo)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--max-files", type=int, default=7)
    ap.add_argument("--seq-length", type=int, default=50)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-batches", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--label", default="model")
    ap.add_argument("--output", default=None)
    ap.add_argument("--dt-horizon", type=float, default=60.0,
                    help="integration horizon (s) for the time compensator / E[dt]")
    ap.add_argument("--dt-grid-points", type=int, default=128,
                    help="quadrature points for E[dt] (streaming: 0 skips tMAE)")
    ap.add_argument("--dt-grid-min", type=float, default=1e-4,
                    help="streaming: first point (s) of the log time grid behind the per-gap "
                         "compensator and E[dt]. The mass before it is not counted, so it must "
                         "sit well below the fastest time scale of the model (default 1e-4, the "
                         "original grid)")
    ap.add_argument("--streaming", action="store_true",
                    help="score EVERY test event with carried state across non-overlapping "
                         "windows (stream order; requires stride == seq-length). Decoders "
                         "without an old_states path (LSTM/SAHP) are scored per fresh "
                         "window -- still every event, fixed context.")
    ap.add_argument("--stream-lanes", type=int, default=0,
                    help="streaming: about this many lanes in total. Every test zone (one per "
                         "source file) is cut into contiguous segments scored side by side, each "
                         "started from the state the one-lane walk carries to its first chunk, so "
                         "the metrics are those of one lane per zone and only the number of "
                         "sequential steps changes. 0 or 1 = one lane per zone (default)")
    ap.add_argument("--label-paths", type=int, default=0,
                    help="streaming, decoders with one state per emitter (mimic6_exact, mimic6_v4): paths "
                         "of clicked emitters followed side by side per zone (a particle filter, resampled "
                         "at every chunk). 0 = the decoder's own number (1 for mimic6_exact, the trained "
                         "setting for mimic6_v4)")
    ap.add_argument("--stream-max-chunks", type=int, default=0,
                    help="streaming: score only the first N chunks of every zone (a check of the "
                         "evaluator on a short stretch, not a result); 0 = all")
    ap.add_argument("--split-mode", choices=["intraday", "day"], default=None,
                    help="default: the split the checkpoint was trained with")
    ap.add_argument("--split-days", default=None,
                    help="'n_train,n_val,n_test' for --split-mode day; default: the checkpoint's")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dl = dict(cache_dir=args.cache_dir) if args.cache_dir else {}
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    dl.update(resolve_split(ck["config"], args.split_mode, args.split_days))
    stride = args.seq_length if args.streaming else args.stride
    if args.streaming and args.stride != args.seq_length:
        print(f"STREAMING: forcing stride {args.stride} -> {args.seq_length} (non-overlapping)", flush=True)
    _, _, test_loader, em = create_bfnx_dataloaders(
        args.data_dir, args.batch_size, args.seq_length, stride, args.max_files, num_workers=0, **dl)

    cfg = ck["config"]
    model = create_volume_set_mtpp(em.num_events, cfg, device,
                                   use_volume=cfg.get("use_volume", True),
                                   intensity_type=cfg.get("intensity_type", "dynamic"))
    model.load_state_dict(ck["model_state_dict"]); model.to(device); model.eval()

    if args.streaming:
        dec = model.decoder
        state_carried = (hasattr(dec, "_initial_layer_states") or getattr(dec, "is_ptp", False)
                         or (hasattr(dec, "decay") and hasattr(dec, "recurrence"))
                         or hasattr(dec, "init_carry"))                    # LSTM (h,c)
        print("STREAMING evaluator: every test event scored (lossless segment iterator; "
              "one cold start per test segment); state "
              + ("CARRIED across chunks" if state_carried else "per fresh chunk (no recurrent state)"),
              flush=True)
        agg = streaming_metrics(model, test_loader.dataset, args.batch_size, device,
                                args.dt_horizon, args.dt_grid_points,
                                chunk_events=args.seq_length, dt_grid_min=args.dt_grid_min,
                                lanes=args.stream_lanes, max_chunks=args.stream_max_chunks,
                                paths=args.label_paths)
        ne = max(agg["n_ev"], 1)
        u = agg["u"]
        res = {"label": args.label, "checkpoint": args.checkpoint, "evaluator": "streaming",
               "state_carried": bool(state_carried),
               "n_genuine_events": agg["n_ev"],
               "overall_nll_per_event": (agg["nll_sum"] + agg["time_nll_sum"]) / ne,
               "time_nll_per_event": agg["time_nll_sum"] / ne,
               "mark_nll_per_event": agg["nll_sum"] / ne,
               "time_rescaling_ks": _ks_vs_exp1(u),
               "compensator_mean_u": float(u.mean()) if u.size else float("nan"),
               "compensator_var_u": float(u.var()) if u.size else float("nan"),
               "time_mae_seconds": agg["dt_err_sum"] / ne, "time_mae_log": agg["logdt_err_sum"] / ne,
               "genuine_mark_accuracy": agg["correct"] / ne,
               "genuine_mark_perplexity": math.exp(agg["nll_sum"] / ne),
               "mark_head": cfg.get("mark_head", "bernoulli"),
               "dt_grid": {"min": args.dt_grid_min, "horizon": args.dt_horizon, "points": args.dt_grid_points},
               "stream_lanes": int(agg["lanes"])}
        if int(agg.get("paths", 1)) > 1:
            # several paths of clicked emitters: the numbers above are those of the mixture over the paths
            res["label_paths"] = int(agg["paths"])
            res["path_chunk_events"] = int(agg["path_chunk_events"])
            res["path_sd_per_chunk"] = agg["path_sd_per_chunk"]
            res["path_gap_per_chunk"] = agg["path_gap_per_chunk"]
            res["path_gap_per_event"] = agg["path_gap_sum"] / ne
            res["one_path_nll_per_event"] = agg["path_one_path_nll_sum"] / ne    # mean over the paths of -log w
        elif "paths" in agg:
            res["label_paths"] = 1
        if args.stream_max_chunks > 0:
            res["stream_max_chunks"] = int(args.stream_max_chunks)       # a short-stretch check, not a result
        print(json.dumps(res, indent=2), flush=True)
        if args.output:
            Path(args.output).write_text(json.dumps(res, indent=2))
        return

    n_ev = 0
    correct = 0
    nll_sum = 0.0          # mark NLL (cross-entropy) sum over genuine events
    time_nll_sum = 0.0     # time NLL sum: -log lambda(dt) + Lambda(dt)
    dt_err_sum = 0.0       # |E[dt] - dt| (time prediction MAE numerator)
    logdt_err_sum = 0.0    # |log E[dt] - log dt|
    u_all = []             # compensator masses Lambda(dt) for the time-rescaling KS
    with torch.no_grad():
        for bi, batch in enumerate(test_loader):
            if bi >= args.max_batches:
                break
            im = batch["input_marks"].to(device).float()
            it = batch["input_times"].to(device).float()
            tm = batch["target_marks"].to(device).float()
            tt = batch["target_time"].to(device).float()
            ts = torch.cumsum(it, dim=1)
            states = model.decoder.get_states(im, ts)
            q = ts[:, -1:] + tt.unsqueeze(1).clamp_min(0.0)
            h = model.decoder.get_hidden_h(state_values=states, state_times=ts, timestamps=q)
            d = model.get_total_intensity_and_items(h)
            logits = d["item_logits"].squeeze(1)              # [B,K]
            ev = tm.sum(dim=1) > 0                            # genuine-event mask
            if ev.sum() == 0:
                continue
            tgt = tm[ev].argmax(dim=1)
            lg = logits[ev]
            pred = lg.argmax(dim=1)
            correct += (pred == tgt).sum().item()
            nll = F.cross_entropy(lg, tgt, reduction="sum").item()   # ranking-based, head-agnostic
            nll_sum += nll

            # ---- timing metrics (head-agnostic; on the same genuine events) ----
            dt = tt.clamp_min(1e-8)
            lam_dt = _total_intensity_at_dts(model, states, ts, dt.unsqueeze(1))[:, 0]   # lambda(dt) [B]
            Lam_dt = _compensator_at(model, states, ts, dt)                              # Lambda(dt)=int_0^dt lambda [B]
            _, _, _, _, e_dt = _survival_quadrature(model, states, ts, args.dt_horizon, args.dt_grid_points)
            tnll = (-torch.log(lam_dt.clamp_min(1e-8)) + Lam_dt)        # one-step time NLL [B]
            m = ev
            time_nll_sum += tnll[m].sum().item()
            u_all.append(Lam_dt[m].detach().cpu())
            dt_err_sum += (e_dt[m] - dt[m]).abs().sum().item()
            logdt_err_sum += (torch.log(e_dt[m].clamp_min(1e-6)) - torch.log(dt[m])).abs().sum().item()
            n_ev += int(ev.sum().item())

    ne = max(n_ev, 1)
    acc = correct / ne
    mark_nll = nll_sum / ne
    ppl = math.exp(mark_nll)
    time_nll = time_nll_sum / ne
    overall_nll = (nll_sum + time_nll_sum) / ne                 # total per-event NLL (the OVERALL fit)
    u = torch.cat(u_all).numpy() if u_all else np.array([])
    ks = _ks_vs_exp1(u)
    mean_u = float(u.mean()) if u.size else float("nan")        # should be ~1.0 if calibrated
    var_u = float(u.var()) if u.size else float("nan")          # should be ~1.0 (Exp(1))
    res = {"label": args.label, "checkpoint": args.checkpoint, "evaluator": "windowed",
           "n_genuine_events": n_ev,
           # OVERALL FIT (check this first):
           "overall_nll_per_event": overall_nll,
           "time_nll_per_event": time_nll,
           "mark_nll_per_event": mark_nll,
           # timing calibration / accuracy:
           "time_rescaling_ks": ks, "compensator_mean_u": mean_u, "compensator_var_u": var_u,
           "time_mae_seconds": dt_err_sum / ne, "time_mae_log": logdt_err_sum / ne,
           # mark / direction:
           "genuine_mark_accuracy": acc, "genuine_mark_perplexity": ppl,
           "mark_head": cfg.get("mark_head", "bernoulli")}
    print(json.dumps(res, indent=2), flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
