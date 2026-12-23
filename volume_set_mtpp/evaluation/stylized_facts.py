#!/usr/bin/env python3
"""Cont (2001) 11 stylized facts: real LOB event stream vs VolumeSetMTPP rollout.

Simulates long free-running (closed-loop) event streams from a checkpoint and
compares them against the real test stream on the 11 classical stylized facts,
adapted to event-stream data:

The checkpoints model event TYPES and TIMES (no volume head), so price returns
are proxied by signed order flow of price-moving events per time bucket:
  r_t = #(MO_a + IS_b_*) - #(MO_b + IS_a_*)  in bucket t
(side convention: _b/_a = bid/ask book side; MO_a consumes the ask = buy
aggressor; IS_b_Lk is an order k ticks inside the spread on the bid side, so
EVERY inside-spread type sets a new best quote, the out-of-K ones included).
Activity (volume proxy) = ARRIVALS per bucket, one per row of the stream
whatever the number of types the row carries.  Facts 1-4, 6-9, 11 use r_t;
facts 5, 10 use the activity series.

  F1  absence of linear autocorrelation of returns
  F2  heavy tails (excess kurtosis + Hill tail index)
  F3  gain/loss asymmetry (skewness)
  F4  aggregational Gaussianity (kurtosis vs aggregation scale)
  F5  intermittency (Fano factor of arrival counts across scales)
  F6  volatility clustering (ACF of |r| > 0)
  F7  conditional heavy tails (kurtosis of vol-rescaled returns still > 0)
  F8  slow decay of ACF|r| (power-law exponent)
  F9  leverage effect (corr(r_t, |r|_{t+k}))
  F10 volume/volatility correlation (corr(activity_t, |r_t|))
  F11 asymmetry in time scales (coarse vol predicts fine vol, not vice versa)

Like for like.  With --rollout-duration > 0 every fact is computed INSIDE
sequences of that duration: the rollout sequences on the simulated side, the
consecutive pieces of the same duration of the real stream on the real side.
A level (rate, variance) that differs from one sequence to the next therefore
does not count as clustering, correlation or a heavy tail, and no lag, window
or aggregation block crosses a sequence boundary (see all_facts).  The pooled
numbers of the older reports are kept beside them (facts_*_pooled).  When the
rollout carries one type per arrival, the real arrivals are reduced to their
scored type (the first in vocabulary order) before r_t is formed.

Real stream reconstruction: the loader windows step by `stride`, so the first
`stride` events of consecutive windows tile the original stream contiguously.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from volume_set_mtpp.training.data_loader import create_bfnx_dataloaders, resolve_split
from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
from .world_model_diagnostics import (
    get_device, move_batch, limit_batches, save_json, style_ax, savefig,
    _distribution_at_dts, _survival_quadrature,
)


# ---------------------------------------------------------------------------
# Event-type semantics
# ---------------------------------------------------------------------------

def build_sign_vectors(idx_to_event: Dict[str, str], k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (price_sign[k], is_price_moving[k]) from event-type names.

    Price-moving events: market orders (MO_*) and inside-spread orders (IS_*)
    of every level.  The level of an IS is the number of ticks by which it
    improves the previous best quote of its side (IS_*_OUT: more than K
    ticks), so every IS type sets a new best quote; none is a "deeper level".
    Sign: +1 for upward pressure (buy aggressor MO_a, bid improvement IS_b_*),
    -1 for downward.  Each counts once, whatever the size of the move.  These
    are the signs of models.ss2p2i_decoder.price_direction_signs.
    """
    sign = np.zeros(k)
    moving = np.zeros(k, dtype=bool)
    for i in range(k):
        name = idx_to_event.get(str(i), idx_to_event.get(i, ""))
        parts = name.split("_")
        if len(parts) < 2:
            continue
        kind, side = parts[0], parts[1]
        if kind == "MO":
            moving[i] = True
            sign[i] = +1.0 if side == "a" else -1.0
        elif kind == "IS":
            moving[i] = True
            sign[i] = +1.0 if side == "b" else -1.0
    return sign, moving


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------

def real_stream(loader, stride: int, max_windows: int) -> Tuple[np.ndarray, np.ndarray]:
    """Contiguous (marks [N,K], dt [N]) reconstructed from sequential windows."""
    marks_chunks, dt_chunks = [], []
    n = 0
    for batch in loader:
        m = batch["input_marks"][:, :stride, :].reshape(-1, batch["input_marks"].shape[-1])
        d = batch["input_times"][:, :stride].reshape(-1)
        marks_chunks.append(m.cpu().numpy().astype(bool))
        dt_chunks.append(d.cpu().numpy().astype(float))
        n += batch["input_marks"].shape[0]
        if max_windows and n >= max_windows:
            break
    marks = np.concatenate(marks_chunks)
    dt = np.concatenate(dt_chunks)
    dt = np.clip(dt, 0.0, None)  # file/asset boundaries produce negative deltas
    return marks, dt


def scored_types(marks: np.ndarray) -> np.ndarray:
    """One type per arrival: the first active type of each row in vocabulary
    order, which is the type the mark term of a one-type model scores and the
    only one its rollouts can emit.  Rows without a type stay empty."""
    out = np.zeros_like(marks, dtype=bool)
    typed = marks.any(axis=1)
    out[np.nonzero(typed)[0], marks.argmax(axis=1)[typed]] = True
    return out


def cut_segment(marks: np.ndarray, dt: np.ndarray, t: np.ndarray, t0: float,
                duration: float) -> Tuple[np.ndarray, np.ndarray]:
    """The arrivals of [t0, t0 + duration) of a stream whose arrival times are
    t = cumsum(dt), as (marks, dt) with the clock re-zeroed at t0: the first
    gap is the time from t0 to the first arrival, not the gap to the arrival
    before the segment (which would shift every arrival of the segment later
    and push its last ones past `duration`)."""
    i0 = int(np.searchsorted(t, t0, side="left"))
    i1 = int(np.searchsorted(t, t0 + duration, side="left"))
    d = np.array(dt[i0:i1], dtype=float)
    if len(d):
        d[0] = float(t[i0]) - float(t0)
    return marks[i0:i1], d


ROLLOUT_HARD_CAP = 40000  # absolute step cap for duration-based rollouts (grid inversion, capped thinning)


def _report_step_cap(cum_time: torch.Tensor, duration: float, max_steps: int) -> None:
    """Say so when the step cap ended a fixed-duration rollout before every
    sequence reached the duration.  The rate and the buckets of such a
    sequence are then taken over the time it did cover (_observed_span)."""
    if duration <= 0:
        return
    short = int((cum_time < duration).sum().item())
    if short:
        print(f"ROLLOUT_STEP_CAP {short} of {cum_time.numel()} sequences stopped after {max_steps} steps "
              f"before {duration:.0f} s (shortest reached {float(cum_time.min()):.1f} s); they are scored "
              f"over the time they cover", flush=True)


# ---------------------------------------------------------------------------
# Carried-state rollout support (O(1)/step incremental state updates)
# ---------------------------------------------------------------------------

def _carry_supported(decoder) -> bool:
    """Decoders with a Markovian recurrence reachable across windows: the
    S2P2 family (via `old_states` layer restore), PTP (flat state), the Neural
    Hawkes CT-LSTM (packed 6H state honored by `old_states`), and the plain
    LSTM (explicit (h, c) carry API).  Attention decoders (SAHP) have no
    recurrent state and keep the fixed-context sliding window."""
    return (hasattr(decoder, "_initial_layer_states")
            or bool(getattr(decoder, "is_ptp", False))
            or hasattr(decoder, "init_carry")                                    # LSTM
            or (hasattr(decoder, "decay") and hasattr(decoder, "recurrence")))   # NHP


def _carry_init(decoder, marks: torch.Tensor, timestamps: torch.Tensor):
    """Encode the warm-start context ONCE -> (carry, query_states [B,1,D])."""
    if hasattr(decoder, "init_carry"):
        carry, head = decoder.init_carry(marks, timestamps)
        return (carry, head), head.unsqueeze(1)
    packed = decoder.get_states(marks, timestamps)[:, -1]
    return packed, packed.unsqueeze(1)


def _carry_step(decoder, carry, new_marks: torch.Tensor, new_dt: torch.Tensor):
    """Advance the carried decoder state by ONE event; exact for the SSM /
    CT-LSTM recursions.

    S2P2 'output' readout packs [L layer states | L-1 held anchors]; only the
    layer states are the Markov state, restored as [B, L, H] for
    `_initial_layer_states`.  PTP's flat [B, K*d] and NHP's packed [B, 6H]
    states are consumed by their `old_states` paths directly.  LSTM uses its
    explicit (h, c) carry API.  Returns (carry, query_states [B,1,D]).
    """
    if hasattr(decoder, "init_carry"):
        c, head = decoder.step_carry(carry[0], new_marks, new_dt)
        return (c, head), head.unsqueeze(1)
    old = _packed_to_old(decoder, carry)
    right = decoder.get_states_and_event_left_states(
        new_marks.unsqueeze(1), new_dt.unsqueeze(1), old_states=old)[0]
    packed = right[:, -1]
    return packed, packed.unsqueeze(1)


def _packed_to_old(decoder, packed: torch.Tensor):
    """Packed right state -> the decoder's `old_states` form.  S2P2 'output'
    readout packs [L layer states | L-1 held anchors]: only the layer states
    are the Markov state.  Wider packed states (extra accumulators after the
    backbone's columns) are understood by their decoders as they are."""
    n_layers = getattr(decoder, "num_layers", None)
    hidden = getattr(decoder, "recurrent_hidden_size", 0)
    if (hasattr(decoder, "_initial_layer_states") and n_layers is not None
            and packed.shape[-1] == (2 * n_layers - 1) * hidden):
        return packed[:, :n_layers * hidden].reshape(packed.shape[0], n_layers, hidden)
    return packed


def _observed_states(decoder, marks: torch.Tensor, dts: torch.Tensor, old=None):
    """Right states [B, N+1, D] of a window of OBSERVED arrivals with gaps
    `dts`.  A decoder that reads gaps directly (mimic2: state faster than the
    float32 cumulative timestamps resolve) gets them, snapped to the feed's
    clock tick; every other decoder gets the cumulative timestamps as before."""
    if getattr(decoder, "takes_gaps", False):
        if hasattr(decoder, "snap_gaps"):
            dts = decoder.snap_gaps(dts)
        return decoder.get_states_and_event_left_states(
            marks, torch.cumsum(dts, dim=1), old_states=old, gaps=dts)[0]
    return decoder.get_states_and_event_left_states(marks, torch.cumsum(dts, dim=1), old_states=old)[0]


def warm_carry_from_stream(decoder, dataset, n_seq: int, warm: int, device):
    """Packed right states for `n_seq` rollouts, each warmed on real history.

    Teacher-forces the split's first (warm + n_seq) stream-contiguous windows
    through the decoder as ONE lane with carried state, and returns the state
    after windows warm .. warm + n_seq - 1.  Sequence i therefore starts from
    (warm + i + 1) windows of real history instead of a single window read
    from a cold state -- which matters for state whose memory is longer than
    a window (a 1024-event window is ~25 s at 40 ev/s).
    Returns (packed [n, D], warm windows actually used).
    """
    seq = int(dataset.sequence_length)
    if int(dataset.stride) != seq:
        raise ValueError("warm starts need stride == seq-length (stream-contiguous windows)")
    starts = dataset.starts.tolist()
    n_contig = 1
    while n_contig < len(starts) and starts[n_contig] - starts[n_contig - 1] == seq:
        n_contig += 1
    n_seq = min(int(n_seq), n_contig)
    warm = max(0, min(int(warm), n_contig - n_seq))
    carry, outs = None, []
    with torch.no_grad():
        for w in range(warm + n_seq):
            item = dataset[w]
            marks = item["input_marks"].float().unsqueeze(0).to(device)
            dts = item["input_times"].float().clamp_min(0.0).unsqueeze(0).to(device)
            old = None if carry is None else _packed_to_old(decoder, carry)
            if getattr(decoder, "ensemble_window", False):
                # one state per emitter (mimic6_exact): the carried row holds the whole ensemble
                carry = decoder.window_terms(marks, decoder.snap_gaps(dts), old).carry
            else:
                carry = _observed_states(decoder, marks, dts, old)[:, -1]
            if w >= warm:
                outs.append(carry)
    return torch.cat(outs, dim=0), warm


def simulate_stream(model, batch, device, steps: int, n_seq: int, horizon: float,
                    n_grid: int, seed: int, duration: float = 0.0,
                    vocab=None, depth_profile=None, bps_per_level: float = 1.0,
                    carried: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-loop rollout recording full sampled sets.

    If ``duration`` > 0, runs in fixed-DURATION mode: keeps stepping until
    every sequence's cumulative simulated time reaches ``duration`` seconds
    (or ROLLOUT_HARD_CAP steps).  Sequences past ``duration`` keep stepping
    with the batch; callers must truncate per sequence using the returned
    cumulative times.  If ``duration`` == 0, runs exactly ``steps`` steps
    (old fixed-events behavior).

    Returns (marks [n_seq, S, K] bool, dt [n_seq, S], cum_time [n_seq, S])
    where cum_time[i, j] is sequence i's simulated time AFTER event j.
    """
    torch.manual_seed(seed)
    n = min(n_seq, batch["input_marks"].shape[0])
    marks = batch["input_marks"][:n].float().to(device).clone()
    dts = batch["input_times"][:n].float().clamp_min(0.0).to(device).clone()
    rec_marks, rec_dt = [], []
    max_steps = steps if duration <= 0 else ROLLOUT_HARD_CAP
    cum_time = torch.zeros(n, device=device)
    # Closed-loop book feedback for state-conditioned models: each sequence
    # maintains a replayed Book whose features feed the model every step.
    state_loop = bool(getattr(model, "lob_state_enabled", False)) and vocab is not None and depth_profile is not None
    if state_loop:
        from .book_replay import Book
        books = [Book(list(depth_profile), list(depth_profile), list(depth_profile)) for _ in range(n)]
    pot_loop = bool(getattr(model, "potential_head_enabled", False))
    pa = torch.zeros(n, device=device)
    pm = torch.zeros(n, device=device)
    last_dt = dts[:, -1].clone()
    with torch.no_grad():
        if carried:
            # encode the warm-start context ONCE; afterwards the carried state is
            # advanced per event (exact for the recurrences; unbounded memory).
            carry, qstates = _carry_init(model.decoder, marks, torch.cumsum(dts, dim=1))
            zbuf = torch.zeros(n, 1, device=device)   # queries are event-relative
        for _ in range(max_steps):
            if carried:
                states, timestamps = qstates, zbuf
            else:
                timestamps = torch.cumsum(dts, dim=1)
                states = model.decoder.get_states(marks, timestamps)
            sf = None
            if state_loop:
                sf = torch.tensor([b.features(bps_per_level) for b in books],
                                  device=device, dtype=torch.float32).unsqueeze(1)
            pf = None
            if pot_loop:
                pa, pm = model._potential_step(pa, pm, last_dt)
                pf = torch.stack([pa, pm], dim=-1).unsqueeze(1)
            grid, lam, big_lambda, _, _ = _survival_quadrature(model, states, timestamps, horizon, n_grid, state_feats=sf, pot_feats=pf)
            # The quadrature grid starts at grid[0] = 1e-4 s with Lambda = 0 there.
            # Add the stretch [0, grid[0]] (trapezoid with the rate at elapsed time
            # 0); without it no gap could be shorter than grid[0] and the hazard of
            # that stretch was lost (mean gap 20% too long at 2000 ev/s).
            lam0 = _distribution_at_dts(model, states, timestamps, torch.zeros(n, 1, device=device),
                                        state_feats=sf, pot_feats=pf)["total_intensity"].squeeze(-1).clamp_min(1e-8)
            head = 0.5 * (lam0 + lam[:, :1]) * grid[0]                       # [n, 1]
            big_lambda = torch.cat([torch.zeros_like(head), big_lambda + head], dim=1)
            grid = torch.cat([grid.new_zeros(1), grid])
            u = -torch.log(torch.rand(n, device=device).clamp_min(1e-12))
            idx = torch.searchsorted(big_lambda.contiguous(), u.unsqueeze(1)).squeeze(1).clamp(1, big_lambda.shape[1] - 1)
            lo, hi = idx - 1, idx
            l_lo = big_lambda.gather(1, lo.unsqueeze(1)).squeeze(1)
            l_hi = big_lambda.gather(1, hi.unsqueeze(1)).squeeze(1)
            frac = ((u - l_lo) / (l_hi - l_lo).clamp_min(1e-12)).clamp(0.0, 1.0)
            new_dt = grid[lo] + frac * (grid[hi] - grid[lo])
            overflow = u > big_lambda[:, -1]
            if overflow.any():
                new_dt = torch.where(overflow, grid[-1] + (u - big_lambda[:, -1]) / lam[:, -1].clamp_min(1e-8), new_dt)
            new_dt = new_dt.clamp(min=1e-6, max=4.0 * horizon)
            d = _distribution_at_dts(model, states, timestamps, new_dt.unsqueeze(1), state_feats=sf, pot_feats=pf)
            probs = d["item_probability"].squeeze(1).float()
            if getattr(model, "mark_head", "bernoulli") == "categorical":
                idx = torch.multinomial(probs.clamp_min(1e-12), 1).squeeze(1)
                new_set = torch.zeros_like(probs)
                new_set.scatter_(1, idx.unsqueeze(1), 1.0)
            else:
                new_set = torch.bernoulli(probs.clamp(0.0, 1.0))
                empty = new_set.sum(dim=1) == 0
                if empty.any():
                    top1 = probs.argmax(dim=1)
                    new_set[empty] = 0.0
                    new_set[empty, top1[empty]] = 1.0
            if pot_loop:
                aj = F.softplus(model.pot_w_a(new_set)).squeeze(-1)
                mj = model.pot_w_m(new_set).squeeze(-1)
                pa = (pa + aj).clamp(0.0, 5.0)
                pm = (pm + mj).clamp(-5.0, 5.0)
            rec_marks.append(new_set.bool().cpu().numpy())
            rec_dt.append(new_dt.cpu().numpy())
            if state_loop:
                if "volume_mu" in d:
                    mu = d["volume_mu"].squeeze(1)
                    sig = d["volume_log_sigma"].squeeze(1).exp()
                    new_vol = (mu + sig * torch.randn_like(mu)).clamp(min=0.0) * new_set
                else:
                    new_vol = torch.zeros_like(new_set)
                nm = rec_marks[-1]
                nv = np.expm1(new_vol.cpu().numpy())
                for si in range(n):
                    items = []
                    for ci in np.nonzero(nm[si])[0]:
                        v = vocab[ci]
                        if v is None:
                            continue
                        vol = float(nv[si, ci])
                        if vol <= 0:
                            vol = float(depth_profile[min(v[2], 10) - 1] / 5.0)
                        items.append((v[0], v[1], v[2], vol))
                    books[si].apply_event_set(items)
            if carried:
                carry, qstates = _carry_step(model.decoder, carry, new_set, new_dt)
            else:
                marks = torch.cat([marks[:, 1:, :], new_set.unsqueeze(1)], dim=1)
                dts = torch.cat([dts[:, 1:], new_dt.unsqueeze(1)], dim=1)
            last_dt = new_dt
            cum_time = cum_time + new_dt
            if duration > 0 and bool((cum_time >= duration).all().item()):
                break
    _report_step_cap(cum_time, duration, max_steps)
    dt_arr = np.stack(rec_dt, axis=1)
    return np.stack(rec_marks, axis=1), dt_arr, np.cumsum(dt_arr, axis=1)


def simulate_stream_thinning(model, batch, device, steps: int, n_seq: int, seed: int,
                             duration: float = 0.0, over_sample: float = 1.0,
                             max_inner: int = 1_000_000,
                             carried: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-loop rollout via Ogata's thinning with SS2P2's EXACT closed-form bound.

    SS2P2's total rate is two-sided bounded, lambda(t) in (ell_-, ell_+), with
    ell_+ a GLOBAL CONSTANT returned by ``decoder.rate_bounds()``. That constant
    dominates lambda(t) at every time and every state, so it is a valid Ogata
    upper bound lambda* with (i) NO per-step recomputation and (ii) NO
    over-sampling fudge factor (over_sample defaults to 1.0 -- unlike the generic
    EasyTPP/NHP sampler, which must guess lambda* by sampling+max+over_sample).

    Per outer step, with the history (hence the SSM states) fixed:
      tau <- 0
      repeat:                                   # Ogata thinning
        tau <- tau + Exp(lambda*)               # candidate from dominating Poisson
        accept tau with prob lambda(tau)/lambda*    # ratio <= 1 GUARANTEED by the bound
      next inter-arrival = first accepted tau
      mark ~ p*(k | tau) = item_probability     # rate-neutral head (lambda_k = lambda*p*)
    Exact in continuous time (no grid as in the inversion sampler).

    Proposals of a gap are drawn until one is accepted.  `max_inner` is a
    guard against a rate that never accepts (a floor of zero): reaching it
    raises, it does not accept the last proposal (the earlier version accepted
    the 200th, which cut every quiet gap at 200 / lambda*).  A rate above
    lambda* also raises instead of being clipped to it.  In fixed-duration
    mode the rollout still ends at ROLLOUT_HARD_CAP steps, with a
    ROLLOUT_STEP_CAP line; simulate_stream_thinning_exact has no step cap.

    Returns (marks [n,S,K] bool, dt [n,S], cum_time [n,S]).
    """
    if not hasattr(model.decoder, "rate_bounds"):
        raise ValueError("simulate_stream_thinning needs a decoder with a closed-form "
                         "rate bound (SS2P2.rate_bounds()). Use --sampler inversion otherwise.")
    torch.manual_seed(seed)
    n = min(n_seq, batch["input_marks"].shape[0])
    marks = batch["input_marks"][:n].float().to(device).clone()
    dts = batch["input_times"][:n].float().clamp_min(0.0).to(device).clone()
    _, ell_plus = model.decoder.rate_bounds()
    # the sim-time calibration scale multiplies every intensity, so the exact
    # dominating rate scales with it (certificate preserved under calibration)
    lam_star = float(ell_plus) * float(over_sample) * float(getattr(model, "_sim_rate_k", 1.0))
    rec_marks, rec_dt = [], []
    max_steps = steps if duration <= 0 else ROLLOUT_HARD_CAP
    cum_time = torch.zeros(n, device=device)
    n_prop = n_acc = 0
    max_ratio = 0.0
    with torch.no_grad():
        if carried:
            carry, qstates = _carry_init(model.decoder, marks, torch.cumsum(dts, dim=1))
            zbuf = torch.zeros(n, 1, device=device)   # queries are event-relative
        for _ in range(max_steps):
            if carried:
                states, timestamps = qstates, zbuf
            else:
                timestamps = torch.cumsum(dts, dim=1)
                states = model.decoder.get_states(marks, timestamps)   # fixed during the inner thinning loop
            t_cand = torch.zeros(n, device=device)
            dt_out = torch.zeros(n, device=device)
            accepted = torch.zeros(n, dtype=torch.bool, device=device)
            n_inner = 0
            while True:
                active = ~accepted
                if not bool(active.any()):
                    break
                if n_inner >= max_inner:
                    raise RuntimeError(f"thinning: no proposal accepted after {max_inner} proposals in one gap "
                                       f"(lam_star {lam_star:.4g}); the rate has no positive floor here")
                n_inner += 1
                # advance the candidate time of still-unaccepted sequences by Exp(lambda*)
                e = -torch.log(torch.rand(n, device=device).clamp_min(1e-12)) / lam_star
                t_cand = torch.where(active, t_cand + e, t_cand)
                lam = _distribution_at_dts(model, states, timestamps,
                                           t_cand.unsqueeze(1))["total_intensity"].squeeze(-1).squeeze(-1)
                u = torch.rand(n, device=device)
                ratio = lam / lam_star                          # <= 1 by the bound (else raise --over-sample-rate)
                max_ratio = max(max_ratio, float(ratio[active].max()))
                newly = active & (u <= ratio)
                dt_out = torch.where(newly, t_cand, dt_out)
                accepted = accepted | newly
                n_prop += int(active.sum().item()); n_acc += int(newly.sum().item())
            dt_out = dt_out.clamp(min=1e-6)
            # draw the mark at the accepted time from the rate-neutral head
            probs = _distribution_at_dts(model, states, timestamps,
                                         dt_out.unsqueeze(1))["item_probability"].squeeze(1).float()
            idx = torch.multinomial(probs.clamp_min(1e-12), 1).squeeze(1)
            new_set = torch.zeros_like(probs); new_set.scatter_(1, idx.unsqueeze(1), 1.0)
            rec_marks.append(new_set.bool().cpu().numpy()); rec_dt.append(dt_out.cpu().numpy())
            if carried:
                carry, qstates = _carry_step(model.decoder, carry, new_set, dt_out)
            else:
                marks = torch.cat([marks[:, 1:, :], new_set.unsqueeze(1)], dim=1)
                dts = torch.cat([dts[:, 1:], dt_out.unsqueeze(1)], dim=1)
            cum_time = cum_time + dt_out
            if duration > 0 and bool((cum_time >= duration).all().item()):
                break
    if max_ratio > 1.0 + 1e-4:
        raise RuntimeError(f"rate exceeded the thinning ceiling (max lambda/lam_star = {max_ratio:.6f}); "
                           "the dominating rate is not valid for this decoder (raise --over-sample-rate)")
    _report_step_cap(cum_time, duration, max_steps)
    print("THINNING lam_star=%.4f (ell_+=%.4f x over_sample=%.2f)  mean_accept_rate=%.4f  max_rate_over_ceiling=%.6f"
          % (lam_star, float(ell_plus), float(over_sample), n_acc / max(n_prop, 1), max_ratio), flush=True)
    dt_arr = np.stack(rec_dt, axis=1)
    return np.stack(rec_marks, axis=1), dt_arr, np.cumsum(dt_arr, axis=1)


EXACT_EVENT_CAP = 2_000_000      # per-rollout safety cap on arrivals per sequence
LAST_THINNING_STATS: Dict[str, object] = {}
LAST_THINNING_GROUP_STATS: List[Dict[str, object]] = []      # one entry per group when groups > 1
# How a decoder with a closed-form compensator (mimic2) is sampled: "thinning"
# (Ogata thinning under a local bound; the default since 2026-11-29, at the
# user's request) or "inversion".  Set by --closed-sampler.
CLOSED_SAMPLER = "thinning"
# Set to a dict before a call of simulate_stream_closed to have it filled with
# the field at every recorded arrival (--field-trace): seq, t, type, left
# [n_arrivals, modes] (field at the left limit) and jump (right - left).
FIELD_TRACE: Optional[Dict[str, object]] = None


def simulate_stream_mimic4(model, batch, device, n_seq: int, seed: int, duration: float,
                           init_packed=None, burn_in: float = 0.0, groups: int = 1,
                           method: Optional[str] = None, chunk: int = 8
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sampling for mimic4 (one emitter and one detector per type) by
    Ogata's thinning.

    The total rate of this decoder can rise inside a gap (the reference of an
    emitter moves its ground amplitude between arrivals), so the rate at the
    current elapsed time is not a bound.  The decoder gives the supremum of
    every emitter's rate over the rest of its path without a click
    (local_rate_bound); their sum dominates the rate until the next arrival
    and falls as the path is walked.  Per round each sequence draws `chunk`
    consecutive proposal times at that bound, the rate is evaluated at all of
    them, and the first accepted proposal is the next arrival; a sequence
    with no acceptance continues from its last proposal with the bound there.

    kappa (model._sim_rate_k) is the clock of the emitters for the length of
    the rollout: their rates and their decay both run kappa times faster, so
    the sampled system is the decoder's own with another time unit.  The
    backbone reads the gaps as they are.

    Same contract as simulate_stream_closed, which hands over to this
    function.
    """
    dec = model.decoder
    method = method or CLOSED_SAMPLER
    if method != "thinning":
        raise ValueError("mimic4 is sampled by Ogata thinning (--closed-sampler thinning)")
    if duration <= 0:
        raise ValueError("exact sampling runs in fixed-duration mode (--rollout-duration > 0)")
    torch.manual_seed(seed)
    kappa = float(getattr(model, "_sim_rate_k", 1.0))
    nf = int(dec.n)
    clock_before = dec.clock
    with torch.no_grad():
        if init_packed is not None:
            n = min(n_seq, init_packed.shape[0])
            carry = init_packed[:n].to(device).clone()
        else:
            n = min(n_seq, batch["input_marks"].shape[0])
            marks0 = batch["input_marks"][:n].float().to(device)
            dts0 = batch["input_times"][:n].float().clamp_min(0.0).to(device)
            carry = _observed_states(dec, marks0, dts0)[:, -1]      # real history: on the clock of the data
        groups = int(groups)
        if groups < 1 or n % groups != 0:
            raise ValueError(f"{n} sequences cannot be split into {groups} equal groups")
        K = int(model.num_channels)
        f64 = torch.float32 if device.type == "mps" else torch.float64
        LH = int(dec.num_layers) * int(dec.recurrent_hidden_size)
        if carry.shape[-1] == LH + nf:
            pad = carry.new_zeros(n, (int(dec.num_layers) - 1) * int(dec.recurrent_hidden_size))
            carry = torch.cat([carry[:, :LH], pad, carry[:, -nf:]], dim=1)
        try:
            dec.clock = kappa
            P = dec._params(f64)
            ref_rate, ell_plus = dec.rate_bounds()                  # with the clock
            cum = torch.zeros(n, device=device, dtype=f64)      # time of the last arrival
            tau0 = torch.zeros(n, device=device, dtype=f64)
            horizon = float(burn_in) + float(duration)
            done = torch.zeros(n, dtype=torch.bool, device=device)
            n_events = torch.zeros(n, dtype=torch.long, device=device)
            ev_seq, ev_dt, ev_k = [], [], []
            iters = n_prop = n_acc = rounds = 0
            max_rate = max_ratio = 0.0
            stored = torch.zeros(n, device=device, dtype=f64)   # stored arrivals (N7) added by recorded arrivals
            while not bool(done.all()):
                iters += 1
                th0 = carry[:, -nf:].to(f64)
                c0, x0 = torch.cos(th0), torch.sin(th0)
                u = torch.zeros(n, device=device, dtype=f64)
                left = th0.clone()
                hit = torch.zeros(n, dtype=torch.bool, device=device)
                tau = tau0.clone()
                pend = (~done).clone()
                while bool(pend.any()):
                    rows = pend.nonzero(as_tuple=True)[0]
                    cr, xr = c0[rows], x0[rows]
                    cc, xx = dec._flow(cr, xr, tau[rows], P)
                    lam_star = dec.local_rate_bound(cc, xx, P)                               # bound for the rest of the gap
                    e = torch.empty(rows.numel(), chunk, device=device, dtype=f64).exponential_(1.0)
                    t_c = tau[rows].unsqueeze(1) + (e / lam_star.unsqueeze(1)).cumsum(dim=1)  # [m, chunk]
                    c_c, x_c = dec._flow(cr.unsqueeze(1), xr.unsqueeze(1), t_c, P)            # [m, chunk, K]
                    ratio = dec._rates_cx(c_c, x_c, P).sum(dim=-1) / lam_star.unsqueeze(1)    # <= 1
                    max_ratio = max(max_ratio, float(ratio.max()))
                    acc = torch.rand(rows.numel(), chunk, device=device, dtype=f64) <= ratio
                    h = acc.any(dim=1)
                    first = acc.to(torch.uint8).argmax(dim=1)                                 # first accepted proposal
                    am = torch.arange(rows.numel(), device=device)
                    u[rows[h]] = t_c[am, first][h]
                    left[rows[h]] = torch.atan2(x_c[am, first], c_c[am, first])[h]
                    hit[rows[h]] = True
                    n_prop += int(torch.where(h, first + 1, torch.full_like(first, chunk)).sum())
                    n_acc += int(h.sum())
                    tau[rows] = torch.where(h, tau[rows], t_c[:, -1])                         # no hit: on to the last proposal
                    over = ~h & (cum[rows] + tau[rows] >= horizon)                            # ran out of time, no arrival
                    done[rows[over]] = True
                    pend[rows[h | over]] = False
                    rounds += 1
                if bool(hit.any()):
                    rel = dec.field_type_rates(left)                                # [n, K]
                    idx = torch.multinomial((rel / rel.sum(dim=-1, keepdim=True)).float().clamp_min(1e-30), 1).squeeze(1)
                    new_set = torch.zeros(n, K, device=device)
                    new_set.scatter_(1, idx.unsqueeze(1), 1.0)
                    cum_new = cum + u
                    rec = hit & (cum_new > burn_in)             # arrivals of the measured window
                    packed_new, _ = _carry_step(dec, carry, new_set,
                                                torch.where(hit, u, torch.ones_like(u)).to(carry.dtype))
                    th_new = packed_new[:, -nf:].to(f64)
                    stored += (dec.stored_arrivals(th_new) - dec.stored_arrivals(left)) * rec.to(f64)
                    max_rate = max(max_rate, float(dec.field_rate(th_new)[hit].max()))
                    carry = torch.where(hit.unsqueeze(1), packed_new, carry)
                    cum = torch.where(hit, cum_new, cum)
                    n_events += rec.long()
                    sel = rec.nonzero(as_tuple=True)[0]
                    if sel.numel() > 0:
                        # stored as time since the end of the burn-in
                        ev_seq.append(sel.cpu()); ev_dt.append((cum_new[sel] - burn_in).double().cpu())
                        ev_k.append(idx[sel].cpu())
                done = done | (cum >= horizon) | (n_events >= EXACT_EVENT_CAP)
                if iters % 50 == 0:                             # about one expected acceptance per round
                    chunk = int(min(64, max(4, math.ceil(n_prop / max(n_acc, 1)))))
        finally:
            dec.clock = clock_before
    if max_ratio > 1.0 + 1e-9:
        raise RuntimeError(f"rate exceeded its bound (max lambda / bound = {max_ratio:.12f}); "
                           "local_rate_bound does not dominate the rate of this decoder")
    seq_all = torch.cat(ev_seq).numpy() if ev_seq else np.zeros(0, dtype=np.int64)
    t_all = torch.cat(ev_dt).numpy() if ev_dt else np.zeros(0)  # arrival times in the measured window
    k_all = torch.cat(ev_k).numpy() if ev_k else np.zeros(0, dtype=np.int64)
    counts = np.bincount(seq_all, minlength=n)
    S = int(counts.max()) + 1                                  # one padding column at least in every row
    marks = np.zeros((n, S, K), dtype=bool)
    t_arr = np.full((n, S), np.nan)
    order = np.argsort(seq_all, kind="stable")                 # keeps time order within a sequence
    pos = np.concatenate([np.arange(c) for c in counts]) if len(seq_all) else np.zeros(0, dtype=np.int64)
    marks[seq_all[order], pos, k_all[order]] = True
    t_arr[seq_all[order], pos] = t_all[order]
    dt_arr = np.diff(t_arr, axis=1, prepend=0.0)               # first gap counts from the window start
    dt_arr[np.isnan(dt_arr)] = 4.0 * float(duration) + 1.0     # padding: beyond the horizon
    stored = stored.cpu().numpy()

    def rows_stats(lo: int, hi: int) -> Dict[str, object]:
        """Statistics of the sequences lo .. hi - 1."""
        t_g = t_all[(seq_all >= lo) & (seq_all < hi)]
        in_win = t_g <= duration
        n_first = int((in_win & (t_g <= 0.5 * duration)).sum())
        n_second = int(in_win.sum()) - n_first
        n_branch = float(stored[lo:hi].sum()) / max(len(t_g), 1)
        return {"gaps_over_200_proposals": 0, "arrivals": int(len(t_g)), "n_seq": int(hi - lo),
                "rate": float(in_win.sum()) / max((hi - lo) * float(duration), 1e-9),
                "first_half_over_second_half": (n_first / n_second) if n_second > 0 else float("nan"),
                # stored arrivals one arrival adds, and the stationary rate it implies with the reference rate
                "sim_n_branch": n_branch,
                "sim_stationary_rate": (float(ref_rate) / (1.0 - n_branch)) if n_branch < 1 else float("inf")}

    stats = {"sampler": "ogata-thinning-emitter-bound", "model": "mimic4", "clock": kappa,
             "lam_star": float(ell_plus), "ceiling": float(ell_plus),
             "accept_rate": n_acc / max(n_prop, 1), "iterations": iters, "final_chunk": chunk,
             "max_rate_over_ceiling": max_rate / float(ell_plus), "max_rate": max_rate,
             "dark_rate": float(ref_rate), "burn_in": float(burn_in),
             "sequences_at_event_cap": int((n_events >= EXACT_EVENT_CAP).sum()),
             "max_rate_over_local_bound": max_ratio, "proposals_per_arrival": n_prop / max(n_acc, 1),
             "thinning_rounds_per_step": rounds / max(iters, 1)}
    stats.update(rows_stats(0, n))
    LAST_THINNING_STATS.clear(); LAST_THINNING_STATS.update(stats)
    print("THINNING_EXACT " + json.dumps(stats), flush=True)
    LAST_THINNING_GROUP_STATS.clear()
    if groups > 1:
        per = n // groups
        for g in range(groups):
            LAST_THINNING_GROUP_STATS.append(rows_stats(g * per, (g + 1) * per))
            print(f"THINNING_EXACT_GROUP {g} " + json.dumps(LAST_THINNING_GROUP_STATS[-1]), flush=True)
    return marks, dt_arr, np.cumsum(dt_arr, axis=1)


def simulate_stream_mimic6(model, batch, device, n_seq: int, seed: int, duration: float,
                           init_packed=None, burn_in: float = 0.0, groups: int = 1,
                           method: Optional[str] = None, chunk: int = 8
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sampling for mimic6 (colour = type, a prism, one reference per
    colour) by Ogata's thinning.

    The references of this decoder move the ground amplitude between
    arrivals, so its total rate can rise inside a gap and the rate at the
    current elapsed time is not a bound.  The decoder gives a bound of the
    rate over a window ahead (thinning_window: the largest value the rate can
    take while every component of the field lies between its value now and
    its value at the end of the window).  Per round each sequence draws
    `chunk` consecutive proposal times at that bound; proposals inside the
    window are thinned, the first accepted one is the next arrival, and a
    sequence with no acceptance continues from its last proposal or from the
    end of the window, whichever comes first, with a new window there.

    kappa (model._sim_rate_k) multiplies the rates, i.e. the gain, as in
    mimic3; the field moves as trained.

    Same contract as simulate_stream_closed, which hands over to this
    function.
    """
    dec = model.decoder
    method = method or CLOSED_SAMPLER
    if method != "thinning":
        raise ValueError("mimic6 is sampled by Ogata thinning (--closed-sampler thinning)")
    if duration <= 0:
        raise ValueError("exact sampling runs in fixed-duration mode (--rollout-duration > 0)")
    torch.manual_seed(seed)
    kappa = float(getattr(model, "_sim_rate_k", 1.0))
    nf = int(dec.n)
    with torch.no_grad():
        if init_packed is not None:
            n = min(n_seq, init_packed.shape[0])
            carry = init_packed[:n].to(device).clone()
        else:
            n = min(n_seq, batch["input_marks"].shape[0])
            marks0 = batch["input_marks"][:n].float().to(device)
            dts0 = batch["input_times"][:n].float().clamp_min(0.0).to(device)
            carry = _observed_states(dec, marks0, dts0)[:, -1]
        groups = int(groups)
        if groups < 1 or n % groups != 0:
            raise ValueError(f"{n} sequences cannot be split into {groups} equal groups")
        K = int(model.num_channels)
        f64 = torch.float32 if device.type == "mps" else torch.float64
        LH = int(dec.num_layers) * int(dec.recurrent_hidden_size)
        if carry.shape[-1] == LH + nf:
            pad = carry.new_zeros(n, (int(dec.num_layers) - 1) * int(dec.recurrent_hidden_size))
            carry = torch.cat([carry[:, :LH], pad, carry[:, -nf:]], dim=1)
        C = dec._consts(f64, device)
        gk = float(dec.gain()) * kappa                      # the gain of the rollout
        ref_rate = gk * float(C.B)
        ell_plus = kappa * float(dec.rate_bounds()[1])
        one = torch.ones(n, device=device, dtype=f64)
        cum = torch.zeros(n, device=device, dtype=f64)      # time of the last arrival
        horizon = float(burn_in) + float(duration)
        done = torch.zeros(n, dtype=torch.bool, device=device)
        n_events = torch.zeros(n, dtype=torch.long, device=device)
        ev_seq, ev_dt, ev_k = [], [], []
        iters = n_prop = n_acc = rounds = 0
        max_rate = max_ratio = 0.0
        stored = torch.zeros(n, device=device, dtype=f64)   # stored arrivals (C8) added by recorded arrivals
        while not bool(done.all()):
            iters += 1
            psi0 = dec._shape(carry[:, -nf:]).to(f64)       # [n, K, M], ground amplitude 1
            u = torch.zeros(n, device=device, dtype=f64)
            hit = torch.zeros(n, dtype=torch.bool, device=device)
            tau = torch.zeros(n, device=device, dtype=f64)
            pend = (~done).clone()
            while bool(pend.any()):
                rows = pend.nonzero(as_tuple=True)[0]
                p0, t0 = psi0[rows], tau[rows]
                h, lam_star = dec.thinning_window(p0, t0, gk, C)                         # window and its bound
                e = torch.empty(rows.numel(), chunk, device=device, dtype=f64).exponential_(1.0)
                t_c = t0.unsqueeze(1) + (e / lam_star.unsqueeze(1)).cumsum(dim=1)        # [m, chunk]
                inside = t_c <= (t0 + h).unsqueeze(1)
                g_c, p_c = dec._flow(p0.unsqueeze(1), t_c, C)                            # [m, chunk], [m, chunk, K, M]
                ratio = gk * dec._rates_g(g_c, p_c, C).sum(dim=-1) / lam_star.unsqueeze(1)   # <= 1 inside the window
                if bool(inside.any()):
                    max_ratio = max(max_ratio, float(ratio[inside].max()))
                acc = inside & (torch.rand(rows.numel(), chunk, device=device, dtype=f64) <= ratio)
                hh = acc.any(dim=1)
                first = acc.to(torch.uint8).argmax(dim=1)                                # first accepted proposal
                am = torch.arange(rows.numel(), device=device)
                u[rows[hh]] = t_c[am, first][hh]
                hit[rows[hh]] = True
                n_prop += int(torch.where(hh, first + 1, inside.sum(dim=1)).sum())
                n_acc += int(hh.sum())
                tau[rows] = torch.where(hh, tau[rows], torch.minimum(t_c[:, -1], t0 + h))
                over = ~hh & (cum[rows] + tau[rows] >= horizon)                          # ran out of time, no arrival
                done[rows[over]] = True
                pend[rows[hh | over]] = False
                rounds += 1
            if bool(hit.any()):
                g_u, p_u = dec._flow(psi0, u, C)                                # the state the arrival finds
                rel = dec._rates_g(g_u, p_u, C)                                 # [n, K]
                idx = torch.multinomial((rel / rel.sum(dim=-1, keepdim=True)).float().clamp_min(1e-30), 1).squeeze(1)
                new_set = torch.zeros(n, K, device=device)
                new_set.scatter_(1, idx.unsqueeze(1), 1.0)
                cum_new = cum + u
                rec = hit & (cum_new > burn_in)             # arrivals of the measured window
                packed_new, _ = _carry_step(dec, carry, new_set,
                                            torch.where(hit, u, torch.ones_like(u)).to(carry.dtype))
                psi_new = dec._shape(packed_new[:, -nf:]).to(f64)
                stored += gk * (dec._stored(one, psi_new, C) - dec._stored(g_u, p_u, C)) * rec.to(f64)
                max_rate = max(max_rate, float((gk * dec._rates_g(one, psi_new, C).sum(dim=-1))[hit].max()))
                carry = torch.where(hit.unsqueeze(1), packed_new, carry)
                cum = torch.where(hit, cum_new, cum)
                n_events += rec.long()
                sel = rec.nonzero(as_tuple=True)[0]
                if sel.numel() > 0:
                    # stored as time since the end of the burn-in
                    ev_seq.append(sel.cpu()); ev_dt.append((cum_new[sel] - burn_in).double().cpu())
                    ev_k.append(idx[sel].cpu())
            done = done | (cum >= horizon) | (n_events >= EXACT_EVENT_CAP)
            if iters % 50 == 0:                             # room for the proposals a window expects
                chunk = int(min(64, max(8, math.ceil(2.0 * n_prop / max(rounds, 1)))))
    if max_ratio > 1.0 + 1e-9:
        raise RuntimeError(f"rate exceeded its bound (max lambda / bound = {max_ratio:.12f}); "
                           "thinning_window does not dominate the rate of this decoder")
    seq_all = torch.cat(ev_seq).numpy() if ev_seq else np.zeros(0, dtype=np.int64)
    t_all = torch.cat(ev_dt).numpy() if ev_dt else np.zeros(0)  # arrival times in the measured window
    k_all = torch.cat(ev_k).numpy() if ev_k else np.zeros(0, dtype=np.int64)
    counts = np.bincount(seq_all, minlength=n)
    S = int(counts.max()) + 1                                  # one padding column at least in every row
    marks = np.zeros((n, S, K), dtype=bool)
    t_arr = np.full((n, S), np.nan)
    order = np.argsort(seq_all, kind="stable")                 # keeps time order within a sequence
    pos = np.concatenate([np.arange(c) for c in counts]) if len(seq_all) else np.zeros(0, dtype=np.int64)
    marks[seq_all[order], pos, k_all[order]] = True
    t_arr[seq_all[order], pos] = t_all[order]
    dt_arr = np.diff(t_arr, axis=1, prepend=0.0)               # first gap counts from the window start
    dt_arr[np.isnan(dt_arr)] = 4.0 * float(duration) + 1.0     # padding: beyond the horizon
    stored = stored.cpu().numpy()

    def rows_stats(lo: int, hi: int) -> Dict[str, object]:
        """Statistics of the sequences lo .. hi - 1."""
        t_g = t_all[(seq_all >= lo) & (seq_all < hi)]
        in_win = t_g <= duration
        n_first = int((in_win & (t_g <= 0.5 * duration)).sum())
        n_second = int(in_win.sum()) - n_first
        n_branch = float(stored[lo:hi].sum()) / max(len(t_g), 1)
        return {"gaps_over_200_proposals": 0, "arrivals": int(len(t_g)), "n_seq": int(hi - lo),
                "rate": float(in_win.sum()) / max((hi - lo) * float(duration), 1e-9),
                "first_half_over_second_half": (n_first / n_second) if n_second > 0 else float("nan"),
                # stored arrivals one arrival adds, and the stationary rate it implies with the reference rate
                "sim_n_branch": n_branch,
                "sim_stationary_rate": (float(ref_rate) / (1.0 - n_branch)) if n_branch < 1 else float("inf")}

    stats = {"sampler": "ogata-thinning-window-bound", "model": "mimic6", "kappa": kappa,
             "lam_star": float(ell_plus), "ceiling": float(ell_plus),
             "accept_rate": n_acc / max(n_prop, 1), "iterations": iters, "final_chunk": chunk,
             "max_rate_over_ceiling": max_rate / float(ell_plus), "max_rate": max_rate,
             "dark_rate": float(ref_rate), "burn_in": float(burn_in),
             "sequences_at_event_cap": int((n_events >= EXACT_EVENT_CAP).sum()),
             "max_rate_over_local_bound": max_ratio, "proposals_per_arrival": n_prop / max(n_acc, 1),
             "thinning_rounds_per_step": rounds / max(iters, 1)}
    stats.update(rows_stats(0, n))
    LAST_THINNING_STATS.clear(); LAST_THINNING_STATS.update(stats)
    print("THINNING_EXACT " + json.dumps(stats), flush=True)
    LAST_THINNING_GROUP_STATS.clear()
    if groups > 1:
        per = n // groups
        for g in range(groups):
            LAST_THINNING_GROUP_STATS.append(rows_stats(g * per, (g + 1) * per))
            print(f"THINNING_EXACT_GROUP {g} " + json.dumps(LAST_THINNING_GROUP_STATS[-1]), flush=True)
    return marks, dt_arr, np.cumsum(dt_arr, axis=1)


def simulate_stream_mimic6_exact(model, batch, device, n_seq: int, seed: int, duration: float,
                                 init_packed=None, burn_in: float = 0.0, groups: int = 1,
                                 method: Optional[str] = None, chunk: int = 8, labels_out: Optional[list] = None
                                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sampling for mimic6_exact (mimic6 as s emitters that each keep
    their own state) by Ogata's thinning.

    The process sampled is the ensemble itself: every emitter has its state,
    the pooled rate is the sum of their rates, an arrival is the click of one
    emitter (drawn with its rate of the arriving type) and the kick goes to
    all.  Between arrivals the pooled rate depends on every emitter through 91
    numbers (decoder.aggregates), so the thinning rounds do not touch the
    amplitudes: the bound over a window ahead (decoder.thinning_window) and
    the rate at the proposals are sums over the emitters of small products.
    The amplitudes are read once per arrival.

    kappa (model._sim_rate_k) is the number of emitters: the rollout runs
    round(kappa s) of them (decoder.resize_ensemble on the warm state), which
    is the same exact process with another count.  It multiplies the rate of
    a given state as kappa does for mimic6.  With a learned gain (mimic6_v4)
    the rollout has the gain kappa s: round(kappa N) stored emitters that each
    carry the weight kappa s / round(kappa N), so kappa is not rounded.

    labels_out: a list that receives (rows, emitter) of every arrival (tests).

    Same contract as simulate_stream_closed, which hands over to this
    function.
    """
    dec = model.decoder
    method = method or CLOSED_SAMPLER
    if method != "thinning":
        raise ValueError("mimic6_exact is sampled by Ogata thinning (--closed-sampler thinning)")
    if duration <= 0:
        raise ValueError("exact sampling runs in fixed-duration mode (--rollout-duration > 0)")
    torch.manual_seed(seed)
    kappa = float(getattr(model, "_sim_rate_k", 1.0))
    s_trained = int(dec.emitters)
    s = max(1, int(round(kappa * s_trained)))
    # the weight of a stored emitter: 1 for a count; with a learned gain the rollout's gain over its count
    weight = (kappa * float(dec.gain()) / s) if getattr(dec, "learn_gain", False) else 1.0
    with torch.no_grad():
        if init_packed is not None:
            n = min(n_seq, init_packed.shape[0])
            carry = init_packed[:n].to(device)
        else:
            n = min(n_seq, batch["input_marks"].shape[0])
            marks0 = batch["input_marks"][:n].float().to(device)
            dts0 = dec.snap_gaps(batch["input_times"][:n].float().clamp_min(0.0).to(device))
            carry = dec.window_terms(marks0, dts0).carry
        groups = int(groups)
        if groups < 1 or n % groups != 0:
            raise ValueError(f"{n} sequences cannot be split into {groups} equal groups")
        K = int(model.num_channels)
        f64 = torch.float32 if device.type == "mps" else torch.float64
        LH = int(dec.num_layers) * int(dec.recurrent_hidden_size)
        base_old, flat = dec._unpack_old(carry)
        carry_b = base_old.reshape(n, LH).clone()
        if flat is None:
            g, psi = dec.cold_ensemble(n, s, device)
        else:
            g, psi = dec.resize_ensemble(*dec.ensemble_from_flat(flat), s)
        del carry, flat
        C = dec._consts(f64, device)
        C.w = weight                                        # total_rate, rate_bound and compensator_at carry it
        A_tab, Cb = dec.amplitudes().to(f64), dec.network_table().to(f64)
        ref_rate = weight * s * float(C.B)
        Gam = 2.0 * float(dec.omega.sum())
        ell_plus = weight * s * (float(C.B) + Gam + math.sqrt(float(C.B) * Gam))
        ar = torch.arange(n, device=device)
        cum = torch.zeros(n, device=device, dtype=f64)      # time of the last arrival
        horizon = float(burn_in) + float(duration)
        done = torch.zeros(n, dtype=torch.bool, device=device)
        n_events = torch.zeros(n, dtype=torch.long, device=device)
        ev_seq, ev_dt, ev_k = [], [], []
        iters = n_prop = n_acc = rounds = 0
        max_rate = max_ratio = 0.0
        stored = torch.zeros(n, device=device, dtype=f64)   # stored arrivals (C8, all emitters) added by recorded arrivals
        ag = dec.aggregates(g, psi, C)
        while not bool(done.all()):
            iters += 1
            u = torch.zeros(n, device=device, dtype=f64)
            hit = torch.zeros(n, dtype=torch.bool, device=device)
            tau = torch.zeros(n, device=device, dtype=f64)
            pend = (~done).clone()
            while bool(pend.any()):
                rows = pend.nonzero(as_tuple=True)[0]
                agr = ag if rows.numel() == n else dec.take(ag, rows)
                t0 = tau[rows]
                h, lam_star = dec.thinning_window(agr, t0, C)                            # window and its bound
                e = torch.empty(rows.numel(), chunk, device=device, dtype=f64).exponential_(1.0)
                t_c = t0.unsqueeze(1) + (e / lam_star.unsqueeze(1)).cumsum(dim=1)        # [m, chunk]
                inside = t_c <= (t0 + h).unsqueeze(1)
                ratio = dec.total_rate(agr, t_c, C) / lam_star.unsqueeze(1)              # <= 1 inside the window
                if bool(inside.any()):
                    max_ratio = max(max_ratio, float(ratio[inside].max()))
                acc = inside & (torch.rand(rows.numel(), chunk, device=device, dtype=f64) <= ratio)
                hh = acc.any(dim=1)
                first = acc.to(torch.uint8).argmax(dim=1)                                # first accepted proposal
                am = torch.arange(rows.numel(), device=device)
                u[rows[hh]] = t_c[am, first][hh]
                hit[rows[hh]] = True
                n_prop += int(torch.where(hh, first + 1, inside.sum(dim=1)).sum())
                n_acc += int(hh.sum())
                tau[rows] = torch.where(hh, tau[rows], torch.minimum(t_c[:, -1], t0 + h))
                over = ~hh & (cum[rows] + tau[rows] >= horizon)                          # ran out of time, no arrival
                done[rows[over]] = True
                pend[rows[hh | over]] = False
                rounds += 1
            if bool(hit.any()):
                uu = torch.where(hit, u, torch.zeros_like(u))           # rows without an arrival stay where they are
                L = dec.left_at(g, psi, uu, C)                          # the states the arrival finds
                R = L.r.sum(dim=1)                                      # [n, K] pooled type rates
                lam = R.sum(dim=-1, keepdim=True)
                idx = torch.multinomial((R / lam).float().clamp_min(1e-30), 1).squeeze(1)
                j = dec._draw(L.r[ar, :, idx], torch.rand(n, device=device, dtype=f64))   # the emitter that clicked
                new_set = torch.zeros(n, K, device=device)
                new_set.scatter_(1, idx.unsqueeze(1), 1.0)
                cb_new, sizes = dec.backbone_step(carry_b, new_set, torch.where(hit, u, torch.ones_like(u)).float())
                k = dec._kick_of(A_tab, Cb, sizes.to(f64), R / lam, idx, hit)
                st_left = dec.stored_total(L.g_u, L.n2, L.g_u - (ag.v * L.d.unsqueeze(1)).sum(dim=-1))
                g = dec.arrive(psi, L, idx, hit, j, k, C)
                carry_b = torch.where(hit.unsqueeze(1), cb_new[:, :LH], carry_b)
                ag = dec.aggregates(g, psi, C)
                cum_new = cum + u
                rec = hit & (cum_new > burn_in)             # arrivals of the measured window
                # stored arrivals of the pool: every stored emitter counts `weight`
                stored += weight * (dec.stored_total(ag.g, ag.n0, ag.g - ag.v.sum(dim=-1)) - st_left) * rec.to(f64)
                max_rate = max(max_rate, float(dec.total_rate(ag, torch.zeros(n, 1, device=device, dtype=f64), C)[hit].max()))
                cum = torch.where(hit, cum_new, cum)
                n_events += rec.long()
                sel = rec.nonzero(as_tuple=True)[0]
                if labels_out is not None:
                    hs = hit.nonzero(as_tuple=True)[0]
                    labels_out.append((hs.cpu(), j[hs].cpu(), idx[hs].cpu(), u[hs].double().cpu()))
                if sel.numel() > 0:
                    # stored as time since the end of the burn-in
                    ev_seq.append(sel.cpu()); ev_dt.append((cum_new[sel] - burn_in).double().cpu())
                    ev_k.append(idx[sel].cpu())
            done = done | (cum >= horizon) | (n_events >= EXACT_EVENT_CAP)
            if iters % 50 == 0:                             # room for the proposals a window expects
                chunk = int(min(64, max(8, math.ceil(2.0 * n_prop / max(rounds, 1)))))
    if max_ratio > 1.0 + 1e-9:
        raise RuntimeError(f"rate exceeded its bound (max lambda / bound = {max_ratio:.12f}); "
                           "rate_bound does not dominate the pooled rate of this decoder")
    seq_all = torch.cat(ev_seq).numpy() if ev_seq else np.zeros(0, dtype=np.int64)
    t_all = torch.cat(ev_dt).numpy() if ev_dt else np.zeros(0)  # arrival times in the measured window
    k_all = torch.cat(ev_k).numpy() if ev_k else np.zeros(0, dtype=np.int64)
    counts = np.bincount(seq_all, minlength=n)
    S = int(counts.max()) + 1                                  # one padding column at least in every row
    marks = np.zeros((n, S, K), dtype=bool)
    t_arr = np.full((n, S), np.nan)
    order = np.argsort(seq_all, kind="stable")                 # keeps time order within a sequence
    pos = np.concatenate([np.arange(c) for c in counts]) if len(seq_all) else np.zeros(0, dtype=np.int64)
    marks[seq_all[order], pos, k_all[order]] = True
    t_arr[seq_all[order], pos] = t_all[order]
    dt_arr = np.diff(t_arr, axis=1, prepend=0.0)               # first gap counts from the window start
    dt_arr[np.isnan(dt_arr)] = 4.0 * float(duration) + 1.0     # padding: beyond the horizon
    stored = stored.cpu().numpy()

    def rows_stats(lo: int, hi: int) -> Dict[str, object]:
        """Statistics of the sequences lo .. hi - 1."""
        t_g = t_all[(seq_all >= lo) & (seq_all < hi)]
        in_win = t_g <= duration
        n_first = int((in_win & (t_g <= 0.5 * duration)).sum())
        n_second = int(in_win.sum()) - n_first
        n_branch = float(stored[lo:hi].sum()) / max(len(t_g), 1)
        return {"gaps_over_200_proposals": 0, "arrivals": int(len(t_g)), "n_seq": int(hi - lo),
                "rate": float(in_win.sum()) / max((hi - lo) * float(duration), 1e-9),
                "first_half_over_second_half": (n_first / n_second) if n_second > 0 else float("nan"),
                # stored arrivals one arrival adds, and the stationary rate it implies with the reference rate
                "sim_n_branch": n_branch,
                "sim_stationary_rate": (float(ref_rate) / (1.0 - n_branch)) if n_branch < 1 else float("inf")}

    stats = {"sampler": "ogata-thinning-window-bound", "model": getattr(dec, "model_tag", "mimic6_exact"), "kappa": kappa,
             "emitters": s, "emitters_trained": s_trained, "gain": weight * s, "weight": weight,
             "lam_star": float(ell_plus), "ceiling": float(ell_plus),
             "accept_rate": n_acc / max(n_prop, 1), "iterations": iters, "final_chunk": chunk,
             "max_rate_over_ceiling": max_rate / float(ell_plus), "max_rate": max_rate,
             "dark_rate": float(ref_rate), "burn_in": float(burn_in),
             "sequences_at_event_cap": int((n_events >= EXACT_EVENT_CAP).sum()),
             "max_rate_over_local_bound": max_ratio, "proposals_per_arrival": n_prop / max(n_acc, 1),
             "thinning_rounds_per_step": rounds / max(iters, 1)}
    stats.update(rows_stats(0, n))
    LAST_THINNING_STATS.clear(); LAST_THINNING_STATS.update(stats)
    print("THINNING_EXACT " + json.dumps(stats), flush=True)
    LAST_THINNING_GROUP_STATS.clear()
    if groups > 1:
        per = n // groups
        for g_i in range(groups):
            LAST_THINNING_GROUP_STATS.append(rows_stats(g_i * per, (g_i + 1) * per))
            print(f"THINNING_EXACT_GROUP {g_i} " + json.dumps(LAST_THINNING_GROUP_STATS[-1]), flush=True)
    return marks, dt_arr, np.cumsum(dt_arr, axis=1)


def simulate_stream_closed(model, batch, device, n_seq: int, seed: int, duration: float,
                           init_packed=None, burn_in: float = 0.0, groups: int = 1,
                           method: Optional[str] = None, chunk: int = 8
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sampling for a decoder whose compensator has a closed form
    (mimic2, M10).  Two methods, both exact, with the same law:

    inversion   per arrival draw E ~ Exp(1), solve kappa * Lambda(u) = E for
                the gap u.  Every sequence advances by one arrival per
                iteration.
    thinning    Ogata's thinning under a LOCAL bound.  Between arrivals the
                rate of this decoder never rises (the field only decays), so
                the rate at the current elapsed time dominates the rest of the
                gap.  Per iteration each sequence draws `chunk` consecutive
                proposal times at that rate, the rate is evaluated at all of
                them, and the first accepted proposal is the next arrival; a
                sequence with no acceptance continues from its last proposal
                with the (lower) rate there as its new bound.  The global
                ceiling s (gamma_max + d) is not used: with a microsecond mode
                it is about 1e9 per second and nearly every proposal under it
                would be rejected.

    Either way the type is drawn from the mark distribution at the left limit
    and the decoder's update is applied; every sequence keeps its own clock.

    Same contract as simulate_stream_thinning_exact (which hands over to this
    function): fixed duration, optional burn-in whose arrivals are discarded,
    `groups` equal blocks of rows, statistics in LAST_THINNING_STATS /
    LAST_THINNING_GROUP_STATS, and the same three padded arrays returned.
    """
    dec = model.decoder
    if getattr(dec, "is_mimic4", False):
        # one emitter per type: its own thinning bound and its own meaning of kappa
        return simulate_stream_mimic4(model, batch, device, n_seq, seed, duration, init_packed=init_packed,
                                      burn_in=burn_in, groups=groups, method=method, chunk=chunk)
    if getattr(dec, "is_mimic6_exact", False):
        # mimic6 as s emitters with their own states: kappa is the number of emitters
        return simulate_stream_mimic6_exact(model, batch, device, n_seq, seed, duration, init_packed=init_packed,
                                            burn_in=burn_in, groups=groups, method=method, chunk=chunk)
    if getattr(dec, "is_mimic6", False):
        # colour = type: a reference per colour, so the rate can rise inside a gap (a bound over a window)
        return simulate_stream_mimic6(model, batch, device, n_seq, seed, duration, init_packed=init_packed,
                                      burn_in=burn_in, groups=groups, method=method, chunk=chunk)
    method = method or CLOSED_SAMPLER
    if method not in ("inversion", "thinning"):
        raise ValueError(f"closed-form sampler must be 'inversion' or 'thinning', got {method!r}")
    if duration <= 0:
        raise ValueError("exact sampling runs in fixed-duration mode (--rollout-duration > 0)")
    torch.manual_seed(seed)
    kappa = float(getattr(model, "_sim_rate_k", 1.0))
    floor, ell_plus = dec.rate_bounds()
    nf = int(dec.n)
    with torch.no_grad():
        if init_packed is not None:
            n = min(n_seq, init_packed.shape[0])
            carry = init_packed[:n].to(device).clone()
        else:
            n = min(n_seq, batch["input_marks"].shape[0])
            marks0 = batch["input_marks"][:n].float().to(device)
            dts0 = batch["input_times"][:n].float().clamp_min(0.0).to(device)
            carry = _observed_states(dec, marks0, dts0)[:, -1]
        groups = int(groups)
        if groups < 1 or n % groups != 0:
            raise ValueError(f"{n} sequences cannot be split into {groups} equal groups")
        K = int(model.num_channels)
        f64 = torch.float32 if device.type == "mps" else torch.float64
        # a state given in carry form [L*H | field] -> packed form [L*H | held anchors | field]
        # (the anchors are not read on the consistent query path)
        LH = int(dec.num_layers) * int(dec.recurrent_hidden_size)
        if carry.shape[-1] == LH + nf:
            pad = carry.new_zeros(n, (int(dec.num_layers) - 1) * int(dec.recurrent_hidden_size))
            carry = torch.cat([carry[:, :LH], pad, carry[:, -nf:]], dim=1)
        gain = float(dec.gain()) * kappa
        cum = torch.zeros(n, device=device, dtype=f64)      # time of the last arrival
        tau0 = torch.zeros(n, device=device, dtype=f64)     # thinning: time since the last arrival
        horizon = float(burn_in) + float(duration)
        done = torch.zeros(n, dtype=torch.bool, device=device)
        n_events = torch.zeros(n, dtype=torch.long, device=device)
        ar = torch.arange(n, device=device)
        ev_seq, ev_dt, ev_k = [], [], []
        trace = FIELD_TRACE is not None
        ev_left, ev_jump, ev_fac = [], [], []
        iters = n_prop = n_acc = rounds = 0
        max_rate = max_ratio = 0.0
        stored = torch.zeros(n, device=device, dtype=f64)   # stored arrivals added by recorded arrivals
        while not bool(done.all()):
            iters += 1
            psi0 = carry[:, -nf:].to(f64)
            live = ~done
            if method == "inversion":
                e = torch.empty(n, device=device, dtype=f64).exponential_(1.0)
                u = dec.invert_compensator(psi0, e, scale=kappa)            # [n]
                left = dec._decay_field(psi0, u)
                hit = live
                tau_next = tau0
            else:
                # Thinning rounds touch the field only (no backbone), so they are
                # repeated until every live sequence has its next arrival or has
                # passed the horizon; the decoder is then stepped once for all.
                u = torch.zeros(n, device=device, dtype=f64)
                left = psi0.clone()
                hit = torch.zeros(n, dtype=torch.bool, device=device)
                tau = tau0.clone()
                pend = live.clone()
                while bool(pend.any()):
                    rows = pend.nonzero(as_tuple=True)[0]
                    p0, t0 = psi0[rows], tau[rows]
                    lam_star = kappa * dec.field_rate(dec._decay_field(p0, t0))            # local bound
                    e = torch.empty(rows.numel(), chunk, device=device, dtype=f64).exponential_(1.0)
                    t_c = t0.unsqueeze(1) + (e / lam_star.unsqueeze(1)).cumsum(dim=1)       # [m, chunk]
                    f_c = dec._decay_field(p0.unsqueeze(1), t_c)                            # [m, chunk, nf]
                    ratio = kappa * dec.field_rate(f_c) / lam_star.unsqueeze(1)             # <= 1
                    max_ratio = max(max_ratio, float(ratio.max()))
                    acc = torch.rand(rows.numel(), chunk, device=device, dtype=f64) <= ratio
                    h = acc.any(dim=1)
                    first = acc.to(torch.uint8).argmax(dim=1)                               # first accepted proposal
                    am = torch.arange(rows.numel(), device=device)
                    u[rows[h]] = t_c[am, first][h]
                    left[rows[h]] = f_c[am, first][h]
                    hit[rows[h]] = True
                    n_prop += int(torch.where(h, first + 1, torch.full_like(first, chunk)).sum())
                    n_acc += int(h.sum())
                    tau[rows] = torch.where(h, tau[rows], t_c[:, -1])                       # no hit: on to the last proposal
                    over = ~h & (cum[rows] + tau[rows] >= horizon)                          # ran out of time, no arrival
                    done[rows[over]] = True
                    pend[rows[h | over]] = False
                    rounds += 1
                tau_next = tau0                             # stays zero: every sequence either arrived or ended
            if bool(hit.any()):
                rel = dec.field_type_rates(left)                            # [n, K], rate_e / s
                idx = torch.multinomial((rel / rel.sum(dim=-1, keepdim=True)).float().clamp_min(1e-30), 1).squeeze(1)
                new_set = torch.zeros(n, K, device=device)
                new_set.scatter_(1, idx.unsqueeze(1), 1.0)
                cum_new = cum + u
                rec = hit & (cum_new > burn_in)             # arrivals of the measured window
                packed_new, _ = _carry_step(dec, carry, new_set,
                                            torch.where(hit, u, torch.ones_like(u)).to(carry.dtype))
                l2 = (left * left).sum(dim=-1)
                r2 = (packed_new[:, -nf:].to(f64) ** 2).sum(dim=-1)
                stored += gain * (torch.log1p(r2) - torch.log1p(l2)) * rec.to(f64)
                max_rate = max(max_rate, float((kappa * dec.field_rate(packed_new[:, -nf:].to(f64)))[hit].max()))
                carry = torch.where(hit.unsqueeze(1), packed_new, carry)
                cum = torch.where(hit, cum_new, cum)
                n_events += rec.long()
                sel = rec.nonzero(as_tuple=True)[0]
                if sel.numel() > 0:
                    # stored as time since the end of the burn-in
                    ev_seq.append(sel.cpu()); ev_dt.append((cum_new[sel] - burn_in).double().cpu())
                    ev_k.append(idx[sel].cpu())
                    if trace:
                        ev_left.append(left[sel].float().cpu())
                        if getattr(dec, "backaction", False):
                            # M6h: right = f * left + jump.  f is recomputed here from this loop's
                            # left limit; the decoder used its own (carried in its dtype), so the
                            # jump stored for an arrival with a large |f| is not reliable and the
                            # trace report leaves those arrivals out of its jump statistics.
                            fac = dec.click_factors(left[sel], idx[sel])
                            ev_fac.append(fac.double().cpu())
                            ev_jump.append((packed_new[sel, -nf:].to(f64) - fac.unsqueeze(-1) * left[sel]).float().cpu())
                        else:
                            ev_jump.append((packed_new[sel, -nf:].to(f64) - left[sel]).float().cpu())
            tau0 = tau_next
            done = done | (cum + tau0 >= horizon) | (n_events >= EXACT_EVENT_CAP)
            if method == "thinning" and iters % 50 == 0:   # about one expected acceptance per round
                chunk = int(min(64, max(4, math.ceil(n_prop / max(n_acc, 1)))))
    if max_ratio > 1.0 + 1e-9:
        raise RuntimeError(f"rate exceeded its local bound (max lambda / bound = {max_ratio:.12f}); "
                           "the rate of this decoder is not monotone inside a gap")
    seq_all = torch.cat(ev_seq).numpy() if ev_seq else np.zeros(0, dtype=np.int64)
    t_all = torch.cat(ev_dt).numpy() if ev_dt else np.zeros(0)  # arrival times in the measured window
    k_all = torch.cat(ev_k).numpy() if ev_k else np.zeros(0, dtype=np.int64)
    counts = np.bincount(seq_all, minlength=n)
    S = int(counts.max()) + 1                                  # one padding column at least in every row
    marks = np.zeros((n, S, K), dtype=bool)
    t_arr = np.full((n, S), np.nan)
    order = np.argsort(seq_all, kind="stable")                 # keeps time order within a sequence
    pos = np.concatenate([np.arange(c) for c in counts]) if len(seq_all) else np.zeros(0, dtype=np.int64)
    marks[seq_all[order], pos, k_all[order]] = True
    t_arr[seq_all[order], pos] = t_all[order]
    dt_arr = np.diff(t_arr, axis=1, prepend=0.0)               # first gap counts from the window start
    dt_arr[np.isnan(dt_arr)] = 4.0 * float(duration) + 1.0     # padding: beyond the horizon
    stored = stored.cpu().numpy()
    if trace:
        FIELD_TRACE.clear()
        FIELD_TRACE.update(
            seq=seq_all.astype(np.int32), t=t_all, type=k_all.astype(np.int16),
            left=torch.cat(ev_left).numpy() if ev_left else np.zeros((0, nf), dtype=np.float32),
            jump=torch.cat(ev_jump).numpy() if ev_jump else np.zeros((0, nf), dtype=np.float32),
            memories=(1.0 / dec.omega).double().cpu().numpy(), channel_modes=int(dec.R),
            gain=float(dec.gain()), dark=float(dec.dark().sum()), kappa=kappa,
            duration=float(duration), burn_in=float(burn_in), n_seq=int(n), groups=int(groups))
        if getattr(dec, "backaction", False):
            # factor of the click at each arrival (M6h); `jump` is then right - factor * left
            FIELD_TRACE["factor"] = torch.cat(ev_fac).numpy() if ev_fac else np.zeros(0)
        if getattr(dec, "sorter", "free") == "sides":
            # mimic5: +1 for a mode that is even under the exchange of bid and ask, -1 for an odd one
            FIELD_TRACE["parity"] = dec.mode_parity.double().cpu().numpy()

    def rows_stats(lo: int, hi: int) -> Dict[str, object]:
        """Statistics of the sequences lo .. hi - 1."""
        t_g = t_all[(seq_all >= lo) & (seq_all < hi)]
        in_win = t_g <= duration
        n_first = int((in_win & (t_g <= 0.5 * duration)).sum())
        n_second = int(in_win.sum()) - n_first
        n_branch = float(stored[lo:hi].sum()) / max(len(t_g), 1)
        return {"gaps_over_200_proposals": 0, "arrivals": int(len(t_g)), "n_seq": int(hi - lo),
                "rate": float(in_win.sum()) / max((hi - lo) * float(duration), 1e-9),
                "first_half_over_second_half": (n_first / n_second) if n_second > 0 else float("nan"),
                # stored arrivals one arrival adds, and the stationary rate it implies with the dark rate
                "sim_n_branch": n_branch,
                "sim_stationary_rate": (kappa * floor / (1.0 - n_branch)) if n_branch < 1 else float("inf")}

    stats = {"sampler": "inversion-exact" if method == "inversion" else "ogata-thinning-local-bound",
             "lam_star": kappa * float(ell_plus), "ceiling": float(ell_plus),
             "accept_rate": 1.0 if method == "inversion" else n_acc / max(n_prop, 1),
             "iterations": iters, "final_chunk": 1 if method == "inversion" else chunk,
             "max_rate_over_ceiling": max_rate / (kappa * float(ell_plus)), "max_rate": max_rate,
             "dark_rate": kappa * float(floor), "burn_in": float(burn_in),
             # sequences ended by EXACT_EVENT_CAP, not by the horizon (their rate is then a lower bound)
             "sequences_at_event_cap": int((n_events >= EXACT_EVENT_CAP).sum())}
    if method == "thinning":
        stats.update({"max_rate_over_local_bound": max_ratio, "proposals_per_arrival": n_prop / max(n_acc, 1),
                      "thinning_rounds_per_step": rounds / max(iters, 1)})
    stats.update(rows_stats(0, n))
    LAST_THINNING_STATS.clear(); LAST_THINNING_STATS.update(stats)
    print("THINNING_EXACT " + json.dumps(stats), flush=True)
    LAST_THINNING_GROUP_STATS.clear()
    if groups > 1:
        per = n // groups
        for g in range(groups):
            LAST_THINNING_GROUP_STATS.append(rows_stats(g * per, (g + 1) * per))
            print(f"THINNING_EXACT_GROUP {g} " + json.dumps(LAST_THINNING_GROUP_STATS[-1]), flush=True)
    return marks, dt_arr, np.cumsum(dt_arr, axis=1)


def simulate_stream_thinning_exact(model, batch, device, steps: int, n_seq: int, seed: int,
                                   duration: float = 0.0, init_packed=None, chunk: int = 32,
                                   burn_in: float = 0.0, groups: int = 1,
                                   **_unused) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact thinning against the constant ceiling kappa * lambda_bar
    (Algorithm 1 of the interference method), vectorised.

    Differences from simulate_stream_thinning, which it otherwise matches:
      * no cap on proposals per gap (the older sampler force-accepts the
        200th proposal, which truncates long quiet gaps at 200 / lam_star);
      * every sequence keeps its own clock.  Per iteration each sequence
        draws `chunk` consecutive proposal times, the rate is evaluated at
        all of them in one query, and the first accepted proposal becomes
        that sequence's next arrival.  Later proposals of the chunk are
        discarded, which is valid because the proposal process restarts at
        an arrival; a sequence with no acceptance continues from its last
        proposal.  The chunk size adapts to ~3 expected acceptances.
      * the mark is drawn from the mark distribution of the same query.
      * burn_in > 0: the model first runs free for that many seconds and
        those arrivals are discarded; the returned stream starts at the end
        of the burn-in (clock re-zeroed).  A rollout started from real
        history carries the real stream's state, which the model's own
        samples need not reproduce (a slowly decaying state relaxes for
        several memories); without a burn-in that relaxation is a trend in
        the measured rate, and a trend inflates count dispersion at long
        scales.  With it, the measured window is the model's own regime.
      * groups > 1: the n sequences are `groups` equal blocks of rows (block
        g is rows g*n/groups .. (g+1)*n/groups - 1), e.g. several rollout
        seeds drawn in one batch.  Every sequence has its own clock and its
        own draws, so the blocks are independent rollouts; the per-block
        statistics go to LAST_THINNING_GROUP_STATS.

    Fixed-duration mode only; needs a decoder with rate_bounds() and a
    carried state.  Returns (marks [n, S, K] bool, dt [n, S], cum [n, S]);
    rows are padded past each sequence's last arrival with a gap larger than
    the duration, so `cum <= duration` selects exactly the real arrivals.
    Every row has at least one padding column, so its last `cum` is beyond
    the duration: the whole duration was observed, however early the row's
    last arrival came (_observed_span reads this).
    """
    dec = model.decoder
    if not hasattr(dec, "rate_bounds"):
        raise ValueError("exact thinning needs a decoder with a closed-form rate bound")
    if duration <= 0:
        raise ValueError("exact thinning runs in fixed-duration mode (--rollout-duration > 0)")
    if not _carry_supported(dec) or hasattr(dec, "init_carry"):
        raise ValueError("exact thinning needs a packed carried state (S2P2 family)")
    if getattr(dec, "closed_compensator", False):
        # A closed-form compensator is inverted directly: exact, and no
        # proposals against a ceiling that the fastest mode makes useless.
        return simulate_stream_closed(model, batch, device, n_seq, seed, duration=duration,
                                      init_packed=init_packed, burn_in=burn_in, groups=groups)
    torch.manual_seed(seed)
    _, ell_plus = dec.rate_bounds()
    lam_star = float(ell_plus) * float(getattr(model, "_sim_rate_k", 1.0))
    is_intf = bool(getattr(dec, "is_intf", False))
    with torch.no_grad():
        if init_packed is not None:
            n = min(n_seq, init_packed.shape[0])
            carry = init_packed[:n].to(device).clone()
        else:
            n = min(n_seq, batch["input_marks"].shape[0])
            marks0 = batch["input_marks"][:n].float().to(device)
            dts0 = batch["input_times"][:n].float().clamp_min(0.0).to(device)
            carry, _ = _carry_init(dec, marks0, torch.cumsum(dts0, dim=1))
        groups = int(groups)
        if groups < 1 or n % groups != 0:
            raise ValueError(f"{n} sequences cannot be split into {groups} equal groups")
        K = int(model.num_channels)
        f64 = torch.float32 if device.type == "mps" else torch.float64
        zbuf = torch.zeros(n, 1, device=device)
        tau0 = torch.zeros(n, device=device, dtype=f64)     # time since the last arrival
        cum = torch.zeros(n, device=device, dtype=f64)      # time of the last arrival
        horizon = float(burn_in) + float(duration)
        done = torch.zeros(n, dtype=torch.bool, device=device)
        props_gap = torch.zeros(n, dtype=torch.long, device=device)
        n_events = torch.zeros(n, dtype=torch.long, device=device)
        ar = torch.arange(n, device=device)
        ev_seq, ev_dt, ev_k = [], [], []
        n_prop = n_acc = iters = 0
        max_ratio = 0.0
        long_gaps = torch.zeros(n, dtype=torch.long, device=device)   # per sequence
        if is_intf:
            R = dec.R
            omega2 = 2.0 * dec.omega.to(device=device, dtype=f64)
            int_z2 = torch.zeros(n, R, device=device, dtype=f64)      # per sequence, pooled at the end
            int_d = torch.zeros(n, R, device=device, dtype=f64)
            t_int = torch.zeros(n, device=device, dtype=f64)
        while not bool(done.all()):
            iters += 1
            e = torch.empty(n, chunk, device=device, dtype=f64).exponential_(lam_star)
            t_c = tau0.unsqueeze(1) + e.cumsum(dim=1)                       # [n, chunk]
            d = _distribution_at_dts(model, carry.unsqueeze(1), zbuf, t_c.float())
            ratio = d["total_intensity"].squeeze(-1).to(f64) / lam_star     # [n, chunk]
            max_ratio = max(max_ratio, float(ratio.max()))
            acc = torch.rand(n, chunk, device=device, dtype=f64) <= ratio
            hit = acc.any(dim=1) & ~done
            first = acc.to(torch.uint8).argmax(dim=1)                       # first accepted proposal
            dt_new = t_c[ar, first]
            used = torch.where(hit, first + 1, torch.full_like(first, chunk))
            live = ~done
            n_prop += int(used[live].sum())
            n_acc += int(hit.sum())
            props_gap = props_gap + torch.where(live, used, torch.zeros_like(used))
            if bool(hit.any()):
                probs = d["item_probability"][ar, first].float()
                idx = torch.multinomial(probs.clamp_min(1e-12), 1).squeeze(1)
                new_set = torch.zeros(n, K, device=device)
                new_set.scatter_(1, idx.unsqueeze(1), 1.0)
                cum_new = cum + dt_new
                rec = hit & (cum_new > burn_in)             # arrivals of the measured window
                if is_intf:
                    # time integrals of Z_r^2 and D_r over the gaps just closed
                    c_prev = carry[:, -2 * R:].to(f64)
                    w = (1.0 - torch.exp(-omega2 * dt_new.unsqueeze(1))) / omega2
                    hm = rec.unsqueeze(1).to(f64)
                    int_z2 += c_prev[:, :R] ** 2 * w * hm
                    int_d += c_prev[:, R:] * w * hm
                    t_int += dt_new * rec.to(f64)
                packed_new, _ = _carry_step(
                    dec, carry, new_set, torch.where(hit, dt_new, torch.ones_like(dt_new)).float())
                carry = torch.where(hit.unsqueeze(1), packed_new, carry)
                cum = torch.where(hit, cum_new, cum)
                n_events += rec.long()
                long_gaps += (rec & (props_gap > 200)).long()
                sel = rec.nonzero(as_tuple=True)[0]
                if sel.numel() > 0:
                    # stored as time since the end of the burn-in
                    ev_seq.append(sel.cpu()); ev_dt.append((cum_new[sel] - burn_in).double().cpu())
                    ev_k.append(idx[sel].cpu())
            props_gap = torch.where(hit, torch.zeros_like(props_gap), props_gap)
            tau0 = torch.where(hit, torch.zeros_like(tau0), t_c[:, -1])
            done = done | (cum + tau0 >= horizon) | (n_events >= EXACT_EVENT_CAP)
            if iters % 50 == 0:        # ~3 expected acceptances per sequence per chunk
                chunk = int(min(512, max(8, math.ceil(3.0 * n_prop / max(n_acc, 1)))))
    if max_ratio > 1.0 + 1e-4:
        raise RuntimeError(f"rate exceeded the thinning ceiling (max lambda/lam_star = {max_ratio:.6f}); "
                           "the dominating rate is not valid for this decoder")
    seq_all = torch.cat(ev_seq).numpy() if ev_seq else np.zeros(0, dtype=np.int64)
    t_all = torch.cat(ev_dt).numpy() if ev_dt else np.zeros(0)  # arrival times in the measured window
    k_all = torch.cat(ev_k).numpy() if ev_k else np.zeros(0, dtype=np.int64)
    counts = np.bincount(seq_all, minlength=n)
    S = int(counts.max()) + 1                                  # one padding column at least in every row
    marks = np.zeros((n, S, K), dtype=bool)
    t_arr = np.full((n, S), np.nan)
    order = np.argsort(seq_all, kind="stable")                 # keeps time order within a sequence
    pos = np.concatenate([np.arange(c) for c in counts]) if len(seq_all) else np.zeros(0, dtype=np.int64)
    marks[seq_all[order], pos, k_all[order]] = True
    t_arr[seq_all[order], pos] = t_all[order]
    dt_arr = np.diff(t_arr, axis=1, prepend=0.0)               # first gap counts from the window start
    dt_arr[np.isnan(dt_arr)] = 4.0 * float(duration) + 1.0     # padding: beyond the horizon
    long_gaps = long_gaps.cpu().numpy()

    def rows_stats(lo: int, hi: int) -> Dict[str, object]:
        """Statistics of the sequences lo .. hi - 1."""
        t_g = t_all[(seq_all >= lo) & (seq_all < hi)]
        in_win = t_g <= duration
        n_first = int((in_win & (t_g <= 0.5 * duration)).sum())
        n_second = int(in_win.sum()) - n_first
        st = {"gaps_over_200_proposals": int(long_gaps[lo:hi].sum()),
              "arrivals": int(len(t_g)), "n_seq": int(hi - lo),
              "rate": float(in_win.sum()) / max((hi - lo) * float(duration), 1e-9),
              # stationarity of the measured window: arrivals in its first half over its second half
              "first_half_over_second_half": (n_first / n_second) if n_second > 0 else float("nan")}
        if is_intf and float(t_int[lo:hi].sum()) > 0:
            tt = t_int[lo:hi].sum()
            z2 = (int_z2[lo:hi].sum(dim=0) / tt).tolist(); dd = (int_d[lo:hi].sum(dim=0) / tt).tolist()
            st.update({"sim_z2": z2, "sim_d": dd,
                       "sim_cross_over_self": [(a - b) / b if b > 0 else float("nan") for a, b in zip(z2, dd)]})
        return st

    stats = {"sampler": "thinning-exact", "lam_star": lam_star, "ceiling": float(ell_plus),
             "accept_rate": n_acc / max(n_prop, 1), "iterations": iters, "final_chunk": chunk,
             "max_rate_over_ceiling": max_ratio, "burn_in": float(burn_in),
             # sequences ended by EXACT_EVENT_CAP, not by the horizon (their rate is then a lower bound)
             "sequences_at_event_cap": int((n_events >= EXACT_EVENT_CAP).sum())}
    stats.update(rows_stats(0, n))
    LAST_THINNING_STATS.clear(); LAST_THINNING_STATS.update(stats)
    print("THINNING_EXACT " + json.dumps(stats), flush=True)
    LAST_THINNING_GROUP_STATS.clear()
    if groups > 1:
        per = n // groups
        for g in range(groups):
            LAST_THINNING_GROUP_STATS.append(rows_stats(g * per, (g + 1) * per))
            print(f"THINNING_EXACT_GROUP {g} " + json.dumps(LAST_THINNING_GROUP_STATS[-1]), flush=True)
    return marks, dt_arr, np.cumsum(dt_arr, axis=1)


# ---------------------------------------------------------------------------
# Post-hoc rate calibration: a simulation-time multiplier k on the total (and
# per-channel) intensity, applied in the query helpers. Uniform scaling is
# MARK-PRESERVING for every decoder in the harness (the type distribution is a
# ratio / separate head), so any model can be calibrated; for SS2P2 the scaled
# thinning ceiling k*s*softplus(c) remains an EXACT dominating rate (the
# certificate survives calibration -- unique to the bounded factorized head).
# ---------------------------------------------------------------------------

def _observed_span(cum_i: np.ndarray, duration: float) -> float:
    """Seconds of one fixed-duration sequence that were observed.  It is the
    duration itself whenever the sampler carried the sequence to it (its last
    cumulative time is then at or beyond the duration: an arrival past it, or
    the padding of the exact samplers), however early the last arrival inside
    the window came.  Only a sequence that a step cap stopped early was
    observed for less: up to its last arrival."""
    if len(cum_i) == 0 or float(cum_i[-1]) >= duration:
        return float(duration)
    return float(cum_i[-1])


def _measured_rate(marks, dt, cum, duration: float) -> float:
    """Arrivals per second of a rollout.  Fixed-duration mode: the arrivals
    up to `duration` over the observed time (_observed_span), so a sequence
    that goes quiet before the end is not read as a shorter, busier one.
    Fixed-steps mode: arrivals over the time they span."""
    n_ev, t_tot = 0, 0.0
    for i in range(marks.shape[0]):
        if duration > 0:
            n_ev += int((cum[i] <= duration).sum()); t_tot += _observed_span(cum[i], duration)
        else:
            n_ev += len(dt[i]); t_tot += float(dt[i].sum())
    return n_ev / max(t_tot, 1e-9)


def calibrate_rate(model, batch, device, target: float, sampler_kwargs: dict,
                   probe_duration: float = 120.0, probe_seq: int = 8,
                   tol: float = 0.05, max_iter: int = 10, sim_fn=None,
                   bracket_step: float = 4.0) -> float:
    """Bisect the sim-time multiplier k until the free-run rate matches
    `target`. The closed-loop rate is monotone in k (higher rate -> more events
    -> more excitation), but not linear, hence root-finding on short probe
    rollouts. Leaves model._sim_rate_k at the calibrated value; returns k.
    `batch` should come from the CALIBRATION split (validation), never test.

    STRICT: raises RuntimeError if the target cannot be bracketed within
    k in [1e-4, 256] or if the accepted k's probe rate misses the tolerance --
    a calibration constant is never silently accepted.

    Near-critical models can defeat bisection without being miscalibrated:
    the probe-rate standard error scales like sqrt(Fano * R / T_total), which
    at n ~ 0.99 (probe Fano in the hundreds) exceeds `tol`, so successive
    probes straddle the target non-monotonically and the bracket collapses on
    noise. Fallback: pool ALL probes and fit the kappa-scaled Hawkes rate law
    E[rate](k) = k*mu / (1 - k*nu), i.e. 1/rate LINEAR in 1/k, solve for k,
    then confirm with a high-precision probe (4x sequences, 3 averaged
    seeds). The converged bisection path is unchanged, and acceptance is
    still gated on the same `tol` -- just against a pooled low-noise
    estimate instead of one noisy probe.

    `bracket_step` is the factor by which k is moved while bracketing the
    target (default 4). It changes only which probes are run, never what is
    accepted. A model whose rate rises steeply in k is better bracketed with
    a small step (1.25): a x4 step from an under-firing k = 1 puts a probe
    near the thinning ceiling, which costs hours and adds no information.
    """
    if not bracket_step > 1.0:
        raise ValueError(f"bracket_step must exceed 1, got {bracket_step}")
    probes: list = []                     # (k, rate) pool for the fallback fit
    # sim_fn: the sampler used for the probes (same signature as
    # simulate_stream); default is the grid-inversion sampler.
    sim = sim_fn or simulate_stream

    def probe(k: float, n_seq: int = probe_seq, seed: int = 777) -> float:
        model._sim_rate_k = k
        m, d, c = sim(model, batch, device, steps=0, n_seq=n_seq,
                      duration=probe_duration, seed=seed, **sampler_kwargs)
        r = _measured_rate(m, d, c, probe_duration)
        print(f"  CAL probe k={k:.4f} -> rate {r:.3f} (target {target:.3f})", flush=True)
        probes.append((k, r))
        return r

    lo, hi = 1.0, 1.0
    r1 = probe(1.0)
    if abs(r1 - target) / target <= tol:
        model._sim_rate_k = 1.0
        return 1.0
    if r1 > target:                       # over-firing: bracket downward
        r_lo = r1
        while r_lo > target:
            lo = lo / bracket_step
            if lo < 1e-4:
                raise RuntimeError(f"calibration failed to bracket target {target:.3f} "
                                   f"from above: rate {r_lo:.3f} at k={lo * bracket_step:.2e}")
            r_lo = probe(lo)
        hi = lo * bracket_step
    else:                                 # under-firing: bracket upward
        r_hi = r1
        while r_hi < target:
            hi = hi * bracket_step
            if hi > 256.0:
                raise RuntimeError(f"calibration failed to bracket target {target:.3f} "
                                   f"from below: rate {r_hi:.3f} at k={hi / bracket_step:.2e}")
            r_hi = probe(hi)
        lo = hi / bracket_step
    k, ok = math.sqrt(lo * hi), False
    for it in range(max_iter):
        k = math.sqrt(lo * hi)            # geometric bisection (k is a scale)
        r = probe(k)
        if abs(r - target) / target <= tol:
            if it < 4:
                ok = True
                break
            # A within-tol probe deep in the bisection is as likely noise as
            # signal (the bracket only gets this tight when probes disagree).
            # Confirm with 2 replicate seeds at 2x sequences; pool by
            # sequence count. On pooled miss, keep bisecting on the pooled
            # rate -- the replicates also feed the regression fallback.
            r_reps = [probe(k, n_seq=probe_seq * 2, seed=1777 + 1000 * j)
                      for j in range(2)]
            r = (r + 2.0 * sum(r_reps)) / 5.0
            print(f"  CAL deep-accept pooled rate {r:.3f} (1x+2x+2x seq)", flush=True)
            if abs(r - target) / target <= tol:
                ok = True
                break
        if r > target:
            hi = k
        else:
            lo = k
    if not ok:
        # ------- regression fallback: pooled fit of 1/rate = a*(1/k) + c -------
        print(f"CAL bisection exhausted (bracket [{lo:.4f}, {hi:.4f}]); "
              f"regression fallback over {len(probes)} pooled probes", flush=True)
        ks = np.array([p[0] for p in probes], dtype=float)
        rs = np.array([p[1] for p in probes], dtype=float)
        live = rs > 1e-6
        # The inverse-linear law is exact only for an unmodified linear Hawkes;
        # gates/warm-starts bend it far from the operating point. Fit LOCALLY:
        # probes within 3x of the target, topped up to >=4 with the nearest
        # (by |log(r/target)|) if the bracket walk left too few nearby.
        near = live & (rs > target / 3.0) & (rs < target * 3.0)
        if near.sum() < 4:
            order = np.argsort(np.abs(np.log(np.maximum(rs, 1e-6) / target)))
            for idx in order:
                if live[idx]:
                    near[idx] = True
                if near.sum() >= 4:
                    break
        if near.sum() < 3:
            raise RuntimeError(f"calibration did not converge to {tol:.0%} of target "
                               f"{target:.3f} within {max_iter} bisection steps "
                               f"(bracket [{lo:.4f}, {hi:.4f}]) and too few live probes "
                               f"({int(near.sum())}) for the regression fallback")
        X = np.stack([1.0 / ks[near], np.ones(int(near.sum()))], axis=1)
        (a_fit, c_fit), *_ = np.linalg.lstsq(X, 1.0 / rs[near], rcond=None)
        denom = 1.0 / target - float(c_fit)
        if a_fit <= 0 or denom <= 0:
            raise RuntimeError(f"calibration regression fallback non-physical "
                               f"(slope {a_fit:.4g}, denom {denom:.4g}); bisection bracket "
                               f"was [{lo:.4f}, {hi:.4f}], target {target:.3f}")
        k = float(np.clip(float(a_fit) / denom, ks.min(), ks.max()))
        print(f"  CAL fallback fit 1/r = {a_fit:.5f}/k + {c_fit:.5f} -> k={k:.4f}; "
              f"confirming at 4x{probe_seq} seq x 3 seeds", flush=True)
        r_conf = float(np.mean([probe(k, n_seq=probe_seq * 4, seed=777 + 1000 * j)
                                for j in range(3)]))
        rel = abs(r_conf - target) / target
        # The confirmation is a low-noise pooled measurement (12x the probe
        # sequences), so a miss here is the MODEL's razor-steep rate response
        # near criticality, not estimator noise -- no k does better. Accept up
        # to 2*tol and let the full-scale verify (the protocol gate, typically
        # looser) arbitrate; only a miss beyond that is a real failure.
        if rel > 2.0 * tol:
            raise RuntimeError(f"calibration regression fallback k={k:.4f} confirmed rate "
                               f"{r_conf:.3f} misses target {target:.3f} by {rel:.1%} "
                               f"(> relaxed {2.0 * tol:.0%}); bisection bracket "
                               f"[{lo:.4f}, {hi:.4f}]")
        note = "" if rel <= tol else f" (relaxed accept > {tol:.0%}; full-scale verify arbitrates)"
        print(f"CAL_FALLBACK_OK pooled-regression k={k:.4f}, high-precision rate "
              f"{r_conf:.3f} within {rel:.1%} of target{note}", flush=True)
    model._sim_rate_k = k
    print(f"CALIBRATED sim-time rate scale k={k:.4f} (probe within {tol:.0%} of target; "
          f"mark distribution unchanged; SS2P2 thinning ceiling scales identically)", flush=True)
    return k


def verify_calibration(model, batch, device, target: float, sampler_kwargs: dict,
                       duration: float, n_seq: int, tol: float, sim_fn=None) -> float:
    """Full-scale verification ON THE CALIBRATION SPLIT: one rollout at the
    final sequence count and horizon, fresh seed, val warm-starts. Certifies
    that k holds where it was fit; raises if outside `tol`. The TEST rollout
    is a measurement, never gated -- its rate deviation is REPORTED (rate_re,
    MC sd), since it also carries val->test context shift and rollout noise
    that are not calibration's to absorb."""
    m, d, c = (sim_fn or simulate_stream)(model, batch, device, steps=0, n_seq=n_seq,
                                          duration=duration, seed=778, **sampler_kwargs)
    r = _measured_rate(m, d, c, duration)
    rel = abs(r - target) / max(target, 1e-9)
    if rel > tol:
        raise RuntimeError(f"CAL_VERIFY_FAIL val-side full-scale rollout rate {r:.3f} "
                           f"misses target {target:.3f} by {rel:.1%} (> {tol:.0%})")
    print(f"CAL_VERIFY_OK val-side full-scale rate {r:.3f} within {rel:.1%} of "
          f"target {target:.3f} (n_seq={n_seq}, {duration:.0f}s)", flush=True)
    return r


def bucketize(marks: np.ndarray, dt: np.ndarray, sign: np.ndarray, moving: np.ndarray,
              bucket: float, duration: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregate one contiguous stream into (r [T], activity [T]) per time bucket.

    Arrival i sits at cumsum(dt)[i] on a clock that starts at 0, so dt[0] is
    the time from the start of the stream to its first arrival.  r is the
    signed count of the price-moving types; activity is the number of
    ARRIVALS (one per row, whatever the number of types the row carries, so a
    real arrival with several types counts like a simulated one).

    duration: seconds for which the stream was observed.  When given, the
    result has exactly the whole buckets of [0, duration): buckets after the
    last arrival are there as zeros (a stream that goes quiet is not cut
    short), and arrivals at or beyond the last whole bucket are left out.
    Without it the series ends with the bucket of the last arrival, which may
    be a partial one.
    """
    t = np.cumsum(np.asarray(dt, dtype=float))
    idx = np.floor(t / bucket).astype(np.int64)
    if duration is None:
        nb = int(idx[-1]) + 1 if len(idx) else 0
    else:
        nb = int(math.floor(float(duration) / bucket + 1e-9))
        keep = idx < nb
        if not bool(keep.all()):
            marks, idx = marks[keep], idx[keep]
    signed = marks[:, moving].astype(float) @ sign[moving]
    r = np.bincount(idx, weights=signed, minlength=nb).astype(float)
    a = np.bincount(idx, minlength=nb).astype(float)
    return r, a


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = float((x * x).sum())
    if denom <= 0:
        return np.zeros(max_lag)
    return np.array([(x[:-l] * x[l:]).sum() / denom for l in range(1, max_lag + 1)])


def excess_kurtosis(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    s = x.std()
    if s == 0:
        return 0.0
    return float(((x - x.mean()) ** 4).mean() / s ** 4 - 3.0)


def skewness(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    s = x.std()
    if s == 0:
        return 0.0
    return float(((x - x.mean()) ** 3).mean() / s ** 3)


def hill_index(x: np.ndarray, top_frac: float = 0.05) -> float:
    """Hill tail-index estimator on |x|: with the order statistics
    X_(1) >= X_(2) >= ..., 1 / mean_{i <= k} log(X_(i) / X_(k+1)), k = the top
    `top_frac` of ALL values (zeros count in the sample size, so the tail
    fraction is the same for a series with many empty buckets and one with
    few).  Larger = thinner tail.

    It equals the exponent only for a power-law tail.  A thin tail gives a
    finite value as well: hill_gaussian_reference() (6.0 at 5%) is what
    Gaussian data return, so read a value near or above it as "no heavy
    tail", not as an exponent.  NaN when fewer than 10 values lie above a
    positive threshold."""
    a = np.sort(np.abs(np.asarray(x, dtype=float)))
    n = len(a)
    k = min(int(n * top_frac), int((a > 0).sum()) - 1)       # the threshold X_(k+1) must be positive
    if k < 10:
        return float("nan")
    m = float(np.mean(np.log(a[n - k:] / a[n - k - 1])))
    return float(1.0 / m) if m > 0 else float("nan")


@functools.lru_cache(maxsize=None)
def hill_gaussian_reference(top_frac: float = 0.05) -> float:
    """The value hill_index converges to on Gaussian data: 1 / E[log(|X| / u) | |X| > u]
    with P(|X| > u) = top_frac."""
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid / math.sqrt(2.0)) > top_frac:
            lo = mid
        else:
            hi = mid
    u = 0.5 * (lo + hi)
    x = np.linspace(u, u + 12.0, 240001)
    w = np.exp(-0.5 * x * x)
    f = np.log(x / u) * w
    return float((w[1:] + w[:-1]).sum() / (f[1:] + f[:-1]).sum())


def fano(counts: np.ndarray, m: int) -> float:
    """POOLED Fano factor of the count in windows of m buckets: one variance
    over the whole series.  When the series is a concatenation of sequences,
    differences of the rate between sequences enter the variance; fact F5
    uses fano_within instead whenever the sequences are known."""
    nb = (len(counts) // m) * m
    if nb < m * 2:
        return float("nan")
    agg = counts[:nb].reshape(-1, m).sum(axis=1)
    mu = agg.mean()
    return float(agg.var() / mu) if mu > 0 else float("nan")


def fano_within(seqs, m: int) -> float:
    """Fano factor of the count in windows of m buckets INSIDE sequences.

    For every sequence (one rollout, or one real segment of the same length)
    the window counts are compared with the mean of that sequence: the
    variance (ddof 1) is taken per sequence, averaged over sequences, and
    divided by the mean window count over all sequences.  A rate that differs
    from one sequence to the next therefore does not count as clustering.
    Sequences with fewer than two whole windows are left out.  On sequences of
    equal length this is x.var(axis=1, ddof=1).mean() / x.mean(), the "Fano
    within" column of scripts/mimic2_field_trace.py.
    """
    variances, total, n_windows = [], 0.0, 0
    for c in seqs:
        c = np.asarray(c, dtype=float)
        nb = (len(c) // m) * m
        if nb < m * 2:
            continue
        agg = c[:nb].reshape(-1, m).sum(axis=1)
        variances.append(float(agg.var(ddof=1)))
        total += float(agg.sum()); n_windows += len(agg)
    if not variances or total <= 0:
        return float("nan")
    return float(np.mean(variances) / (total / n_windows))


def split_sequences(x: np.ndarray, n: int) -> List[np.ndarray]:
    """Consecutive pieces of n buckets of one long series (the tail is dropped)."""
    n = int(n)
    if n <= 0:
        return []
    return [x[i:i + n] for i in range(0, (len(x) // n) * n, n)]


def aggregate(x: np.ndarray, m: int) -> np.ndarray:
    nb = (len(x) // m) * m
    return x[:nb].reshape(-1, m).sum(axis=1)


def powerlaw_decay_exponent(ac: np.ndarray, n_obs: Optional[int] = None) -> float:
    """Exponent beta of ACF(lag) ~ lag^-beta, fitted on the LEADING lags whose
    autocorrelation is above the noise band 2 / sqrt(n_obs) (n_obs: the number
    of buckets behind the estimate; without it the band is 1e-4).  The fit
    stops at the first lag inside the band and needs five lags; otherwise NaN.

    Fitting every positive lag instead, as before, returned an exponent for
    white noise too (between -0.7 and 0.7 on 19200 buckets): the positive half
    of the noise was fitted."""
    ac = np.asarray(ac, dtype=float)
    band = 2.0 / math.sqrt(n_obs) if n_obs else 1e-4
    inside = np.nonzero(~(ac > band))[0]
    n_lead = int(inside[0]) if len(inside) else len(ac)
    if n_lead < 5:
        return float("nan")
    coef = np.polyfit(np.log(np.arange(1, n_lead + 1)), np.log(ac[:n_lead]), 1)
    return float(-coef[0])


def leverage_curve(r: np.ndarray, max_lag: int = 20) -> np.ndarray:
    out = []
    absr = np.abs(r)
    for k in range(1, max_lag + 1):
        a, b = r[:-k], absr[k:]
        if len(a) < 3 or a.std() == 0 or b.std() == 0:
            out.append(float("nan"))                 # undefined, not "no leverage"
        else:
            out.append(float(np.corrcoef(a, b)[0, 1]))
    return np.array(out)


def rescaled_returns(r: np.ndarray, w: int = 20) -> np.ndarray:
    """Returns of ONE sequence divided by a volatility estimated from their past.

    The squared volatility at bucket i is the equal-weight average of the
    mean square of the w buckets before i and the mean square of the whole
    sequence, both around the sequence mean; every bucket from the w-th on is
    returned.  The second term keeps a quiet window from giving a volatility
    near zero.  With the plain trailing standard deviation (the earlier
    form) an iid series came out with heavier tails than it has, the more so
    the sparser it is, and buckets after a constant window were dropped.  As
    it is now, the excess kurtosis of the result is about 0.07 for iid
    Gaussian data, stays near the raw value for an iid series, and falls
    below the raw value when the variance clusters."""
    c = np.asarray(r, dtype=float)
    if len(c) <= w:
        return np.zeros(0)
    c = c - c.mean()
    v = float((c * c).mean())
    if v <= 0:
        return np.zeros(0)
    cs = np.concatenate([[0.0], np.cumsum(c * c)])
    past = (cs[w:-1] - cs[:-w - 1]) / w              # mean square of buckets i-w .. i-1, for i = w .. n-1
    return c[w:] / np.sqrt(0.5 * (past + v))


def timescale_asymmetry(r: np.ndarray, m: int = 5) -> float:
    nb = (len(r) // m) * m
    blocks = r[:nb].reshape(-1, m)
    vc = np.abs(blocks.sum(axis=1))
    vf = np.abs(blocks).sum(axis=1)
    if len(vc) < 3 or min(vc[:-1].std(), vc[1:].std(), vf[:-1].std(), vf[1:].std()) == 0:
        return float("nan")
    c1 = np.corrcoef(vc[:-1], vf[1:])[0, 1]
    c2 = np.corrcoef(vf[:-1], vc[1:])[0, 1]
    return float(c1 - c2)


def _acf_or_nan(x: np.ndarray, max_lag: int) -> np.ndarray:
    """acf(), with NaN where it is undefined (not zero, which reads as
    "uncorrelated"): every lag of a constant series, and the lags for which a
    short series has fewer than two pairs."""
    x = np.asarray(x, dtype=float)
    out = np.full(max_lag, np.nan)
    if len(x) > 2 and x.std() > 0:
        n_lag = min(max_lag, len(x) - 2)
        out[:n_lag] = acf(x, n_lag)
    return out


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _over_sequences(stat, seqs, min_len: int = 2, shape: Tuple[int, ...] = ()):
    """Mean over sequences of a statistic computed on each sequence by itself
    (a number, or an array of shape `shape`), weighted with the sequence
    lengths; NaN entries and sequences shorter than `min_len` are left out.
    A sequence is an array, or a tuple of arrays of one length.  One sequence:
    the statistic of that sequence."""
    def length(s):
        return len(s[0]) if isinstance(s, tuple) else len(s)

    if len(seqs) == 1:
        return np.asarray(stat(seqs[0]), dtype=float)
    vals, wts = [], []
    for s in seqs:
        if length(s) >= min_len:
            vals.append(np.asarray(stat(s), dtype=float)); wts.append(float(length(s)))
    if not vals:
        return np.full(shape, np.nan)
    v = np.stack(vals)
    ok = np.isfinite(v)
    w = np.asarray(wts).reshape((-1,) + (1,) * (v.ndim - 1)) * ok
    tot = w.sum(axis=0)
    return np.where(tot > 0, (np.where(ok, v, 0.0) * w).sum(axis=0) / np.maximum(tot, 1e-300), np.nan)


def all_facts(r: np.ndarray, a: np.ndarray, max_lag: int = 50, a_seqs=None, r_seqs=None) -> Dict:
    """The facts of one (returns, activity) series.

    a_seqs: the activity series as a list of sequences (the rollouts, or the
    real segments, whose concatenation is `a`).  When given, F5 is the Fano
    factor inside sequences (fano_within) and the pooled value moves to
    f5_fano_pooled_vs_scale; without it F5 is the pooled value, as before.

    r_seqs: the return series as the same sequences (needs a_seqs).  When
    given, every other fact is computed inside sequences as well, so that a
    level which differs from one sequence to the next (the mean and variance
    of r, the mean of |r| and of the activity) does not enter, and no lag,
    rolling window or aggregation block crosses a sequence boundary:
      F1, F6, F8, F9  autocorrelations and the leverage curve of each
                      sequence, averaged over sequences (weights: lengths);
                      the F8 exponent is fitted on the averaged ACF of |r|;
      F10, F11        the statistic of each sequence, averaged the same way;
      F2, F3, F4, F7  moments of the returns pooled AFTER each sequence was
                      standardised with its own mean and standard deviation
                      at the bucket scale (F4: then summed in blocks inside
                      the sequence; F7: rescaled inside the sequence);
      Hill            on |r| / (standard deviation of its sequence), pooled.
    Without r_seqs the series is one sequence and the same code gives the
    pooled statistics.  A statistic that is undefined (a constant series) is
    NaN.

    An autocorrelation estimated on a sequence of n buckets with its own mean
    is biased by about -1/n (-0.002 at n = 600), so compare sequences of one
    length on the two sides, as _score_rollout does; f1_mean_abs_acf_noise_floor
    is what F1 returns for white noise of the same total length.
    """
    aggs = [1, 2, 5, 10, 20, 50]
    r = np.asarray(r, dtype=float)
    a = np.asarray(a, dtype=float)
    if r_seqs is not None:
        if (a_seqs is None or len(r_seqs) == 0 or len(a_seqs) != len(r_seqs)
                or any(len(x) != len(y) for x, y in zip(r_seqs, a_seqs))):
            raise ValueError("r_seqs needs a_seqs holding the same sequences (same number, same lengths)")
        rs = [np.asarray(x, dtype=float) for x in r_seqs]
        pairs = [(np.asarray(y, dtype=float), np.abs(x)) for x, y in zip(rs, a_seqs)]
    else:
        rs, pairs = [r], [(a, np.abs(r))]
    n_obs = int(sum(len(x) for x in rs))
    lev_lag = 20
    ac_r = _over_sequences(lambda x: _acf_or_nan(x, max_lag), rs, 3, (max_lag,))
    ac_abs = _over_sequences(lambda x: _acf_or_nan(np.abs(x), max_lag), rs, 3, (max_lag,))
    lev = _over_sequences(lambda x: leverage_curve(x, lev_lag), rs, 3, (lev_lag,))
    varying = [x for x in rs if len(x) > 1 and x.std() > 0]
    zs = [(x - x.mean()) / x.std() for x in varying]                    # standardised inside the sequence

    def pooled(parts):
        return np.concatenate(parts) if parts else np.zeros(0)

    def kurt(x):
        return excess_kurtosis(x) if len(x) > 1 else float("nan")

    z = pooled(zs)
    fano_pooled = [fano(a, m) for m in aggs]
    fano_seq = [fano_within(a_seqs, m) for m in aggs] if a_seqs is not None else None
    return {
        "f1_acf_returns": ac_r.tolist(),
        "f1_mean_abs_acf_1_10": float(np.mean(np.abs(ac_r[:10]))),
        # what f1_mean_abs_acf_1_10 is for white noise of this length: sqrt(2 / (pi n))
        "f1_mean_abs_acf_noise_floor": float(math.sqrt(2.0 / (math.pi * n_obs))) if n_obs > 0 else float("nan"),
        "f2_excess_kurtosis": kurt(z),
        "f2_hill_index": hill_index(pooled([np.abs(x) / x.std() for x in varying])),
        "f2_hill_gaussian_reference": hill_gaussian_reference(),
        "f3_skewness": skewness(z) if len(z) > 1 else float("nan"),
        "f4_kurtosis_vs_scale": [kurt(pooled([aggregate(x, m) for x in zs])) for m in aggs],
        "f4_scales": aggs,
        "f5_fano_vs_scale": fano_seq if fano_seq is not None else fano_pooled,
        "f5_fano_kind": "within sequence" if fano_seq is not None else "pooled",
        "f5_fano_pooled_vs_scale": fano_pooled,
        "f5_n_sequences": int(len(a_seqs)) if a_seqs is not None else None,
        "f6_acf_abs_returns": ac_abs.tolist(),
        "f6_mean_acf_abs_1_10": float(np.mean(ac_abs[:10])),
        "f7_rescaled_kurtosis": kurt(pooled([rescaled_returns(x) for x in rs])),
        "f8_powerlaw_exponent": powerlaw_decay_exponent(ac_abs, n_obs),
        "f9_leverage": lev.tolist(),
        "f9_mean_leverage_1_10": float(np.mean(lev[:10])),
        "f10_volume_volatility_corr": float(_over_sequences(lambda p: _corr(p[0], p[1]), pairs, 3)),
        "f11_timescale_asymmetry": float(_over_sequences(timescale_asymmetry, rs, 2)),
        "n_buckets": n_obs,
        "n_sequences": int(len(rs)),
    }


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_facts(real: Dict, sim: Dict, r_real, r_sim, label: str, out: Path, kind: str = "pooled"):
    """kind: how the facts were computed ("inside sequences of 600 s" or "pooled"), for the legend."""
    fig, axs = plt.subplots(4, 3, figsize=(15, 15))
    lags = np.arange(1, len(real["f1_acf_returns"]) + 1)

    ax = axs[0, 0]
    ax.plot(lags, real["f1_acf_returns"], label="real", lw=1.5)
    ax.plot(lags, sim["f1_acf_returns"], label="model", lw=1.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.legend(frameon=False)
    style_ax(ax, "F1 ACF of returns (≈0 expected)", "lag", "ACF")

    ax = axs[0, 1]
    bins = np.linspace(min(r_real.min(), r_sim.min()), max(r_real.max(), r_sim.max()), 60)
    ax.hist(r_real, bins=bins, density=True, alpha=0.55, label="real")
    ax.hist(r_sim, bins=bins, density=True, alpha=0.55, label="model")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    style_ax(ax, f"F2 heavy tails  kurt R={real['f2_excess_kurtosis']:.1f} M={sim['f2_excess_kurtosis']:.1f}\n"
                 f"Hill R={real['f2_hill_index']:.2f} M={sim['f2_hill_index']:.2f} "
                 f"(Gaussian data: {real.get('f2_hill_gaussian_reference', float('nan')):.1f})", "r", "log density")

    ax = axs[0, 2]
    ax.bar([0, 1], [real["f3_skewness"], sim["f3_skewness"]], color=["#4C78A8", "#E45756"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["real", "model"])
    style_ax(ax, "F3 gain/loss asymmetry (skewness)", "", "skew(r)")

    ax = axs[1, 0]
    ax.plot(real["f4_scales"], real["f4_kurtosis_vs_scale"], marker="o", label="real")
    ax.plot(sim["f4_scales"], sim["f4_kurtosis_vs_scale"], marker="o", label="model")
    ax.set_xscale("log"); ax.legend(frameon=False)
    style_ax(ax, "F4 aggregational Gaussianity", "aggregation (buckets)", "excess kurtosis")

    ax = axs[1, 1]
    ax.plot(real["f4_scales"], real["f5_fano_vs_scale"], marker="o", label="real")
    ax.plot(sim["f4_scales"], sim["f5_fano_vs_scale"], marker="o", label="model")
    ax.set_xscale("log"); ax.legend(frameon=False)
    style_ax(ax, f"F5 intermittency (Fano factor of activity, {real.get('f5_fano_kind', 'pooled')})",
             "aggregation (buckets)", "var/mean")

    ax = axs[1, 2]
    ax.plot(lags, real["f6_acf_abs_returns"], label="real", lw=1.5)
    ax.plot(lags, sim["f6_acf_abs_returns"], label="model", lw=1.5)
    ax.axhline(0, color="black", lw=0.8); ax.legend(frameon=False)
    style_ax(ax, "F6 volatility clustering (ACF |r|)", "lag", "ACF")

    ax = axs[2, 0]
    ax.bar([0, 1], [real["f7_rescaled_kurtosis"], sim["f7_rescaled_kurtosis"]], color=["#4C78A8", "#E45756"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["real", "model"])
    style_ax(ax, "F7 conditional heavy tails\n(kurtosis after vol-rescaling)", "", "excess kurtosis")

    ax = axs[2, 1]
    pos_r = np.array(real["f6_acf_abs_returns"]); pos_s = np.array(sim["f6_acf_abs_returns"])
    mr = pos_r > 1e-4; ms = pos_s > 1e-4
    if mr.any(): ax.loglog(lags[mr], pos_r[mr], label=f"real (β={real['f8_powerlaw_exponent']:.2f})")
    if ms.any(): ax.loglog(lags[ms], pos_s[ms], label=f"model (β={sim['f8_powerlaw_exponent']:.2f})")
    if mr.any() or ms.any():
        ax.legend(frameon=False)
    style_ax(ax, "F8 slow decay of ACF |r| (log-log)", "lag", "ACF")

    ax = axs[2, 2]
    lev_lags = np.arange(1, len(real["f9_leverage"]) + 1)
    ax.plot(lev_lags, real["f9_leverage"], label="real", lw=1.5)
    ax.plot(lev_lags, sim["f9_leverage"], label="model", lw=1.5)
    ax.axhline(0, color="black", lw=0.8); ax.legend(frameon=False)
    style_ax(ax, "F9 leverage effect corr(r_t, |r|_{t+k})", "lag k", "corr")

    ax = axs[3, 0]
    ax.bar([0, 1], [real["f10_volume_volatility_corr"], sim["f10_volume_volatility_corr"]], color=["#4C78A8", "#E45756"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["real", "model"])
    style_ax(ax, "F10 volume–volatility correlation", "", "corr(activity, |r|)")

    ax = axs[3, 1]
    ax.bar([0, 1], [real["f11_timescale_asymmetry"], sim["f11_timescale_asymmetry"]], color=["#4C78A8", "#E45756"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["real", "model"])
    style_ax(ax, "F11 timescale asymmetry\n(coarse→fine − fine→coarse)", "", "Δcorr")

    ax = axs[3, 2]
    ax.axis("off")
    ax.text(0.0, 0.95, f"Cont (2001) 11 stylized facts — {label}\n"
            f"real buckets: {real['n_buckets']:,}   model buckets: {sim['n_buckets']:,}\n"
            "returns proxy: signed order flow of price-moving\n"
            "events (MO, IS of every level) per time bucket\n"
            "activity proxy: arrivals per bucket\n"
            f"statistics: {kind}"
            + (f"\n({real.get('n_sequences')} real, {sim.get('n_sequences')} model)" if kind != "pooled" else ""),
            va="top", fontsize=11, family="monospace")
    fig.suptitle(f"Stylized facts: real vs simulated ({label})", fontsize=15, weight="bold", y=1.0)
    plt.tight_layout()
    savefig(out, f"stylized_facts_{label}")


# ---------------------------------------------------------------------------

def main():
    global CLOSED_SAMPLER, FIELD_TRACE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-files", type=int, default=21)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--seq-length", type=int, default=50)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--rollout-steps", type=int, default=4000)
    ap.add_argument("--rollout-duration", type=float, default=0.0,
                    help="If > 0, roll out until every sequence reaches this many "
                         "simulated SECONDS and truncate each sequence at exactly this "
                         "duration; every fact is then computed inside sequences of this "
                         "duration. The inversion and thinning samplers stop at 40000 steps "
                         "and say so (ROLLOUT_STEP_CAP); thinning-exact has no step cap. "
                         "0 = old fixed-steps mode, pooled facts")
    ap.add_argument("--rollout-sequences", type=int, default=8)
    ap.add_argument("--rollout-seed", type=int, default=0)
    ap.add_argument("--rollout-seeds", default="",
                    help="thinning-exact with warm starts: several rollout seeds, e.g. '1,2,3', "
                         "drawn in ONE batch. Every seed gets --rollout-sequences sequences from "
                         "the same warm-start states, its own draws, and its own output folder: "
                         "--output-dir must contain '{seed}'. The batch uses one generator, seeded "
                         "with the first seed, so a seed's rollout is not the one --rollout-seed "
                         "would draw alone; it has the same distribution")
    ap.add_argument("--bucket-seconds", type=float, default=1.0)
    ap.add_argument("--max-real-windows", type=int, default=4096)
    ap.add_argument("--dt-horizon", type=float, default=10.0)
    ap.add_argument("--dt-grid-points", type=int, default=64)
    ap.add_argument("--sampler", choices=["inversion", "thinning", "thinning-exact"], default="inversion",
                    help="inversion = compensator-inversion on a quadrature grid (any model; an "
                         "approximation, 40000 steps at most in fixed-duration mode); "
                         "thinning = Ogata thinning with SS2P2's exact closed-form upper bound "
                         "(same step cap); thinning-exact = the same bound with per-sequence "
                         "clocks and no step cap (carried state only). A decoder with a "
                         "closed-form compensator (mimic2) accepts thinning-exact only")
    ap.add_argument("--field-trace", default="",
                    help="mimic2: write the field at every arrival of the measured rollout "
                         "(left limit and jump, per mode) to this .npz; read by scripts/mimic2_field_trace.py")
    ap.add_argument("--closed-sampler", choices=["inversion", "thinning"], default="thinning",
                    help="mimic2 (closed-form compensator) under --sampler thinning-exact: thinning "
                         "(default) = Ogata thinning under a local bound (the rate at the current "
                         "elapsed time, which the rate never exceeds later in the gap); inversion = "
                         "invert the compensator, one draw per arrival.  Both are exact and have the "
                         "same law")
    ap.add_argument("--calibrate-sampler", choices=["inversion", "thinning-exact"], default="inversion",
                    help="sampler for the calibration probes and the full-scale verification "
                         "(default inversion: the original protocol)")
    ap.add_argument("--warm-windows", type=int, default=0,
                    help=">0: start every rollout from a state carried over this many extra "
                         "real windows (one lane, teacher-forced) instead of one window read "
                         "from a cold state; carried context mode, stride == seq-length")
    ap.add_argument("--burn-in", type=float, default=0.0,
                    help="thinning-exact: let the model run free for this many seconds and "
                         "discard them before every measured rollout and calibration probe")
    ap.add_argument("--intf-mode", choices=["full", "self"], default=None,
                    help="ss2p2i checkpoints only: read the channel as ||Z||^2 (full) or as its "
                         "self terms (self) at simulation time, whatever it was trained with")
    ap.add_argument("--over-sample-rate", type=float, default=1.0,
                    help="thinning safety multiplier on lambda* (SS2P2 bound is exact, so 1.0)")
    ap.add_argument("--calibrate-rate", type=float, default=0.0,
                    help="post-hoc rate calibration (any model; mark-preserving sim-time "
                         "intensity scale k, bisected until the free-run rate matches this "
                         "target). -1 = calibrate to the measured rate of the CALIBRATION "
                         "split (--calibrate-split); 0 = off")
    ap.add_argument("--calibrate-split", choices=["val", "test"], default="val",
                    help="split providing the calibration TARGET rate and probe warm-starts "
                         "(default val: no test leakage into the calibration constant)")
    ap.add_argument("--calibrate-probe-duration", type=float, default=120.0,
                    help="probe rollout duration (s) per bisection step; longer probes "
                         "reduce probe-vs-full-horizon drift")
    ap.add_argument("--calibrate-final-tol", type=float, default=0.0,
                    help=">0: REQUIRE the final full rollout's rate to be within this "
                         "relative error of the calibration target (else exit 3); 0 = report only")
    ap.add_argument("--calibrate-bracket-step", type=float, default=4.0,
                    help="factor by which k is moved while bracketing the calibration target "
                         "(default 4; 1.25 for models whose rate is steep in k). Changes the "
                         "probes that are run, not the acceptance rule")
    ap.add_argument("--fixed-k", type=float, default=None,
                    help="skip calibration entirely and use this sim-time rate "
                         "multiplier (e.g. the banked constant from a previous "
                         "calibrated run); enables cheap re-rolls")
    ap.add_argument("--realism", action="store_true",
                    help="after the stylized facts, run the unconditional "
                         "market-realism suite (realism.py) on the SAME rollout "
                         "and equal-duration real segments; writes "
                         "realism_<label>.json")
    ap.add_argument("--match-durations", action="store_true",
                    help="the POOLED real reference (facts_real_pooled) on bootstrap segments "
                         "matching the simulated sequences in count and duration, instead of "
                         "one long real stream. The facts themselves (facts_real) are computed "
                         "inside all consecutive pieces of --rollout-duration of the real "
                         "stream, with or without this flag")
    ap.add_argument("--context-mode", choices=["window", "carried"], default="window",
                    help="window = sliding seq-length window re-encoded from a cold state "
                         "each step (training-faithful; memory truncated to the window); "
                         "carried = O(1)/step incremental state updates via old_states "
                         "(exact for S2P2/SS2P2/PTP recursions; unbounded memory)")
    ap.add_argument("--split-mode", choices=["intraday", "day"], default=None,
                    help="default: the split the checkpoint was trained with")
    ap.add_argument("--split-days", default=None,
                    help="'n_train,n_val,n_test' for --split-mode day; default: the checkpoint's")
    args = ap.parse_args()
    CLOSED_SAMPLER = args.closed_sampler

    seeds = [int(s) for s in args.rollout_seeds.split(",") if s.strip()] or [args.rollout_seed]
    batched = len(seeds) > 1
    if batched:
        if len(set(seeds)) != len(seeds):
            raise SystemExit(f"--rollout-seeds repeats a seed: {seeds}")
        if "{seed}" not in args.output_dir:
            raise SystemExit("--rollout-seeds needs an --output-dir with '{seed}' in it (one folder per seed)")
        if args.sampler != "thinning-exact" or args.warm_windows <= 0 or args.rollout_duration <= 0:
            raise SystemExit("--rollout-seeds needs --sampler thinning-exact, --warm-windows > 0 "
                             "and --rollout-duration > 0")
        if args.realism:
            raise SystemExit("--realism is not implemented for --rollout-seeds")
    outs = [Path(args.output_dir.replace("{seed}", str(s))) for s in seeds]
    for o in outs:
        o.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    dl_kwargs = dict(num_workers=args.num_workers)
    if args.cache_dir:
        dl_kwargs["cache_dir"] = args.cache_dir
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    dl_kwargs.update(resolve_split(ck["config"], args.split_mode, args.split_days))
    _train_loader, val_loader, test_loader, event_mapping = create_bfnx_dataloaders(
        args.data_dir, args.batch_size, args.seq_length, args.stride, args.max_files, **dl_kwargs
    )
    cfg = ck["config"]; em = ck.get("event_mapping", event_mapping)
    model = create_volume_set_mtpp(em.num_events, cfg, device, use_volume=cfg.get("use_volume", True), intensity_type=cfg.get("intensity_type", "dynamic"))
    model.load_state_dict(ck["model_state_dict"]); model.to(device); model.eval()
    if args.intf_mode:
        if not getattr(model.decoder, "is_intf", False):
            raise SystemExit("--intf-mode needs an ss2p2i checkpoint")
        print(f"INTF_MODE override: trained as '{model.decoder.mode}', simulated as '{args.intf_mode}'", flush=True)
        model.decoder.mode = args.intf_mode

    idx_to_event = getattr(em, "idx_to_event", None) or getattr(event_mapping, "idx_to_event", {})
    if not isinstance(idx_to_event, dict):
        idx_to_event = {str(i): v for i, v in enumerate(idx_to_event)}
    sign, moving = build_sign_vectors(idx_to_event, em.num_events)
    print("PRICE_MOVING_TYPES", int(moving.sum()), "POS", int((sign > 0).sum()), "NEG", int((sign < 0).sum()), flush=True)

    # A decoder with a closed-form compensator (mimic2) has modes down to a
    # microsecond.  The grid inversion starts its grid at 1e-4 s and the window
    # context reads float32 cumulative timestamps, so neither resolves them;
    # only the exact sampler on the carried state does.
    if getattr(model.decoder, "closed_compensator", False):
        calibrating = args.fixed_k is None and args.calibrate_rate != 0.0
        if args.sampler != "thinning-exact" or (calibrating and args.calibrate_sampler != "thinning-exact"):
            raise SystemExit("this checkpoint (closed-form compensator) is sampled by --sampler thinning-exact "
                             "--context-mode carried --rollout-duration > 0 only, and calibrated with "
                             "--calibrate-sampler thinning-exact; the defaults (grid inversion) do not "
                             "resolve its fastest modes")

    # Real stream (bucketed after the rollout, once the number of types a
    # simulated arrival carries is known)
    marks_r, dt_r = real_stream(test_loader, args.stride, args.max_real_windows)
    real_seconds = float(dt_r.sum())
    real_rate = len(dt_r) / max(real_seconds, 1e-9)
    print("REAL events", len(dt_r), "seconds", round(real_seconds, 1), "real_rate", round(real_rate, 4), flush=True)

    # Closed-loop book feedback for state-conditioned models: vocab + depth
    # profile + tick scale from the v2 events themselves.
    sf_vocab = sf_depth = None
    sf_bps = 1.0
    if getattr(model, "lob_state_enabled", False):
        import glob as _glob
        from .book_replay import parse_vocab
        from volume_set_mtpp.training.data_loader import _fixed_bfnx_event_names
        from .price_facts_v2 import parse_v2_file
        _names = _fixed_bfnx_event_names(em.num_events)
        sf_vocab = parse_vocab({str(i): n for i, n in enumerate(_names)}, len(_names))
        _fp = sorted(_glob.glob(str(Path(args.data_dir) / "*.jsonl.gz")))[0]
        _s = parse_v2_file(_fp, {n: i for i, n in enumerate(_names)}, len(_names), 50000)
        _bf = np.median(np.concatenate([_s["bid_depth"], _s["ask_depth"]]), axis=0)
        sf_depth = np.where(_bf > 0, _bf, 1.0).tolist()
        sf_bps = float(_s["level_gap"] / np.median(_s["mid"]) * 1e4)
        print("STATE_LOOP enabled bps_per_level", round(sf_bps, 6), flush=True)

    # Simulated stream
    carried = args.context_mode == "carried"
    if carried and not _carry_supported(model.decoder):
        print("CONTEXT_MODE carried UNSUPPORTED for this decoder -> falling back to window", flush=True)
        carried = False
    print("CONTEXT_MODE", "carried (O(1)/step incremental state, unbounded memory)"
          if carried else f"window ({args.seq_length} events, cold-start re-encode per step)", flush=True)
    first_batch = move_batch(next(iter(test_loader)), device)
    exact_sampler = args.sampler == "thinning-exact" or args.calibrate_sampler == "thinning-exact"
    if exact_sampler and not carried:
        raise SystemExit("thinning-exact needs --context-mode carried")
    # Warm starts: rollouts begin from a state carried over real history
    # (test split for the measured rollout, calibration split for the probes).
    warm_test = warm_cal = None
    if args.warm_windows > 0:
        if not exact_sampler:
            raise SystemExit("--warm-windows is implemented for the thinning-exact sampler")
        n_warm = 4 * args.rollout_sequences          # the calibration fallback pools up to 4x
        warm_test, w_used = warm_carry_from_stream(
            model.decoder, test_loader.dataset, args.rollout_sequences, args.warm_windows, device)
        print(f"WARM_START test rollouts: {warm_test.shape[0]} sequences, {w_used} extra real "
              f"windows of carried history before each", flush=True)
    rate_scale_k = 1.0
    cal_target = None
    cal_fn = None
    if args.calibrate_sampler == "thinning-exact":
        def cal_fn(model, batch, device, steps, n_seq, duration, seed, **_kw):
            return simulate_stream_thinning_exact(model, batch, device, steps, n_seq, seed,
                                                  duration=duration, init_packed=warm_cal,
                                                  burn_in=args.burn_in)
    if args.fixed_k is not None:
        rate_scale_k = float(args.fixed_k)
        model._sim_rate_k = rate_scale_k
        print(f"FIXED_K sim-time rate scale k={rate_scale_k:.4f} "
              f"(calibration skipped; constant supplied by caller)", flush=True)
    elif args.calibrate_rate != 0.0:
        # Calibration target and probe warm-starts come from the CALIBRATION
        # split (default val) -- the test stream never informs the constant.
        cal_loader = val_loader if args.calibrate_split == "val" else test_loader
        if args.calibrate_rate < 0:
            marks_c, dt_c = real_stream(cal_loader, args.stride, args.max_real_windows)
            cal_target = len(dt_c) / max(float(dt_c.sum()), 1e-9)
        else:
            cal_target = args.calibrate_rate
        cal_batch = move_batch(next(iter(cal_loader)), device)
        print(f"CALIBRATE_RATE target {cal_target:.4f} ev/s "
              f"({'measured ' + args.calibrate_split + ' rate' if args.calibrate_rate < 0 else 'user target'})"
              f" sampler={args.calibrate_sampler}", flush=True)
        if args.warm_windows > 0 and cal_fn is not None:
            warm_cal, w_used = warm_carry_from_stream(
                model.decoder, cal_loader.dataset, n_warm, args.warm_windows, device)
            print(f"WARM_START calibration probes: {warm_cal.shape[0]} sequences, {w_used} extra "
                  f"real windows of carried history before each", flush=True)
        cal_kwargs = dict(horizon=args.dt_horizon, n_grid=args.dt_grid_points, carried=carried)
        rate_scale_k = calibrate_rate(
            model, cal_batch, device, cal_target,
            probe_duration=args.calibrate_probe_duration, sampler_kwargs=cal_kwargs, sim_fn=cal_fn,
            bracket_step=args.calibrate_bracket_step)
        if args.calibrate_final_tol > 0:
            ver_dur = args.rollout_duration or args.calibrate_probe_duration
            try:
                verify_calibration(model, cal_batch, device, cal_target, cal_kwargs,
                                   duration=ver_dur, n_seq=args.rollout_sequences,
                                   tol=args.calibrate_final_tol, sim_fn=cal_fn)
            except RuntimeError as e:
                # Escalation: a checkpoint whose closed-loop rate is heavy-tailed
                # across sequences can pass small probes yet miss at full scale.
                # Recalibrate with probe fidelity == measurement fidelity (full
                # sequence count), then verify again -- a second failure is real.
                print(f"CAL_ESCALATE {e}; recalibrating at n_seq={args.rollout_sequences}", flush=True)
                model._sim_rate_k = 1.0
                rate_scale_k = calibrate_rate(
                    model, cal_batch, device, cal_target,
                    probe_duration=ver_dur, probe_seq=args.rollout_sequences,
                    sampler_kwargs=cal_kwargs, sim_fn=cal_fn,
                    bracket_step=args.calibrate_bracket_step)
                verify_calibration(model, cal_batch, device, cal_target, cal_kwargs,
                                   duration=ver_dur, n_seq=args.rollout_sequences,
                                   tol=args.calibrate_final_tol, sim_fn=cal_fn)
    group_stats = []
    if args.field_trace:
        if (not getattr(model.decoder, "closed_compensator", False) or args.sampler != "thinning-exact"
                or getattr(model.decoder, "is_mimic4", False) or getattr(model.decoder, "is_mimic6", False)):
            raise SystemExit("--field-trace needs a mimic2 / mimic3 checkpoint and --sampler thinning-exact")
        FIELD_TRACE = {}
    if args.sampler == "thinning-exact" and batched:
        # Several rollout seeds in one batch: block j of rows starts from the
        # same warm-start states as every other block and is seed j's rollout.
        per = int(warm_test.shape[0])
        print("SAMPLER thinning-exact (constant ceiling, no proposal cap, per-sequence clocks)", flush=True)
        print(f"ROLLOUT_BATCH seeds {seeds} in one batch: {len(seeds)} x {per} sequences from the same "
              f"{per} warm starts, generator seed {seeds[0]}", flush=True)
        sim_marks, sim_dt, sim_cum = simulate_stream_thinning_exact(
            model, first_batch, device, args.rollout_steps, per * len(seeds),
            seeds[0], duration=args.rollout_duration, init_packed=warm_test.repeat(len(seeds), 1),
            burn_in=args.burn_in, groups=len(seeds))
        final_thinning_stats = dict(LAST_THINNING_STATS)
        group_stats = [dict(g) for g in LAST_THINNING_GROUP_STATS]
    elif args.sampler == "thinning-exact":
        print("SAMPLER thinning-exact (constant ceiling, no proposal cap, per-sequence clocks)", flush=True)
        sim_marks, sim_dt, sim_cum = simulate_stream_thinning_exact(
            model, first_batch, device, args.rollout_steps, args.rollout_sequences,
            args.rollout_seed, duration=args.rollout_duration, init_packed=warm_test,
            burn_in=args.burn_in)
        final_thinning_stats = dict(LAST_THINNING_STATS)
    elif args.sampler == "thinning":
        print("SAMPLER thinning (Ogata, SS2P2 closed-form bound)", flush=True)
        sim_marks, sim_dt, sim_cum = simulate_stream_thinning(
            model, first_batch, device, args.rollout_steps, args.rollout_sequences,
            args.rollout_seed, duration=args.rollout_duration, over_sample=args.over_sample_rate,
            carried=carried)
    else:
        sim_marks, sim_dt, sim_cum = simulate_stream(model, first_batch, device, args.rollout_steps,
                                                     args.rollout_sequences, args.dt_horizon,
                                                     args.dt_grid_points, args.rollout_seed,
                                                     vocab=sf_vocab, depth_profile=sf_depth, bps_per_level=sf_bps,
                                                     duration=args.rollout_duration, carried=carried)
    if args.field_trace:
        Path(args.field_trace).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.field_trace, **FIELD_TRACE)
        print(f"FIELD_TRACE {len(FIELD_TRACE['t'])} arrivals x {FIELD_TRACE['left'].shape[1]} modes -> {args.field_trace}",
              flush=True)
        FIELD_TRACE = None
    # Types per arrival.  A rollout that carries one type per arrival can only
    # emit the scored type of an arrival (its first type in vocabulary order),
    # so the real arrivals are reduced to that type before r_t is formed.  A
    # rollout with several types per arrival is compared with the real sets.
    sim_one_type = bool(sim_marks.sum(axis=-1).max() <= 1)
    n_multi = int((marks_r.sum(axis=1) > 1).sum())
    if sim_one_type and n_multi > 0:
        marks_facts = scored_types(marks_r)
        real_types = "scored type (first in vocabulary order)"
    else:
        marks_facts = marks_r
        real_types = "all types of the arrival"
    print(f"REAL_TYPES {n_multi} of {len(dt_r)} real arrivals ({n_multi / max(len(dt_r), 1):.2%}) carry several "
          f"types; simulated arrivals carry {'one type' if sim_one_type else 'sets of types'}; "
          f"real r_t from: {real_types}", flush=True)
    # whole buckets of the observed stream only (no partial last bucket)
    r_real, a_real = bucketize(marks_facts, dt_r, sign, moving, args.bucket_seconds, duration=real_seconds)
    print("REAL buckets", len(r_real), flush=True)
    # One scored result per rollout seed: the whole rollout, or its block of
    # rows when several seeds were drawn in one batch.
    per = sim_marks.shape[0] // len(seeds)
    for j, (seed_j, out_j) in enumerate(zip(seeds, outs)):
        rows = slice(j * per, (j + 1) * per)
        thin = final_thinning_stats if args.sampler == "thinning-exact" else None
        batch_info = None
        if batched:
            # this seed's own counts, rate and channel averages; the sampler-wide
            # fields (ceiling, acceptance rate, iterations) describe the batch
            thin = dict(final_thinning_stats)
            thin.update(group_stats[j])
            thin["batch_n_seq"] = final_thinning_stats["n_seq"]
            thin["batch_arrivals"] = final_thinning_stats["arrivals"]
            batch_info = {"seeds": seeds, "generator_seed": seeds[0], "sequences_per_seed": per,
                          "rows": [j * per, (j + 1) * per]}
            print(f"ROLLOUT_SEED {seed_j}: rows {j * per}..{(j + 1) * per - 1} of the batch -> {out_j}", flush=True)
        _score_rollout(args, out_j, seed_j, sim_marks[rows], sim_dt[rows], sim_cum[rows], thin, batch_info,
                       sign=sign, moving=moving, cal_target=cal_target, real_rate=real_rate,
                       marks_r=marks_r, marks_facts=marks_facts, real_types=real_types,
                       dt_r=dt_r, r_real=r_real, a_real=a_real, carried=carried,
                       rate_scale_k=rate_scale_k, model=model, first_batch=first_batch,
                       idx_to_event=idx_to_event)


def _score_rollout(args, out, rollout_seed, sim_marks, sim_dt, sim_cum, thinning_stats, rollout_batch, *,
                   sign, moving, cal_target, real_rate, marks_r, marks_facts, real_types, dt_r, r_real, a_real,
                   carried, rate_scale_k, model, first_batch, idx_to_event):
    """Stylized facts of one rollout (sequences = rows of sim_*) against the
    real stream; writes stylized_facts_<label>.json and the figure to `out`.

    marks_facts: the real marks the facts are computed from (reduced to the
    scored type when the rollout carries one type per arrival); r_real, a_real
    are its bucketed series.  marks_r, the stream as loaded, goes to the
    realism suite only.
    """
    r_chunks, a_chunks = [], []
    n_sim_events = 0
    sim_time = 0.0
    n_truncated = 0
    for i in range(sim_marks.shape[0]):
        if args.rollout_duration > 0:
            # the whole duration was observed, however early the last arrival
            # came: quiet buckets at the end are zeros, and the rate is over
            # the duration (a sequence a step cap stopped early: over its span)
            keep = sim_cum[i] <= args.rollout_duration
            m_i, d_i = sim_marks[i][keep], sim_dt[i][keep]
            span = _observed_span(sim_cum[i], args.rollout_duration)
            n_truncated += int(span < args.rollout_duration)
            r_i, a_i = bucketize(m_i, d_i, sign, moving, args.bucket_seconds, duration=span)
        else:
            m_i, d_i = sim_marks[i], sim_dt[i]
            span = float(d_i.sum())
            r_i, a_i = bucketize(m_i, d_i, sign, moving, args.bucket_seconds)
        n_sim_events += len(d_i)
        sim_time += span
        r_chunks.append(r_i); a_chunks.append(a_i)
    r_sim = np.concatenate(r_chunks); a_sim = np.concatenate(a_chunks)
    if n_truncated:
        print(f"SIM_TRUNCATED {n_truncated} of {sim_marks.shape[0]} sequences ended before "
              f"{args.rollout_duration:.0f} s (step cap of the sampler)", flush=True)
    # Mean-rate fit gate: simulated vs real event rate (ev/s). If these diverge,
    # every downstream stylized fact is computed on a mis-scaled stream.
    sim_rate = n_sim_events / max(sim_time, 1e-9)
    if cal_target is not None:
        rel = abs(sim_rate - cal_target) / max(cal_target, 1e-9)
        # REPORT (never gate): the test-side rollout carries val->test context
        # shift + rollout MC noise on top of calibration quality; the gate
        # lives in verify_calibration (val-side, full scale).
        print(f"CAL_TRANSFER test-rollout rate {sim_rate:.3f} vs val target "
              f"{cal_target:.3f} ({rel:+.1%})", flush=True)
    print("SIM events", n_sim_events, "buckets", len(r_sim),
          "sim_rate", round(sim_rate, 4), "real_rate", round(real_rate, 4), flush=True)

    # Pooled reference (the numbers of the reports before 2026-12-02, kept for
    # comparison as facts_*_pooled): one series per side.  Real: with
    # --match-durations, bootstrap segments matching the simulated sequences in
    # count and duration, concatenated; otherwise the whole real stream.
    n_piece = int(round(args.rollout_duration / args.bucket_seconds)) if args.rollout_duration > 0 else 0
    if args.match_durations and args.rollout_duration > 0:
        rng = np.random.default_rng(rollout_seed)
        t_real = np.cumsum(dt_r)
        total = float(t_real[-1])
        rr_chunks, aa_chunks = [], []
        for _ in range(sim_marks.shape[0]):
            t0 = rng.uniform(0.0, max(total - args.rollout_duration, 1e-9))
            m_s, d_s = cut_segment(marks_facts, dt_r, t_real, t0, args.rollout_duration)
            if len(d_s) < 2:
                continue
            rr, aa = bucketize(m_s, d_s, sign, moving, args.bucket_seconds, duration=args.rollout_duration)
            rr_chunks.append(rr); aa_chunks.append(aa)
        r_real_pooled = np.concatenate(rr_chunks); a_real_pooled = np.concatenate(aa_chunks)
        print(f"MATCH_DURATIONS pooled real reference on {len(rr_chunks)} bootstrap segments x "
              f"{args.rollout_duration:.0f}s (buckets {len(r_real_pooled)})", flush=True)
    else:
        r_real_pooled, a_real_pooled = r_real, a_real

    # The facts: inside sequences of the rollout duration, on both sides (the
    # Fano rule of 2026-12-02, applied to every fact).  Simulated: the rollout
    # sequences.  Real: ALL consecutive pieces of the rollout duration of the
    # real stream, so the real column uses the whole stream, does not depend
    # on the rollout seed, and matches the rollouts in sequence length.
    # Rollouts limited by a step count have no common duration: pooled only.
    if n_piece > 0:
        real_r_seqs = split_sequences(r_real, n_piece)
        real_a_seqs = split_sequences(a_real, n_piece)
        if not real_r_seqs:                  # real stream shorter than one piece: it is the one sequence
            real_r_seqs, real_a_seqs = [r_real], [a_real]
            print(f"REAL stream shorter than {args.rollout_duration:.0f}s: scored as one sequence of "
                  f"{len(r_real)} buckets", flush=True)
        kind = f"inside sequences of {args.rollout_duration:.0f} s"
        print(f"FACTS within sequences of {args.rollout_duration:.0f}s: real {len(real_r_seqs)} consecutive "
              f"pieces, simulated {len(r_chunks)} sequences (pooled kept as facts_*_pooled)", flush=True)
        r_real_scored = np.concatenate(real_r_seqs); a_real_scored = np.concatenate(real_a_seqs)
        facts_real = all_facts(r_real_scored, a_real_scored, a_seqs=real_a_seqs, r_seqs=real_r_seqs)
        facts_sim = all_facts(r_sim, a_sim, a_seqs=a_chunks, r_seqs=r_chunks)
        facts_real_pooled = all_facts(r_real_pooled, a_real_pooled)
        facts_sim_pooled = all_facts(r_sim, a_sim)
    else:
        kind = "pooled"
        r_real_scored = r_real_pooled
        facts_real = all_facts(r_real_pooled, a_real_pooled)
        facts_sim = all_facts(r_sim, a_sim)
        facts_real_pooled = facts_sim_pooled = None
    plot_facts(facts_real, facts_sim, r_real_scored, r_sim, args.label, out, kind=kind)

    headline = {}
    for key, name in [
        ("f1_mean_abs_acf_1_10", "F1 |ACF r| lags1-10 (≈0)"),
        ("f2_excess_kurtosis", "F2 excess kurtosis (>0)"),
        ("f2_hill_index", "F2 Hill index"),
        ("f3_skewness", "F3 skewness"),
        ("f6_mean_acf_abs_1_10", "F6 ACF|r| lags1-10 (>0)"),
        ("f7_rescaled_kurtosis", "F7 rescaled kurtosis"),
        ("f8_powerlaw_exponent", "F8 ACF|r| decay exponent"),
        ("f9_mean_leverage_1_10", "F9 leverage lags1-10"),
        ("f10_volume_volatility_corr", "F10 corr(activity,|r|)"),
        ("f11_timescale_asymmetry", "F11 timescale asym (>0)"),
    ]:
        headline[name] = {"real": facts_real[key], "model": facts_sim[key]}
    headline["F4 kurtosis at scales"] = {"real": facts_real["f4_kurtosis_vs_scale"], "model": facts_sim["f4_kurtosis_vs_scale"]}
    headline["F5 Fano at scales"] = {"real": facts_real["f5_fano_vs_scale"], "model": facts_sim["f5_fano_vs_scale"]}
    headline["F0 mean event rate (ev/s)"] = {"real": real_rate, "model": sim_rate}

    summary = {
        "label": args.label,
        "checkpoint": args.checkpoint,
        "bucket_seconds": args.bucket_seconds,
        "rollout_duration": args.rollout_duration,
        "sampler": args.sampler,
        "context_mode": "carried" if carried else "window",
        "calibrate_rate_target": cal_target,
        "calibrate_split": args.calibrate_split if args.calibrate_rate != 0.0 else None,
        "match_durations": bool(args.match_durations),
        "fano": facts_sim["f5_fano_kind"],       # "within sequence" (of rollout_duration) or "pooled"
        # how facts_real / facts_model and the headline were computed (every fact, not F5 alone)
        "statistics": "within sequence" if facts_real_pooled is not None else "pooled",
        "real_sequences": facts_real["n_sequences"],     # consecutive pieces of the real stream
        "real_types": real_types,                        # which types of a real arrival enter r_t
        "activity": "arrivals per bucket",
        "truncated_sequences": n_truncated,              # simulated sequences a step cap ended early
        "rate_scale_k": rate_scale_k,
        "calibrate_sampler": args.calibrate_sampler if cal_target is not None else None,
        "warm_windows": args.warm_windows,
        "burn_in": args.burn_in,
        "intf_mode": getattr(model.decoder, "mode", None),
        "rollout_seed": rollout_seed,
        "rollout_batch": rollout_batch,          # None: this seed was drawn alone
        "thinning_stats": thinning_stats,
        "return_proxy": "signed order flow of MO_* and IS_* (every level, out-of-K included) per bucket "
                        "(side b/a = bid/ask)",
        "headline": headline,
        "facts_real": facts_real,
        "facts_model": facts_sim,
        # one series per side, sequences concatenated (None when the facts above are pooled already)
        "facts_real_pooled": facts_real_pooled,
        "facts_model_pooled": facts_sim_pooled,
    }
    save_json(out / f"stylized_facts_{args.label}.json", summary)
    print(json.dumps(headline, indent=2))

    if args.realism:
        # Unconditional market-realism suite on the SAME rollout, against
        # fresh equal-duration bootstrap segments of the real stream (seeded
        # by rollout seed, offset so they differ from the facts segments).
        from .realism import compute_realism, real_bootstrap_segments
        sim_seqs = []
        for i in range(sim_marks.shape[0]):
            keep = sim_cum[i] <= args.rollout_duration if args.rollout_duration > 0 \
                else np.ones(len(sim_dt[i]), bool)
            if keep.sum() > 10:
                sim_seqs.append((np.asarray(sim_marks[i][keep], bool),
                                 np.asarray(sim_dt[i][keep], float)))
        real_segs = real_bootstrap_segments(
            marks_r, dt_r, args.rollout_duration, sim_marks.shape[0],
            seed=rollout_seed + 10_000)
        print(f"REALISM suite: {len(sim_seqs)} sim segments vs {len(real_segs)} "
              f"real bootstrap segments x {args.rollout_duration:.0f}s", flush=True)
        vol_prof = first_batch["input_volumes"].reshape(-1, sim_marks.shape[-1]).cpu().numpy()
        mrk_prof = first_batch["input_marks"].reshape(-1, sim_marks.shape[-1]).cpu().numpy().astype(bool)
        realism = compute_realism(sim_seqs, real_segs, idx_to_event,
                                  duration=args.rollout_duration,
                                  real_volumes_log1p=vol_prof,
                                  real_marks_for_profile=mrk_prof)
        realism["label"] = args.label
        realism["rate_scale_k"] = rate_scale_k
        realism["rollout_seed"] = rollout_seed
        save_json(out / f"realism_{args.label}.json", realism)
        np.savez_compressed(
            out / f"realism_streams_{args.label}.npz",
            **{f"sim_k_{i}": np.argmax(m, axis=1).astype(np.uint8)
               for i, (m, _) in enumerate(sim_seqs)},
            **{f"sim_dt_{i}": d.astype(np.float32)
               for i, (_, d) in enumerate(sim_seqs)},
            **{f"real_k_{i}": np.argmax(m, axis=1).astype(np.uint8)
               for i, (m, _) in enumerate(real_segs)},
            **{f"real_dt_{i}": np.asarray(d, np.float32)
               for i, (_, d) in enumerate(real_segs)})
        print("REALISM summary:", json.dumps(realism["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
