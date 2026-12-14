"""Checks for mimic6 (mimic6_decoder.py): colour = type, one light of K colours
behind a prism, a reference amplitude per colour, M memories per colour that
share one output.  The rules against the operators of one emitter, the
closed-form compensator, the two computations of the states, the bound of the
sampler, and the sampler against the likelihood.

Run:  PYTHONPATH=. python3 tests/test_mimic6.py        (or pytest tests/test_mimic6.py)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
from volume_set_mtpp.models.ss2p2_decoder import SS2P2SetDecoder
from volume_set_mtpp.models.mimic6_decoder import (
    Mimic6Decoder, mimic6_init_scales, overlap_matrix, DEFAULT_MEMORIES, GATED_VAR, RATE_FLOOR, GAUGE_FLOOR)

K = 68
MO_B, MO_A = 40, 41                 # sell / buy market order in the fixed vocabulary
CPU = torch.device("cpu")


def type_rates(total=40.0, seed=5, lo=0.02, hi=8.0):
    """Rates spread over three decades, as the types of an order book are."""
    g = torch.Generator().manual_seed(seed)
    r = torch.exp(torch.linspace(math.log(lo), math.log(hi), K, dtype=torch.float64))[torch.randperm(K, generator=g)]
    return (r * total / r.sum()).tolist()


def make_model(seed=0, rate=40.0, hidden=16, double=True, kick=1.0, **extra):
    torch.manual_seed(seed)
    cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=hidden,
               decoder_type="mimic6", s2p2_layers=2, s2p2_scan=True, s2p2_readout="output",
               target_rate=rate, mark_head="categorical", quad_compensator=True, s2p2_consistent_query=True,
               count_untyped_arrivals=True, mimic6_type_rates=type_rates(rate))
    cfg.update(extra)
    model = create_volume_set_mtpp(K, cfg, CPU, use_volume=False)
    model = model.double() if double else model
    if kick != 1.0:
        with torch.no_grad():
            model.decoder.amp_raw.mul_(kick)
            model.decoder.bg_table.mul_(kick)
    return model


def random_stream(B, N, seed=0, untyped=0.05, multi=0.05):
    """Gaps in whole microseconds spread over 1 us .. 1 s, marks with some
    untyped arrivals and some multi-type records."""
    g = torch.Generator().manual_seed(seed)
    us = torch.round(10.0 ** (6.0 * torch.rand(B, N, generator=g, dtype=torch.float64))).clamp_min(1.0)
    dt = us * 1e-6
    types = torch.randint(0, K, (B, N), generator=g)
    types[:, ::3] = torch.where(torch.rand(B, (N + 2) // 3, generator=g) < 0.5, MO_A, MO_B)
    marks = F.one_hot(types, K).double()
    marks[torch.rand(B, N, generator=g) < untyped] = 0.0
    extra = (torch.rand(B, N, generator=g) < multi).double().unsqueeze(-1) * \
        F.one_hot(torch.randint(0, K, (B, N), generator=g), K).double()
    marks = torch.where(marks.sum(-1, keepdim=True) > 0, (marks + extra).clamp(max=1.0), marks)
    return marks, dt


def states_of(model, marks, dt, old=None):
    return model.decoder.get_states_and_event_left_states(marks, torch.cumsum(dt, 1), old_states=old, gaps=dt)


def random_fields(n, dec, seed=1, scale=1.0):
    """Stored states [n, K M] of sizes spread over three decades."""
    g = torch.Generator().manual_seed(seed)
    size = scale * 10.0 ** (-3.0 * torch.rand(n, 1, generator=g, dtype=torch.float64))
    return torch.randn(n, dec.n, generator=g, dtype=torch.float64) * size


def _backbone_sizes(model, marks, dt):
    dec = model.decoder
    _, left_b = SS2P2SetDecoder.get_states_and_event_left_states(dec, marks, torch.cumsum(dt, 1))
    return dec._kick_sizes(left_b).double()


def one_step(dec, psi, dt_i, e, typed_i, size_i, g=None):
    """Rules C1-C7 for one arrival, written from the docstring for a state
    (g, psi) of any norm (g = 1 when not given): the quiet interval dt_i, the
    rates at its end, the click of detector e, the centred kicks.  Returns
    the state at the left limit (g, psi), the rates over the gain there, p,
    and the state after the arrival (g, psi)."""
    B = psi.shape[0]
    M = dec.M
    om = dec.omega
    sg = torch.sqrt(2.0 * om)
    S = dec.overlap
    b = dec.reference_amplitudes()
    A, Cb = dec.amplitudes().double(), dec.network_table().double()
    g = torch.ones(B, dtype=torch.float64) if g is None else g
    d = torch.exp(-dt_i.unsqueeze(-1) * om)                                         # [B, M]
    g = g - (b.view(1, K, 1) * (2.0 / sg) * (1.0 - d).unsqueeze(1) * psi).sum(dim=(1, 2))      # C4
    psi = psi * d.unsqueeze(1)
    amp = (psi * sg).sum(-1)                                                         # C1
    energy = torch.einsum("bcm,mn,bcn->b", psi, S, psi)
    rel = ((amp + b * g.unsqueeze(-1)) ** 2 + b * b * energy.unsqueeze(-1)) / (g * g + energy).unsqueeze(-1)   # C2
    rel = rel + RATE_FLOOR                  # the decoder's numerical floor: it enters p, and through p the kicks
    p = (rel / rel.sum(-1, keepdim=True)).detach()
    left = (g, psi)
    shift = amp.gather(1, e.unsqueeze(1)).squeeze(1) / b[e]                          # C6
    if dec.click:
        g = g + torch.where(typed_i, shift, torch.zeros_like(shift))
    k = ((A[e] - p @ A) + (Cb[e] - p @ Cb) * size_i) * typed_i.unsqueeze(-1).double()           # C7
    psi = psi + k.reshape(B, K, M) * g.view(B, 1, 1)
    return left, rel, p, (g, psi)


def reference_loop(model, marks, dt):
    """The rules arrival by arrival on a state (g, psi) of any norm, scaled by
    its norm after every arrival (the decoder scales by g), with every
    dependence kept in the gradient.  Returns the right states as psi / g
    (index 0 = the empty field) and the rates over the gain at the left limits."""
    dec = model.decoder
    B, N = dt.shape
    sizes = _backbone_sizes(model, marks, dt)
    typed = marks.sum(-1) > 0
    types = marks.argmax(-1)
    psi = torch.zeros(B, K, dec.M, dtype=torch.float64)
    g = torch.ones(B, dtype=torch.float64)
    rights, rates = [torch.zeros(B, dec.n, dtype=torch.float64)], []
    for i in range(N):
        _, rel, _, (g, psi) = one_step(dec, psi, dt[:, i], types[:, i], typed[:, i], sizes[:, i], g=g)
        rates.append(rel)
        rights.append((psi / g.view(B, 1, 1)).reshape(B, -1))
        nrm = torch.sqrt(g * g + torch.einsum("bcm,mn,bcn->b", psi, dec.overlap, psi)).detach()
        psi, g = psi / nrm.view(B, 1, 1), g / nrm
    return torch.stack(rights, 1), torch.stack(rates, 1)


def decoder_numbers(model, marks, dt):
    """The numbers the decoder's parallel computation holds fixed, read from
    its own states: p at every left limit, the divisor g(u) of C4 of every
    gap and the factor of C6 of every arrival."""
    dec = model.decoder
    C = dec._consts()
    n = dec.n
    with torch.no_grad():
        right, left = states_of(model, marks, dt)
        psi_r, psi_l = dec._shape(right[:, :-1, -n:]), dec._shape(left[..., -n:])
        gd = dec._floored(dec._flow(psi_r, dt, C)[0], GAUGE_FLOOR)
        rel = dec._rates_g(torch.ones_like(gd), psi_l, C)
        p = rel / rel.sum(-1, keepdim=True)
        types, typed = marks.argmax(-1), marks.sum(-1) > 0
        amp_own = (psi_l @ C.sg).gather(-1, types.unsqueeze(-1)).squeeze(-1)
        f = dec._click_factor(amp_own, C.b[types])
        f = torch.where(typed, f, torch.ones_like(f)) if dec.click else torch.ones_like(gd)
    return p, gd, f


def fixed_loop(model, marks, dt):
    """The decoder's parallel computation as a plain loop: the recursion with
    p, the divisor of C4 and the factor of C6 as given numbers, each gap
    keeping the gradient of its own g(u).  Returns right states and the rates
    over the gain at the left limits."""
    dec = model.decoder
    B, N = dt.shape
    M = dec.M
    om = dec.omega
    sg = torch.sqrt(2.0 * om)
    S = dec.overlap
    b = dec.reference_amplitudes()
    A, Cb = dec.amplitudes().double(), dec.network_table().double()
    sizes = _backbone_sizes(model, marks, dt)
    p, gd, f = decoder_numbers(model, marks, dt)
    typed = marks.sum(-1) > 0
    types = marks.argmax(-1)
    psi = torch.zeros(B, K, M, dtype=torch.float64)
    rights, rates = [torch.zeros(B, dec.n, dtype=torch.float64)], []
    for i in range(N):
        d = torch.exp(-dt[:, i:i + 1] * om)
        g = (1.0 - (b.view(1, K, 1) * (2.0 / sg) * (1.0 - d).unsqueeze(1) * psi).sum(dim=(1, 2))) / gd[:, i]
        psi = psi * d.unsqueeze(1) / gd[:, i].view(B, 1, 1)
        amp = (psi * sg).sum(-1)
        energy = torch.einsum("bcm,mn,bcn->b", psi, S, psi)
        rates.append(((amp + b * g.unsqueeze(-1)) ** 2 + b * b * energy.unsqueeze(-1)) / (g * g + energy).unsqueeze(-1)
                     + RATE_FLOOR)
        e = types[:, i]
        k = ((A[e] - p[:, i] @ A) + (Cb[e] - p[:, i] @ Cb) * sizes[:, i]) * typed[:, i:i + 1].double()
        psi = psi * f[:, i].view(B, 1, 1) + k.reshape(B, K, M)
        rights.append(psi.reshape(B, -1))
    return torch.stack(rights, 1), torch.stack(rates, 1)


def test_init_scales():
    """Starting values: the gain of mimic3's rule, one share of every type's
    rate for its reference, kick units per colour in proportion to the root
    of the type's share."""
    rates = type_rates(40.0)
    sc = mimic6_init_scales(rates, 40.0, K, hidden=64)
    M = len(DEFAULT_MEMORIES)
    assert abs(sc["gain"] - 40.0 * 0.4 * (sum(DEFAULT_MEMORIES) / M) / 2.0 / 0.1) < 1e-9
    assert abs(sc["reference_share"] - 0.6) < 1e-12 and abs(sum(sc["reference_rates"]) - 0.6 * 40.0) < 1e-9
    share = [r / sum(rates) for r in rates]
    # the kicks of the table add branch_table stored arrivals per arrival: s sum_cm alpha_c^2 = 0.1
    assert abs(sc["gain"] * M * sum(a * a for a in sc["alpha"]) - 0.1) < 1e-12
    kv = GATED_VAR * 2.0 * 64 / (64 + K * M)
    assert abs(sc["gain"] * M * kv * sum(u * u for u in sc["kick_unit"]) - 0.3) < 1e-12
    assert all(abs(a / math.sqrt(sh) - sc["alpha"][0] / math.sqrt(share[0])) < 1e-12 for a, sh in zip(sc["alpha"], share))
    even = mimic6_init_scales(None, 40.0, K)
    assert max(even["reference_rates"]) - min(even["reference_rates"]) < 1e-12
    absent = mimic6_init_scales([0.0] + rates[1:], 40.0, K)
    assert absent["reference_rates"][0] > 0
    model = make_model()
    dec = model.decoder
    assert dec.n == K * M and dec.carry_extra_dim == K * M and dec.click
    # the gain is stored in single precision at the start
    assert abs(float(dec.gain()) * float(dec.dark().sum()) - 0.6 * 40.0) < 1e-4
    assert abs(dec.rate_bounds()[0] - 24.0) < 1e-4


def _operators(dec, colours=None):
    """Detector operators L_c + beta_c, the Hamiltonian and the map from the
    model's coordinates to an orthonormal basis, for the first `colours`
    colours of a decoder (numpy, float64)."""
    from scipy.linalg import sqrtm
    Kc = dec.K if colours is None else colours
    M = dec.M
    om = dec.omega.numpy()
    S = dec.overlap.numpy()
    Sh = np.real(sqrtm(S))
    Shi = np.linalg.inv(Sh)
    A1 = Sh @ np.diag(-om) @ Shi                       # generator of one manifold in an orthonormal basis
    l1 = Shi @ np.sqrt(2.0 * om)                       # its output vector
    beta = dec.reference_amplitudes().detach().numpy()[:Kc]
    n = 1 + Kc * M
    blk = lambda c: slice(1 + c * M, 1 + (c + 1) * M)
    Ls = []
    for c in range(Kc):
        L = np.zeros((n, n)); L[0, blk(c)] = l1; Ls.append(L)
    H = np.zeros((n, n), dtype=complex)
    for c in range(Kc):
        H[blk(c), blk(c)] = 1j * (A1 - A1.T) / 2       # coherent couplings inside a manifold
    H_free = H.copy()
    for b, L in zip(beta, Ls):
        H = H - 0.5j * b * (L - L.T)                   # the Hamiltonian term of a reference
    C = [L + b * np.eye(n) for b, L in zip(beta, Ls)]
    to_phys = lambda g, psi: np.concatenate([[g], (psi @ Sh.T).ravel()])
    return SimpleNamespaceLike(A1=A1, l1=l1, beta=beta, Ls=Ls, H=H, H_free=H_free, C=C, to_phys=to_phys, om=om, S=S)


class SimpleNamespaceLike:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@torch.no_grad()
def test_one_output_drains_every_memory():
    """A manifold of M levels with ONE output and coherent couplings has M
    eigenmodes with the memories given: its generator A = S^(1/2) diag(-omega)
    S^(-1/2) is -l l^T / 2 plus an antisymmetric (Hamiltonian) part, with l the
    output vector and |l|^2 = 2 sum omega.  S is positive definite and has a
    unit diagonal."""
    for mem in (DEFAULT_MEMORIES, (0.01,), (1e-3, 0.05, 2.0)):
        S = overlap_matrix(mem)
        assert torch.allclose(S.diagonal(), torch.ones(len(mem), dtype=torch.float64))
        assert float(torch.linalg.eigvalsh(S).min()) > 0.05
        dec = make_model(mimic6_memories=list(mem)).decoder
        op = _operators(dec, colours=1)
        scale = float(np.abs(op.A1).max())
        assert np.abs(op.A1 + op.A1.T + np.outer(op.l1, op.l1)).max() < 1e-9 * scale
        assert abs(op.l1 @ op.l1 - 2.0 * op.om.sum()) < 1e-9 * op.om.sum()
        ev = np.sort(np.linalg.eigvals(op.A1).real)
        assert np.allclose(ev, np.sort(-op.om), rtol=1e-8)


@torch.no_grad()
def test_rules_are_those_of_homodyne_counting():
    """C2, C4, C5 and C6 against the operators of one emitter with one
    detector per colour and a reference on each: the click rates
    |(L_c + beta_c) Psi|^2 / |Psi|^2, the evolution exp(-i H_eff u) without a
    click, minus the log of the norm it leaves, and the state (L_e + beta_e) Psi
    after a click.  The unravelling (H, L + beta) has the master equation of
    the emitter without references."""
    from scipy.linalg import expm
    Kc = 5
    for mem in ((1e-3, 0.05, 2.0), (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0)):
        model = make_model(seed=3, mimic6_memories=list(mem))
        dec = model.decoder
        M = dec.M
        op = _operators(dec, colours=Kc)
        n = 1 + Kc * M
        Heff = op.H - 0.5j * sum(c.T @ c for c in op.C)
        G = (-1j * Heff)
        assert np.abs(G.imag).max() == 0.0                 # the evolution keeps real amplitudes real
        G = G.real
        # master equation: (H, L + beta) and (H without the reference terms, L) agree
        rng = np.random.default_rng(0)
        rho = rng.normal(size=(n, n)); rho = rho @ rho.T; rho /= np.trace(rho)

        def lind(Hm, ops):
            out = -1j * (Hm @ rho - rho @ Hm)
            for c in ops:
                out = out + c @ rho @ c.T - 0.5 * (c.T @ c @ rho + rho @ c.T @ c)
            return out
        assert np.abs(lind(op.H, op.C) - lind(op.H_free, op.Ls)).max() < 1e-9 * np.abs(G).max()
        # the decoder's rules on the first Kc colours (the other colours empty)
        C = dec._consts()
        B_c = float((C.b[:Kc] ** 2).sum())
        psi = torch.zeros(K, M, dtype=torch.float64)
        psi[:Kc] = torch.as_tensor(rng.normal(size=(Kc, M)) * 0.6)
        Psi0 = op.to_phys(1.0, psi[:Kc].numpy())
        for u in (1e-4, 3e-3, 0.2, 2.5):
            ut = torch.tensor(u, dtype=torch.float64)
            Pu = expm(G * u) @ Psi0
            g, pu = dec._flow(psi, ut, C)
            mine = op.to_phys(float(g), pu[:Kc].numpy()) * math.exp(-0.5 * B_c * u)
            assert np.abs(Pu - mine).max() < 1e-9 * np.abs(Psi0).max(), (mem, u)
            r_op = np.array([np.linalg.norm(c @ Pu) ** 2 for c in op.C]) / (Pu @ Pu)
            r_my = dec._rates_g(g, pu, C)[:Kc].numpy()
            assert np.allclose(r_op, r_my, rtol=1e-8, atol=1e-10)
            # compensator: minus the log of the norm, less the part of the absent colours' references
            comp = float(dec.closed_gap_compensators(psi.reshape(-1), ut)) / float(dec.gain())
            comp -= (float(C.B) - B_c) * u
            assert abs(comp + math.log((Pu @ Pu) / (Psi0 @ Psi0))) < 1e-9 * max(1.0, abs(comp))
            # the stored state after the gap has the same rates, and the click of detector e
            left = dec._decay_field(psi.reshape(-1), ut)
            assert np.allclose(dec.field_type_rates(left)[:Kc].numpy(), r_op, rtol=1e-8, atol=1e-10)
            for e in (0, Kc - 1):
                after = op.C[e] @ Pu
                amp = float((pu[e] * C.sg).sum())
                mine = op.to_phys(float(g) + amp / float(C.b[e]), pu[:Kc].numpy())
                cos = abs(after @ mine) / (np.linalg.norm(after) * np.linalg.norm(mine))
                assert abs(cos - 1.0) < 1e-12
                # the decoder's factor: every colour divided by the same number
                f = float(dec._click_factor(dec._shape(left)[e] @ C.sg, C.b[e]))
                assert np.allclose((dec._shape(left)[:Kc] * f).numpy(), pu[:Kc].numpy() / (float(g) + amp / float(C.b[e])),
                                   rtol=1e-9, atol=1e-12)


@torch.no_grad()
def test_prism_and_shared_ground():
    """What the arrangement says.  Prism: light of colour a changes the rate of
    type c != a only through the norm and the ground amplitude, never through
    the amplitude at detector c.  The click of any detector multiplies every
    colour by the same number.  No reference can be balanced: the K outputs
    are independent, and the references move the ground amplitude."""
    dec = make_model(seed=2).decoder
    C = dec._consts()
    M = dec.M
    psi = dec._shape(random_fields(1, dec, seed=4, scale=0.3))[0]
    amp = psi @ C.sg
    bumped = psi.clone(); bumped[7] += 0.05
    amp2 = bumped @ C.sg
    assert float((amp2 - amp).abs()[torch.arange(K) != 7].max()) <= 1e-13 * float(amp.abs().max())
    assert float((amp2 - amp)[7].abs()) > 1e-6 * float(amp.abs().max())
    one = torch.ones((), dtype=torch.float64)
    r1, r2 = dec._rates_g(one, psi, C), dec._rates_g(one, bumped, C)
    e1, e2 = dec._energy(psi, C), dec._energy(bumped, C)
    others = torch.arange(K) != 7
    want = ((amp + C.b) ** 2 + C.b ** 2 * e2) / (1.0 + e2)
    assert torch.allclose(r2[others], want[others] + 1e-12, rtol=1e-12)
    assert not torch.allclose(r1[others], r2[others], rtol=1e-6)        # they do share the norm
    # the click rescales all colours alike
    f = dec._click_factor(amp[3], C.b[3])
    assert abs(float(f) - float(C.b[3] / (C.b[3] + amp[3]))) < 1e-12 * abs(float(f))
    # the references move the ground amplitude: g(u) != 1, and the total rate can rise in a gap
    g, _ = dec._flow(psi, torch.tensor(5.0, dtype=torch.float64), C)
    assert abs(float(g) - 1.0) > 1e-6
    slow = torch.zeros(K, M, dtype=torch.float64); slow[:, -1] = -0.2 * C.b / C.b.max()
    us = torch.logspace(-3, 2, 200, dtype=torch.float64)
    gs, ps = dec._flow(slow.unsqueeze(0), us, C)
    lam = dec._rates_g(gs, ps, C).sum(-1)
    assert float(lam.max()) > float(lam[0]) * (1.0 + 1e-6)


def test_closed_compensator():
    """C5 = the integral of C3 over the gap (trapezoid on a grid that resolves
    a microsecond), it adds over a gap cut in two, it broadcasts the way the
    streaming evaluator calls it, and `scale` multiplies it."""
    model = make_model(seed=5)
    dec = model.decoder
    psi = random_fields(12, dec, seed=6, scale=2.0)
    u = 10.0 ** torch.linspace(-6, 1.5, 12, dtype=torch.float64)
    with torch.no_grad():
        comp = dec.closed_gap_compensators(psi, u)
        grid = torch.cat([torch.zeros(1, dtype=torch.float64), torch.logspace(-11, 0, 8000, dtype=torch.float64)])
        tt = u.unsqueeze(-1) * grid
        lam = dec.field_rate(dec._decay_field(psi.unsqueeze(1), tt))
        quad = torch.trapezoid(lam, tt, dim=-1)
        assert torch.allclose(comp, quad, rtol=1e-4), float(((comp - quad) / quad).abs().max())
        # additivity: the state at u1 is scaled to g = 1, which the rates do not see
        u1 = 0.37 * u
        mid = dec._decay_field(psi, u1)
        two = dec.closed_gap_compensators(psi, u1) + dec.closed_gap_compensators(mid, u - u1)
        assert torch.allclose(comp, two, rtol=1e-9, atol=1e-12)
        assert torch.allclose(dec.closed_gap_compensators(psi, u, scale=1.7), 1.7 * comp, rtol=1e-12)
        # one right state against a grid of elapsed times
        packed = torch.cat([torch.zeros(12, 5, dtype=torch.float64), psi], dim=-1).view(3, 4, -1)
        g = (u.view(3, 4, 1) * torch.tensor([0.1, 0.5, 1.0], dtype=torch.float64))
        many = dec.closed_gap_compensators(packed.unsqueeze(2), g)
        assert many.shape == (3, 4, 3) and torch.allclose(many[..., -1].reshape(-1), comp, rtol=1e-12)
        assert float(dec.closed_gap_compensators(torch.zeros(dec.n, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64))) \
            == 2.0 * dec.rate_bounds()[0] or abs(float(dec.closed_gap_compensators(
                torch.zeros(dec.n, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64))) - 2.0 * dec.rate_bounds()[0]) < 1e-9


def test_two_computations_match_loop_and_carry():
    """The sequential pass (no gradients) and the parallel scan (with
    gradients) give the same states, every arrival of them follows the rules
    C1-C7 from the state before it, also over a window cut in two with the
    state carried, with the click switched off and with one memory per
    colour.  (Arrival by arrival from the decoder's own state: with the click
    a difference in the last digit can grow along a window.)"""
    for extra in ({}, {"mimic6_click": False}, {"mimic6_memories": [0.02]}):
        model = make_model(seed=6, kick=3.0, **extra)
        dec = model.decoder
        marks, dt = random_stream(3, 96, seed=7)
        n = dec.n
        with torch.no_grad():
            r_seq, l_seq = states_of(model, marks, dt)
        r_par, l_par = states_of(model, marks, dt)
        r_seq, l_seq = r_seq[..., -n:], l_seq[..., -n:]
        scale = max(float(r_seq.abs().max()), 1.0)
        assert float(r_seq.abs().max()) > 1e-4
        assert float((r_par[..., -n:].detach() - r_seq).abs().max()) < 1e-9 * scale, extra
        assert float((l_par[..., -n:].detach() - l_seq).abs().max()) < 1e-9 * max(float(l_seq.abs().max()), 1.0), extra
        with torch.no_grad():
            sizes = _backbone_sizes(model, marks, dt)
            typed, types = marks.sum(-1) > 0, marks.argmax(-1)
            for i in range(dt.shape[1]):
                (g, pl), rel, _, (g2, pr) = one_step(dec, dec._shape(r_seq[:, i]), dt[:, i], types[:, i], typed[:, i],
                                                     sizes[:, i])
                left = (pl / g.view(-1, 1, 1)).reshape(3, -1)
                right = (pr / g2.view(-1, 1, 1)).reshape(3, -1)
                assert float((left - l_seq[:, i]).abs().max()) < 1e-9 * max(float(left.abs().max()), 1.0), (extra, i)
                assert float((right - r_seq[:, i + 1]).abs().max()) < 1e-9 * max(float(right.abs().max()), 1.0), (extra, i)
                assert torch.allclose(dec.field_type_rates(l_seq[:, i]), rel, rtol=1e-8), (extra, i)
        # carried state: [L*H | field] of the first half starts the second
        L, H = dec.num_layers, dec.recurrent_hidden_size
        with torch.no_grad():
            r1, _ = states_of(model, marks[:, :40], dt[:, :40])
            carry = torch.cat([r1[:, -1, : L * H], r1[:, -1, -n:]], dim=-1)
            r2, l2 = states_of(model, marks[:, 40:], dt[:, 40:], old=carry)
        assert float((r2[:, 1:, -n:] - r_seq[:, 41:]).abs().max()) < 1e-9 * scale
        assert float((l2[..., -n:] - l_seq[:, 40:]).abs().max()) < 1e-9 * scale


def test_long_window_is_stable():
    """A window of 1024 arrivals in single precision parameters: finite states
    and rates, and the two computations agree."""
    model = make_model(seed=8, double=False, kick=2.0)
    dec = model.decoder
    marks, dt = random_stream(2, 1024, seed=9)
    marks, dt = marks.float(), dt.float()
    with torch.no_grad():
        r_seq, l_seq = states_of(model, marks, dt)
    r_par, l_par = states_of(model, marks, dt)
    assert torch.isfinite(r_seq).all() and torch.isfinite(l_par).all()
    n = dec.n
    lam = dec.field_rate(l_seq[..., -n:])
    assert torch.isfinite(lam).all() and float(lam.min()) > 0
    assert float((r_par[..., -n:] - r_seq[..., -n:]).abs().max()) < 1e-4 * max(float(r_seq[..., -n:].abs().max()), 1.0)


def test_left_limits():
    """hidden_from_right at the realised gap is the event's left state."""
    model = make_model(seed=10, kick=3.0)
    dec = model.decoder
    marks, dt = random_stream(2, 24, seed=11)
    with torch.no_grad():
        right, left = states_of(model, marks, dt)
        h = dec.hidden_from_right(right[:, :-1], dt.unsqueeze(-1))[:, :, 0]
        assert float((h - left).abs().max()) < 1e-9 * max(float(left.abs().max()), 1.0)
        f = dec.field_from_right(right[:, :-1], dt.unsqueeze(-1))[:, :, 0]
        assert float((f - left[..., -dec.n:]).abs().max()) < 1e-9 * max(float(left.abs().max()), 1.0)


def test_loss_is_the_point_process_likelihood():
    """compute_loss = -(sum_i log rate_{e_i}(t_i) - sum of C5 over the gaps),
    with log lambda for untyped arrivals, for the window and its target."""
    model = make_model(seed=7, kick=3.0)
    dec = model.decoder
    marks, dt = random_stream(4, 33, seed=8)
    batch = {"input_times": dt[:, :32], "input_marks": marks[:, :32],
             "target_time": dt[:, 32], "target_marks": marks[:, 32]}
    with torch.no_grad():
        loss, _ = model.compute_loss(batch, CPU)
        right, left = states_of(model, marks, dt)
        psi = left[..., -dec.n:]
        rates = float(dec.gain()) * dec.field_type_rates(psi)
        lam = dec.field_rate(psi)
        assert torch.allclose(rates.sum(-1), lam, rtol=1e-12)
        typed = marks.sum(-1) > 0
        e = marks.argmax(-1)
        logp = torch.where(typed, torch.log(rates.gather(-1, e.unsqueeze(-1)).squeeze(-1)), torch.log(lam))
        comp = dec.closed_gap_compensators(right[:, :-1], dt)
        ref = -(logp.sum(1) - comp.sum(1)).mean()
    assert abs(float(loss) - float(ref)) < 1e-6 * abs(float(ref)), (float(loss), float(ref))


def _loss_of(model, marks, dt, right, rates):
    dec = model.decoder
    rates = dec.gain() * rates
    typed = marks.sum(-1) > 0
    e = marks.argmax(-1)
    logp = torch.where(typed, torch.log(rates.gather(-1, e.unsqueeze(-1)).squeeze(-1)), torch.log(rates.sum(-1)))
    comp = dec.closed_gap_compensators(right[:, :-1], dt)
    return -(logp.sum(1) - comp.sum(1)).mean()


def test_gradients():
    """Every part of the model is trained by the likelihood.  The gradient of
    the parallel computation is that of the plain loop with the centring
    probabilities, the divisor of C4 and the factor of C6 as given numbers,
    and it is a descent direction of the loss whose gradient holds only the
    centring probabilities fixed."""
    model = make_model(seed=9, kick=3.0)
    dec = model.decoder
    marks, dt = random_stream(4, 33, seed=10)
    batch = {"input_times": dt[:, :32], "input_marks": marks[:, :32],
             "target_time": dt[:, 32], "target_marks": marks[:, 32]}
    loss, _ = model.compute_loss(batch, CPU)
    loss.backward()
    names = ("log_gain", "ref_raw", "amp_raw", "bg_table")
    got = {}
    for name in names:
        g = getattr(dec, name).grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0, name
        got[name] = g.clone()
    for mod in (dec.kick, dec.gate, dec.impulse_projections[0], dec.output_projections[-1]):
        g = mod.weight.grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0
    got_kick = dec.kick.weight.grad.clone()
    model.zero_grad()
    ref = _loss_of(model, marks, dt, *fixed_loop(model, marks, dt))
    assert abs(float(ref) - float(loss)) < 1e-7 * abs(float(loss)), (float(ref), float(loss))
    ref.backward()
    for name in names:
        g = getattr(dec, name).grad
        assert torch.allclose(g, got[name], rtol=1e-5, atol=1e-7 * float(got[name].abs().max())), name
    assert torch.allclose(dec.kick.weight.grad, got_kick, rtol=1e-5, atol=1e-7 * float(got_kick.abs().max()))
    model.zero_grad()
    full = _loss_of(model, marks, dt, *reference_loop(model, marks, dt))
    assert abs(float(full) - float(loss)) < 1e-3 * abs(float(loss)), (float(full), float(loss))
    full.backward()
    dot = sum(float((getattr(dec, name).grad * got[name]).sum()) for name in names) \
        + float((dec.kick.weight.grad * got_kick).sum())
    assert dot > 0, dot


@torch.no_grad()
def test_window_bound_dominates_the_rate():
    """window_bound is at least the largest rate over its window (fine grid),
    for small and for large fields and for windows of every length, it tends
    to the rate itself for a short window, and thinning_window returns a
    window whose bound expects at most 2 eta proposals."""
    dec = make_model(seed=11).decoder
    C = dec._consts()
    worst, tight = 0.0, []
    for seed, scale in ((1, 0.05), (2, 1.0), (3, 10.0), (4, 300.0)):
        psi = dec._shape(random_fields(40, dec, seed=seed, scale=scale))
        t0 = 10.0 ** (-6.0 + 6.0 * torch.rand(40, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
        g0, p0 = dec._flow(psi, t0, C)
        hs = 10.0 ** torch.linspace(-7, 2, 10, dtype=torch.float64).repeat(40, 1)
        bd = dec.window_bound(g0, p0, hs, C)                                         # [40, 10]
        grid = torch.cat([torch.zeros(1, dtype=torch.float64), torch.logspace(-6, 0, 400, dtype=torch.float64)])
        for j in range(hs.shape[1]):
            tt = hs[:, j:j + 1] * grid                                               # [40, G]
            # the flow from (g0, p0): one more quiet interval of the linear evolution
            e = tt.unsqueeze(-1) * C.om
            pg = p0.unsqueeze(1) * torch.exp(-e).unsqueeze(-2)
            gg = g0.unsqueeze(1) - ((p0.unsqueeze(1) * ((-torch.expm1(-e)) * C.q).unsqueeze(-2)).sum(-1) * C.b).sum(-1)
            lam = dec._rates_g(gg, pg, C).sum(-1)
            worst = max(worst, float((lam.max(dim=1).values / bd[:, j]).max()))
        now = dec._rates_g(g0, p0, C).sum(-1)
        tight.append(float((dec.window_bound(g0, p0, torch.full((40, 1), 1e-12, dtype=torch.float64), C)[:, 0] / now).max()))
        h, m_b = dec.thinning_window(psi, t0, 3.0, C)
        assert bool((h > 0).all()) and bool((m_b * h <= 4.0 + 1e-9).all())
        assert bool((m_b >= 3.0 * now * (1.0 - 1e-12)).all())
    assert worst <= 1.0 + 1e-12, worst
    assert max(tight) < 1.0 + 1e-3, tight


def _simulate(model, n, T, seed, burn_in=0.0, kappa=1.0, groups=1):
    from volume_set_mtpp.evaluation import stylized_facts as sf
    dec = model.decoder
    packed0 = torch.cat([dec.init_state.detach().reshape(1, -1).expand(n, -1),
                         torch.zeros(n, dec.carry_extra_dim, dtype=dec.init_state.dtype)], dim=1)
    model._sim_rate_k = kappa
    try:
        out = sf.simulate_stream_thinning_exact(model, None, CPU, 0, n, seed=seed, duration=T,
                                                init_packed=packed0, burn_in=burn_in, groups=groups)
    finally:
        model._sim_rate_k = 1.0
    return out, dict(sf.LAST_THINNING_STATS)


def _ks(u):
    srt = np.sort(u)
    return np.abs(np.arange(1, len(srt) + 1) / len(srt) - (1 - np.exp(-srt))).max()


def _score(model, marks, dts, cum, T, scale=1.0):
    """Compensators of the realised gaps, log p of the drawn types and its
    expectation, the stored arrivals at the end, the number of arrivals."""
    dec = model.decoder
    us, n_ev, stored_end, got, want = [], 0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for i in range(marks.shape[0]):
            keep = cum[i] <= T
            m = torch.as_tensor(marks[i][keep]).double().unsqueeze(0)
            d = torch.as_tensor(dts[i][keep]).double().unsqueeze(0)
            right, left = states_of(model, m, d)
            us.append(dec.closed_gap_compensators(right[:, :-1], d, scale=scale)[0])
            p = torch.softmax(dec.mark_score(left), -1)[0]
            drawn = m[0].argmax(-1)
            got += float(torch.log(p.gather(-1, drawn.unsqueeze(-1))).sum())
            want += float((p * torch.log(p)).sum())
            stored_end += float(dec.stored_arrivals(right[0, -1, -dec.n:]))
            n_ev += int(keep.sum())
    return torch.cat(us).numpy(), n_ev, stored_end, got, want


def test_sampler_matches_likelihood():
    """Arrivals drawn by Ogata thinning under the window bound, scored by the
    likelihood code: the per-gap compensators are Exp(1), the drawn types
    follow p, no proposal sees a rate above its bound, and the stored arrivals
    balance: what the arrivals added, minus what the gaps released, is what
    the field holds at the end."""
    from volume_set_mtpp.evaluation import stylized_facts as sf
    assert sf.CLOSED_SAMPLER == "thinning"
    model = make_model(seed=13, kick=2.0)
    dec = model.decoder
    model.eval()
    n, T = 16, 25.0
    (marks, dts, cum), stats = _simulate(model, n, T, seed=3)
    assert stats["sampler"] == "ogata-thinning-window-bound" and stats["model"] == "mimic6"
    assert stats["max_rate_over_local_bound"] <= 1.0 + 1e-9
    # the rate right after an arrival is led by the fastest memories and falls within the window,
    # so most proposals of a window are thinned
    assert 0.05 < stats["accept_rate"] <= 1.0, stats["accept_rate"]
    dec.reset_stats(); dec.collect_stats = True
    u, n_ev, stored_end, got, want = _score(model, marks, dts, cum, T)
    dec.collect_stats = False
    assert n_ev > 8000, n_ev
    assert abs(u.mean() - 1.0) < 0.04, u.mean()
    assert _ks(u) < 0.025, _ks(u)
    assert abs(got - want) < 0.03 * abs(want), (got, want)       # drawn types follow p
    summ = dec.stats_summary()
    acc = dec._stats
    released = float(acc["field_comp"])
    added = float(acc["stored_click"]) + float(acc["stored_jump"])
    # exact up to rounding, except where a state passes g_inf = 0, on which C8 has no finite value
    assert abs(added - released - stored_end) < 1e-3 * max(abs(added), 1.0), (added, released, stored_end)
    rate = n_ev / (n * T)
    assert abs(stats["rate"] - rate) / rate < 1e-9
    assert summ["model"] == "mimic6" and len(summ["memories"]) == dec.M and summ["typed_fraction"] == 1.0
    assert len(summ["colour_excitation"]) == K and len(summ["memory_energy"]) == dec.M
    assert abs(stats["sim_n_branch"] - summ["n_branch"]) < 0.05


def test_kappa_and_groups():
    """kappa multiplies the rates (the gain): a stream drawn at kappa has
    Exp(1) compensators under the likelihood scaled by kappa and not under
    the trained one.  Groups are blocks of rows."""
    from volume_set_mtpp.evaluation import stylized_facts as sf
    model = make_model(seed=14, kick=2.0)
    model.eval()
    n, T, kappa = 12, 20.0, 1.5
    (m2, d2, cum2), s2 = _simulate(model, n, T, seed=5, kappa=kappa)
    assert s2["kappa"] == kappa
    u_k = _score(model, m2, d2, cum2, T, scale=kappa)[0]
    u_1 = _score(model, m2, d2, cum2, T, scale=1.0)[0]
    assert abs(u_k.mean() - 1.0) < 0.04 and _ks(u_k) < 0.03, (u_k.mean(), _ks(u_k))
    assert abs(u_1.mean() - 1.0 / kappa) < 0.04
    assert abs(s2["dark_rate"] / (kappa * model.decoder.rate_bounds()[0]) - 1.0) < 1e-9
    (_, _, _), s3 = _simulate(model, 12, 10.0, seed=5, burn_in=5.0, groups=4)
    assert len(sf.LAST_THINNING_GROUP_STATS) == 4
    assert sum(g["arrivals"] for g in sf.LAST_THINNING_GROUP_STATS) == s3["arrivals"]


def test_streaming_evaluator_closed_form():
    """genuine_eval's streaming metrics on a stream drawn from the model: the
    closed-form path gives mean u = 1 and a small KS, and lanes agree with the
    one-lane walk."""
    from volume_set_mtpp.evaluation.genuine_eval import streaming_metrics, _ks_vs_exp1
    # no clock tick: the evaluator rounds observed gaps to it, and a drawn stream has gaps of any
    # length (with a microsecond memory a sixth of them are below two microseconds at the start)
    model = make_model(seed=15, kick=2.0, double=False, mimic6_time_quantum=0.0)
    model.eval()
    (marks, dts, cum), _ = _simulate(model, 1, 120.0, seed=7)
    keep = cum[0] <= 120.0
    td = torch.as_tensor(dts[0][keep]).float()
    mk = torch.as_tensor(marks[0][keep]).float()

    class DS:
        time_deltas, marks, zones = td, mk, [(0, int(td.numel()))]
    a = streaming_metrics(model, DS, 1, CPU, 60.0, 64, chunk_events=256)
    assert a["n_ev"] == int(td.numel())
    assert abs(a["u"].mean() - 1.0) < 0.06, a["u"].mean()
    assert _ks_vs_exp1(a["u"]) < 0.04
    b = streaming_metrics(model, DS, 1, CPU, 60.0, 64, chunk_events=256, lanes=4)
    assert b["lanes"] > 1
    assert abs(a["time_nll_sum"] - b["time_nll_sum"]) < 1e-3 * abs(a["time_nll_sum"]) + 1e-2
    assert abs(a["nll_sum"] - b["nll_sum"]) < 1e-3 * abs(a["nll_sum"]) + 1e-2


def test_training_reduces_the_loss():
    """A few optimiser steps on a stream drawn from another setting of the
    model lower the loss on it, and the states stay finite."""
    teacher = make_model(seed=16, kick=3.0)
    teacher.eval()
    (marks, dts, cum), _ = _simulate(teacher, 4, 20.0, seed=9)
    n = int(min((cum[i] <= 20.0).sum() for i in range(4))) - 1
    n = min(n, 300)
    m = torch.as_tensor(marks[:, :n + 1]).double()
    d = torch.as_tensor(dts[:, :n + 1]).double()
    batch = {"input_times": d[:, :n], "input_marks": m[:, :n], "target_time": d[:, n], "target_marks": m[:, n]}
    model = make_model(seed=17)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    losses = []
    for step in range(30):
        loss, _ = model.compute_loss(batch, CPU)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        opt.step()
        losses.append(float(loss))
    assert sum(losses[-5:]) / 5.0 < losses[0], (losses[0], losses[-5:])


def test_train_defaults_and_name():
    """train.py: --decoder-type mimic6 gives the closed-form compensator, every
    arrival, and the model name mimic6; the other names keep theirs."""
    from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults

    def parse(*argv):
        a = build_parser().parse_args(list(argv))
        filled = resolve_decoder_defaults(a)
        return a, filled
    a, filled = parse("--decoder-type", "mimic6")
    assert (a.decoder_type, a.model_name, a.compensator, a.count_untyped) == ("mimic6", "mimic6", "closed", True)
    assert "compensator" in filled and "count_untyped" in filled
    assert tuple(float(v) for v in a.mimic6_memories.split(",")) == tuple(DEFAULT_MEMORIES)
    assert (a.mimic6_branch_table, a.mimic6_branch_network, a.mimic6_fill, a.mimic6_no_click) == (0.1, 0.3, 0.1, False)
    b, _ = parse("--decoder-type", "mimic3")
    assert (b.decoder_type, b.model_name) == ("mimic2", "mimic3")
    c, _ = parse("--decoder-type", "mimic5")
    assert (c.decoder_type, c.model_name) == ("mimic2", "mimic5")
    d, _ = parse("--decoder-type", "mimic4")
    assert (d.decoder_type, d.model_name, d.compensator) == ("mimic4", "mimic4", "closed")
    assert isinstance(make_model().decoder, Mimic6Decoder)


TESTS = [test_init_scales, test_one_output_drains_every_memory, test_rules_are_those_of_homodyne_counting,
         test_prism_and_shared_ground, test_closed_compensator, test_two_computations_match_loop_and_carry,
         test_long_window_is_stable, test_left_limits, test_loss_is_the_point_process_likelihood,
         test_gradients, test_window_bound_dominates_the_rate, test_sampler_matches_likelihood,
         test_kappa_and_groups, test_streaming_evaluator_closed_form, test_training_reduces_the_loss,
         test_train_defaults_and_name]

if __name__ == "__main__":
    import time
    for t in TESTS:
        t0 = time.time()
        t()
        print(f"ok  {t.__name__}  ({time.time() - t0:.1f} s)", flush=True)
    print(f"{len(TESTS)} tests passed")
