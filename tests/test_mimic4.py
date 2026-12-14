"""Checks for mimic4 (mimic4_decoder.py): one emitter and one detector per event
type, the equations of homodyne counting with a single detector, the
closed-form compensator, the two computations of the states, and the sampler.

Run:  PYTHONPATH=. python3 tests/test_mimic4.py        (or pytest tests/test_mimic4.py)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
from volume_set_mtpp.models.mimic4_decoder import Mimic4Decoder, mimic4_init_scales, MEMORY_RANGE, STORED_FLOOR

K = 68
MO_B, MO_A = 40, 41                 # sell / buy market order in the fixed vocabulary


def type_rates(total=40.0, seed=5, lo=0.02, hi=8.0):
    """Rates spread over three decades, as the types of an order book are."""
    g = torch.Generator().manual_seed(seed)
    r = torch.exp(torch.linspace(math.log(lo), math.log(hi), K, dtype=torch.float64))[torch.randperm(K, generator=g)]
    return (r * total / r.sum()).tolist()


def make_model(seed=0, rate=40.0, hidden=16, double=True, rates="spread", kick=1.0, **extra):
    torch.manual_seed(seed)
    cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=hidden,
               decoder_type="mimic4", s2p2_layers=2, s2p2_scan=True, s2p2_readout="output",
               target_rate=rate, mark_head="categorical", quad_compensator=True, s2p2_consistent_query=True,
               count_untyped_arrivals=True,
               mimic4_type_rates=type_rates(rate) if rates == "spread" else rates)
    cfg.update(extra)
    model = create_volume_set_mtpp(K, cfg, torch.device("cpu"), use_volume=False)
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


def ray_gap(a, b):
    """Largest difference between two sets of angles as rays (theta and theta + pi are one state)."""
    return float(torch.sin(a - b).abs().max())


def random_angles(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, K, generator=g, dtype=torch.float64) - 0.5) * math.pi * \
        10.0 ** (-3.0 * torch.rand(n, 1, generator=g, dtype=torch.float64))


def test_init_scales():
    """Starting values: memory = mean time between two arrivals of the type
    (inside the range), reference rates = one share of every type's rate,
    kick units per emitter in proportion to the root of the type's share."""
    r = type_rates(40.0)
    sc = mimic4_init_scales(r, 40.0, K, hidden=64)
    lo, hi = MEMORY_RANGE
    for x, t in zip(r, sc["memories"]):
        assert abs(t - min(max(1.0 / x, lo), hi)) < 1e-12 * t
    share = sc["reference_share"]
    assert 0.5 < share < 1.0 and 0.0 < sc["branching_start"] < 0.4
    assert abs(share + sc["branching_start"] - 1.0) < 1e-9
    assert abs(sum(sc["reference_rates"]) - share * sum(r)) < 1e-9
    q2 = [2.0 * b * t for b, t in zip(sc["reference_rates"], sc["memories"])]
    # (1 + q^2) alpha^2 summed over emitters is the table's starting branching ratio
    assert abs(sum((1 + q) * a * a for q, a in zip(q2, sc["alpha"])) - 0.1) < 1e-12
    even = mimic4_init_scales(None, 40.0, K)
    assert max(even["memories"]) - min(even["memories"]) < 1e-12
    # one starting memory for every emitter: short memories hold little of the reference, so the
    # click takes little out again and the starting branching ratio is close to that of the kicks
    fast = mimic4_init_scales(r, 40.0, K, hidden=64, memory_start=0.01)
    assert set(fast["memories"]) == {0.01} and fast["memory_start"] == 0.01
    assert sc["branching_start"] < fast["branching_start"] <= 0.4 + 1e-12
    q2f = [2.0 * b * t for b, t in zip(fast["reference_rates"], fast["memories"])]
    assert abs(sum((1 + q) * a * a for q, a in zip(q2f, fast["alpha"])) - 0.1) < 1e-12
    m_fast = make_model(mimic4_memory_start=0.01)
    assert torch.allclose(m_fast.decoder.memories(), torch.full((K,), 0.01, dtype=torch.float64))
    absent = mimic4_init_scales([0.0] + r[1:], 40.0, K)
    assert absent["memories"][0] == hi and absent["reference_rates"][0] > 0
    model = make_model()
    dec = model.decoder
    assert isinstance(dec, Mimic4Decoder) and dec.n == K and dec.carry_extra_dim == K
    assert torch.allclose(dec.memories(), torch.tensor(dec.init_scales["memories"], dtype=torch.float64))
    assert torch.allclose(dec.dark(), torch.tensor(dec.init_scales["reference_rates"], dtype=torch.float64))
    assert not hasattr(dec, "rate_w") and not hasattr(dec, "mark")


def test_rules_are_those_of_homodyne_counting():
    """N1, N3, N4, N5 against the operators of one emitter: L = sqrt(gamma)|0><1|,
    detector operator M = L + beta, evolution without a click generated by
    G = -L^T L / 2 - beta L - beta^2 / 2 (the term beta L is the Hamiltonian
    that comes with the reference), rate |M Psi|^2 / |Psi|^2, state after a
    click M Psi.  One step of the rule averages to the master equation of the
    emitter alone.  With the clock kappa every operator is that of
    sqrt(kappa) L and sqrt(kappa) beta."""
    model = make_model(seed=1)
    dec = model.decoder
    with torch.no_grad():
        dec.mem_raw.normal_(0.0, 0.5)
        dec.ref_raw.normal_(0.0, 0.5)
    th = random_angles(40, seed=2)
    c, x = torch.cos(th), torch.sin(th)
    psi = torch.stack([c, x], dim=-1)                                     # [n, K, 2]
    for kappa in (1.0, 1.7):
        dec.clock = kappa
        try:
            gamma = kappa * 2.0 / dec.memories()
            beta = math.sqrt(kappa) * dec.reference_amplitudes()
            L = torch.zeros(K, 2, 2, dtype=torch.float64); L[:, 0, 1] = torch.sqrt(gamma)
            M = L + beta.view(K, 1, 1) * torch.eye(2, dtype=torch.float64)
            G = -0.5 * L.transpose(1, 2) @ L - beta.view(K, 1, 1) * L - 0.5 * (beta ** 2).view(K, 1, 1) * torch.eye(2, dtype=torch.float64)
            Ham = beta.view(K, 1, 1) * (L - L.transpose(1, 2))
            assert torch.allclose(G, -0.5 * Ham - 0.5 * M.transpose(1, 2) @ M, rtol=1e-12, atol=1e-12)
            # N1
            mp = torch.einsum("kij,nkj->nki", M, psi)
            assert torch.allclose(dec.field_type_rates(th), (mp ** 2).sum(-1), rtol=1e-9, atol=1e-11)
            assert torch.allclose(dec.field_rate(th), (mp ** 2).sum(-1).sum(-1), rtol=1e-9)
            # N3 and N4: the ray, and the norm that is left
            for u in (1e-6, 3e-3, 0.4, 20.0):
                out = torch.einsum("kij,nkj->nki", torch.linalg.matrix_exp(G * u), psi)
                want = torch.atan2(out[..., 1], out[..., 0])
                got = dec._decay_field(th, torch.full((th.shape[0],), u, dtype=torch.float64))
                assert ray_gap(got, want) < 1e-9
                comp = dec.closed_gap_compensators(th, torch.full((th.shape[0],), u, dtype=torch.float64))
                assert torch.allclose(comp, -torch.log((out ** 2).sum(-1)).sum(-1), rtol=1e-8, atol=1e-10)
            # one step of the rule = the master equation with the operators L alone, per emitter
            A = torch.randn(K, 2, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
            rho = A @ A.transpose(1, 2)
            rule = G @ rho + rho @ G.transpose(1, 2) + M @ rho @ M.transpose(1, 2)
            master = L @ rho @ L.transpose(1, 2) - 0.5 * (L.transpose(1, 2) @ L @ rho + rho @ L.transpose(1, 2) @ L)
            assert float((rule - master).abs().max()) < 1e-9 * float(gamma.max())
        finally:
            dec.clock = 1.0
    # N5 in the decoder: a window of one arrival with the feedback switched off
    with torch.no_grad():
        dec.amp_raw.zero_(); dec.bg_table.zero_()
        B = 40
        types = torch.randint(0, K, (B,), generator=torch.Generator().manual_seed(4))
        marks = F.one_hot(types, K).double().unsqueeze(1)
        gap = torch.full((B, 1), 0.05, dtype=torch.float64)
        L_, H = dec.num_layers, dec.recurrent_hidden_size
        old = torch.cat([dec.init_state.detach().reshape(1, -1).expand(B, -1), th], dim=1)
        right, left = states_of(model, marks, gap, old=old)
        th_left = dec._decay_field(th, gap[:, 0])
        assert ray_gap(left[:, 0, -K:], th_left) < 1e-12
        gamma, beta = 2.0 / dec.memories(), dec.reference_amplitudes()
        cl, xl = torch.cos(th_left), torch.sin(th_left)
        c_new = torch.sqrt(gamma) * xl + beta * cl                       # M Psi, every emitter
        x_new = beta * xl
        clicked = F.one_hot(types, K).bool()
        want = torch.where(clicked, torch.atan2(x_new, c_new), th_left)   # the emitter of the type that arrived, alone
        assert ray_gap(right[:, 1, -K:], want) < 1e-12
        # the same click in the gauge c = 1: x <- x / (1 + sqrt(gamma) x / beta)
        phi = torch.tan(th_left)
        assert torch.allclose(torch.tan(right[:, 1, -K:])[clicked],
                              (phi / (1.0 + torch.sqrt(gamma) * phi / beta))[clicked], rtol=1e-8, atol=1e-12)


def test_closed_compensator():
    """N4 against a fine numerical integral of the total rate along the path
    without a click, on states where the rate rises inside the gap too."""
    model = make_model(seed=2, kick=6.0)
    dec = model.decoder
    marks, dt = random_stream(3, 40, seed=2)
    with torch.no_grad():
        right, _ = states_of(model, marks, dt)
        gaps = 10.0 ** torch.linspace(-6.5, 1.5, 120, dtype=torch.float64).reshape(3, 40)
        rel = torch.cat([torch.zeros(1, dtype=torch.float64), torch.logspace(-12, 0, 40001, dtype=torch.float64)])
        for kappa in (1.0, 1.4):
            dec.clock = kappa
            try:
                closed = dec.closed_gap_compensators(right[:, :-1], gaps)
                worst, rises = 0.0, 0
                for b in range(3):
                    for i in range(0, 40, 3):
                        u = gaps[b, i] * rel
                        lam = dec.field_rate(dec.field_from_right(right[b:b + 1, i:i + 1], u.reshape(1, 1, -1))[0, 0])
                        rises += int(bool((lam[1:] > lam[:-1] * (1 + 1e-9)).any()))
                        num = float((0.5 * (lam[1:] + lam[:-1]) * (u[1:] - u[:-1])).sum())
                        worst = max(worst, abs(num - float(closed[b, i])) / float(closed[b, i]))
                assert worst < 2e-6, worst
                assert rises > 0          # unlike mimic3, the total rate is not monotone inside a gap
            finally:
                dec.clock = 1.0
        try:
            dec.closed_gap_compensators(right[:, :-1], gaps, scale=1.5)
            raise AssertionError("a multiplier on the compensator must be refused")
        except ValueError:
            pass


def reference_loop(model, marks, dt, theta0=None):
    """Plain, differentiable implementation of N1, N3, N5, N6 for one window:
    the click as the operator (c, x) <- (sqrt(gamma) x + beta c, beta x), the
    centring probabilities detached."""
    dec = model.decoder
    B, N = dt.shape
    base_r, base_l = super(type(dec), dec).get_states_and_event_left_states(marks, torch.cumsum(dt, 1))
    sizes = dec.kick(torch.sigmoid(dec.gate(base_l)) * torch.tanh(base_l)) * dec.kick_unit
    tau, beta = dec.memories(), dec.reference_amplitudes()
    gamma, omega = 2.0 / tau, 1.0 / tau
    a, ctab = dec.amp_raw * dec.alpha, dec.bg_table
    c = torch.ones(B, K, dtype=dt.dtype) if theta0 is None else torch.cos(theta0)
    x = torch.zeros(B, K, dtype=dt.dtype) if theta0 is None else torch.sin(theta0)
    lefts, rights, probs, rates = [], [torch.atan2(x, c)], [], []
    for i in range(N):
        d = torch.exp(-omega * dt[:, i:i + 1])
        c = c - (2.0 * beta / torch.sqrt(gamma)) * (1.0 - d) * x
        x = x * d
        rate = ((torch.sqrt(gamma) * x + beta * c) ** 2 + (beta * x) ** 2) / (c * c + x * x) + 1e-12
        p = rate / rate.sum(-1, keepdim=True)
        lefts.append(torch.atan2(x, c)); probs.append(p); rates.append(rate)
        typed = (marks[:, i].sum(-1) > 0)
        e = marks[:, i].argmax(-1)
        m = F.one_hot(e, K).bool() & typed.unsqueeze(-1)
        c, x = torch.where(m, torch.sqrt(gamma) * x + beta * c, c), torch.where(m, beta * x, x)
        pd = p.detach()
        k = (a[e] - pd @ a) + (ctab[e] - pd @ ctab) * sizes[:, i]
        x = x + k * c * typed.to(dt.dtype).unsqueeze(-1)
        nrm = torch.sqrt(c * c + x * x)
        c, x = c / nrm, x / nrm
        rights.append(torch.atan2(x, c))
    return torch.stack(rights, 1), torch.stack(lefts, 1), torch.stack(probs, 1), torch.stack(rates, 1)


def test_two_computations_match_loop_and_carry():
    """The sequential pass (no gradients) and the running products of 2 x 2
    matrices (gradients) both equal the plain loop; a window cut in two with
    the carried state equals the uncut window; an arrival without a scored
    type changes no emitter."""
    model = make_model(seed=3, kick=8.0)          # large kicks: emitters pass through the excited state
    dec = model.decoder
    with torch.no_grad():
        dec.kick.bias.normal_(0.0, 1.0)
        dec.mem_raw.normal_(0.0, 0.5)
    marks, dt = random_stream(3, 96, seed=4)
    H, Lh = dec.recurrent_hidden_size, dec.num_layers
    r_grad, l_grad = states_of(model, marks, dt)                       # with gradients: the scan
    with torch.no_grad():
        right, left = states_of(model, marks, dt)                      # without: the sequential pass
        r_ref, l_ref, p_ref, _ = reference_loop(model, marks, dt)
        assert float((torch.sin(l_ref) ** 2 > 0.5).double().mean()) > 0.05      # the hard regime is reached
        assert ray_gap(right[..., -K:], r_ref) < 1e-9 and ray_gap(left[..., -K:], l_ref) < 1e-9
        assert ray_gap(r_grad[..., -K:], r_ref) < 1e-8 and ray_gap(l_grad[..., -K:], l_ref) < 1e-8
        assert torch.allclose(torch.softmax(dec.mark_score(left), -1), p_ref, rtol=1e-7, atol=1e-11)
        assert float((left[..., :H] - l_grad[..., :H]).abs().max()) == 0.0
        # carry: first 40 arrivals, then the rest from the packed state (both forms)
        r1, _ = states_of(model, marks[:, :40], dt[:, :40])
        for old in (r1[:, -1], torch.cat([r1[:, -1, :Lh * H], r1[:, -1, -K:]], dim=1)):
            r2, l2 = states_of(model, marks[:, 40:], dt[:, 40:], old=old)
            assert ray_gap(r2[:, 1:, -K:], right[:, 41:, -K:]) < 1e-9
            assert ray_gap(l2[..., -K:], left[:, 40:, -K:]) < 1e-9
            assert float((l2[..., :H] - left[:, 40:, :H]).abs().max()) < 1e-9
        untyped = marks.sum(-1) == 0
        assert bool(untyped.any())
        assert float(torch.sin(right[:, 1:, -K:] - left[..., -K:])[untyped].abs().max()) < 1e-12
        # a typed arrival: the click moves the emitter of its type only (then every emitter is kicked)
        assert float(torch.sin(right[:, 1:, -K:] - left[..., -K:])[~untyped].abs().max()) > 1e-3


def test_long_window_is_stable():
    """1024 arrivals with strong kicks, single precision as in training: finite
    states, loss and gradients (the running products are rescaled at every
    doubling step)."""
    model = make_model(seed=5, kick=10.0, double=False)
    marks, dt = random_stream(2, 1025, seed=6)
    marks, dt = marks.float(), dt.float()
    batch = {"input_times": dt[:, :1024], "input_marks": marks[:, :1024],
             "target_time": dt[:, 1024], "target_marks": marks[:, 1024]}
    loss, _ = model.compute_loss(batch, torch.device("cpu"))
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    with torch.no_grad():
        a, _ = states_of(model, marks[:, :1024], dt[:, :1024])
    b, _ = states_of(model, marks[:, :1024], dt[:, :1024])
    assert ray_gap(a[..., -K:].double(), b[..., -K:].double()) < 2e-4      # float32 states, two computations


def test_left_limits():
    """An arrival's own type and its own kick do not enter its own rate or
    mark distribution; they do enter the next one."""
    model = make_model(seed=5)
    marks, dt = random_stream(2, 30, seed=6, untyped=0.0, multi=0.0)
    other = marks.clone()
    other[:, 17] = F.one_hot(torch.tensor([MO_A, MO_B]), K).double()
    other[:, 17] = torch.where(marks[:, 17] == other[:, 17], F.one_hot(torch.tensor([MO_B, MO_A]), K).double(), other[:, 17])
    with torch.no_grad():
        _, la = states_of(model, marks, dt)
        _, lb = states_of(model, other, dt)
    assert torch.equal(la[:, :18], lb[:, :18])
    assert not torch.allclose(la[:, 18], lb[:, 18])


def test_loss_is_the_point_process_likelihood():
    """compute_loss = -(sum_i log rate_{e_i}(t_i) - sum of N4 over the gaps),
    with log lambda for untyped arrivals, for the window and its target."""
    model = make_model(seed=7, kick=4.0)
    dec = model.decoder
    marks, dt = random_stream(4, 33, seed=8)
    batch = {"input_times": dt[:, :32], "input_marks": marks[:, :32],
             "target_time": dt[:, 32], "target_marks": marks[:, 32]}
    with torch.no_grad():
        loss, _ = model.compute_loss(batch, torch.device("cpu"))
        right, left = states_of(model, marks, dt)
        th = left[..., -K:]
        rates = dec.field_type_rates(th)
        lam = dec.field_rate(th)
        assert torch.allclose(rates.sum(-1), lam, rtol=1e-12)
        typed = marks.sum(-1) > 0
        e = marks.argmax(-1)
        logp = torch.where(typed, torch.log(rates.gather(-1, e.unsqueeze(-1)).squeeze(-1)), torch.log(lam))
        comp = dec.closed_gap_compensators(right[:, :-1], dt)
        ref = -(logp.sum(1) - comp.sum(1)).mean()
    assert abs(float(loss) - float(ref)) < 1e-6 * abs(float(ref)), (float(loss), float(ref))


def test_gradients():
    """Every part of the model is trained by the likelihood, and the gradient
    of the parallel computation is that of the plain loop with the centring
    probabilities detached (the click carries gradients)."""
    model = make_model(seed=9, kick=4.0)
    dec = model.decoder
    marks, dt = random_stream(4, 33, seed=10)
    batch = {"input_times": dt[:, :32], "input_marks": marks[:, :32],
             "target_time": dt[:, 32], "target_marks": marks[:, 32]}
    loss, _ = model.compute_loss(batch, torch.device("cpu"))
    loss.backward()
    names = ("mem_raw", "ref_raw", "amp_raw", "bg_table")
    got = {}
    for name in names:
        g = getattr(dec, name).grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0, name
        got[name] = g.clone()
    mods = (dec.kick, dec.gate, dec.impulse_projections[0], dec.output_projections[-1])
    for mod in mods:
        g = mod.weight.grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0
    got_kick = dec.kick.weight.grad.clone()
    # the same loss from the plain loop
    model.zero_grad()
    r_ref, l_ref, p_ref, rates = reference_loop(model, marks, dt)
    typed = marks.sum(-1) > 0
    e = marks.argmax(-1)
    lam = rates.sum(-1)
    logp = torch.where(typed, torch.log(rates.gather(-1, e.unsqueeze(-1)).squeeze(-1)), torch.log(lam))
    comp = dec.closed_gap_compensators(r_ref[:, :-1], dt)
    ref = -(logp.sum(1) - comp.sum(1)).mean()
    assert abs(float(ref) - float(loss)) < 1e-7 * abs(float(loss))
    ref.backward()
    for name in names:
        g = getattr(dec, name).grad
        assert torch.allclose(g, got[name], rtol=1e-5, atol=1e-7 * float(got[name].abs().max())), name
    assert torch.allclose(dec.kick.weight.grad, got_kick, rtol=1e-5, atol=1e-7 * float(got_kick.abs().max()))


def test_local_bound_dominates_the_rate():
    """local_rate_bound is the supremum of every emitter's rate over the rest
    of its path without a click, summed: never below the rate at a later time
    of the gap, never above the ceiling, and reached.  Checked two ways that
    do not use the decoder's crossing rule: along the path in time, and along
    the arc of angles that the path sweeps (a straight line from (c, x) to
    (c - q x, 0), so the short arc between the two directions)."""
    model = make_model(seed=11)
    dec = model.decoder
    with torch.no_grad():
        dec.mem_raw.normal_(0.0, 0.7)
        dec.ref_raw.normal_(0.0, 0.7)
    g = torch.Generator().manual_seed(12)
    th = (torch.rand(80, K, generator=g, dtype=torch.float64) - 0.5) * math.pi         # every state, incl. near the excited one
    c, x = torch.cos(th), torch.sin(th)
    s_arc = torch.linspace(0.0, 1.0, 2001, dtype=torch.float64)
    for kappa in (1.0, 2.5):
        dec.clock = kappa
        try:
            P = dec._params(torch.float64)
            bound = dec.local_rate_bound(c, x, P)
            assert float((bound - dec.rate_bounds()[1]).max()) <= 1e-9 * dec.rate_bounds()[1]
            # (a) the total rate at later times of the gap, on a grid of elapsed times
            u = torch.cat([torch.zeros(1, dtype=torch.float64), torch.logspace(-9, 3, 1200, dtype=torch.float64)])
            cu, xu = dec._flow(c.unsqueeze(1), x.unsqueeze(1), u.unsqueeze(0).expand(c.shape[0], -1), P)
            lam = dec._rates_cx(cu, xu, P).sum(-1)                                          # [n, U]
            assert bool((lam <= bound.unsqueeze(1) * (1 + 1e-9)).all())
            # (b) per emitter, the supremum over the arc of angles of the rest of the path
            a0 = torch.atan2(x, c)
            a1 = torch.atan2(torch.zeros_like(x), c - P.q * x)                              # 0 or pi
            sweep = torch.remainder(a1 - a0 + math.pi, 2.0 * math.pi) - math.pi            # the short way round
            ang = a0.unsqueeze(-1) + sweep.unsqueeze(-1) * s_arc                            # [n, K, S]
            sg, b = P.sg.unsqueeze(-1), P.b.unsqueeze(-1)
            rate = P.clock * ((sg * torch.sin(ang) + b * torch.cos(ang)) ** 2 + (b * torch.sin(ang)) ** 2) + 1e-12
            sup = rate.max(dim=-1).values                                                   # [n, K]
            assert bool((sup.sum(-1) <= bound * (1 + 1e-9)).all())
            assert bool((bound <= sup.sum(-1) * (1 + 1e-4)).all())                          # a supremum, not just a bound
            ends = torch.maximum(rate[..., 0], rate[..., -1])
            assert bool((sup > ends * (1 + 1e-6)).any())           # some paths still rise above both of their end values
        finally:
            dec.clock = 1.0


def _simulate(model, n, T, seed, burn_in=0.0, kappa=1.0, groups=1):
    from volume_set_mtpp.evaluation import stylized_facts as sf
    dec = model.decoder
    packed0 = torch.cat([dec.init_state.detach().reshape(1, -1).expand(n, -1),
                         torch.zeros(n, dec.carry_extra_dim, dtype=dec.init_state.dtype)], dim=1)
    model._sim_rate_k = kappa
    try:
        out = sf.simulate_stream_thinning_exact(model, None, torch.device("cpu"), 0, n, seed=seed, duration=T,
                                                init_packed=packed0, burn_in=burn_in, groups=groups)
    finally:
        model._sim_rate_k = 1.0
    assert dec.clock == 1.0                      # the sampler gives the clock back
    return out, dict(sf.LAST_THINNING_STATS)


def _ks(u):
    srt = np.sort(u)
    return np.abs(np.arange(1, len(srt) + 1) / len(srt) - (1 - np.exp(-srt))).max()


def test_sampler_matches_likelihood():
    """Arrivals drawn by Ogata thinning under the emitters' bound, scored by
    the likelihood code: the per-gap compensators are Exp(1), the drawn types
    follow p, no proposal sees a rate above its bound, and the stored arrivals
    balance: what the arrivals added, minus what the gaps released, is what
    the emitters hold at the end, so rate = reference rate / (1 - n_branch)
    less the arrivals still stored."""
    from volume_set_mtpp.evaluation import stylized_facts as sf
    assert sf.CLOSED_SAMPLER == "thinning"
    model = make_model(seed=13, kick=4.0)
    dec = model.decoder
    model.eval()
    n, T = 24, 40.0
    (marks, dts, cum), stats = _simulate(model, n, T, seed=3)
    assert stats["sampler"] == "ogata-thinning-emitter-bound"
    assert stats["max_rate_over_local_bound"] <= 1.0 + 1e-9
    assert 0.3 < stats["accept_rate"] <= 1.0
    us, n_ev, stored_end, got, want = [], 0, 0.0, 0.0, 0.0
    dec.reset_stats(); dec.collect_stats = True
    with torch.no_grad():
        for i in range(n):
            keep = cum[i] <= T
            m = torch.as_tensor(marks[i][keep]).double().unsqueeze(0)
            d = torch.as_tensor(dts[i][keep]).double().unsqueeze(0)
            right, left = states_of(model, m, d)
            us.append(dec.closed_gap_compensators(right[:, :-1], d)[0])
            p = torch.softmax(dec.mark_score(left), -1)[0]
            drawn = m[0].argmax(-1)
            got += float(torch.log(p.gather(-1, drawn.unsqueeze(-1))).sum())     # log p of the drawn type
            want += float((p * torch.log(p)).sum())                              # its expectation under p
            stored_end += float(dec.stored_arrivals(right[0, -1, -K:]))
            n_ev += int(keep.sum())
    dec.collect_stats = False
    u = torch.cat(us).numpy()
    assert n_ev > 20000, n_ev
    assert abs(u.mean() - 1.0) < 0.03, u.mean()
    assert _ks(u) < 0.02, _ks(u)
    assert abs(got - want) < 0.02 * abs(want), (got, want)       # drawn types follow p
    summ = dec.stats_summary()
    acc = dec._stats
    released = float(acc["field_comp"])
    added = float(acc["stored_click"]) + float(acc["stored_jump"])
    # exact up to rounding, except where an emitter passes the ray c = q x, on which N7 has no
    # finite value and is floored (STORED_FLOOR): a few such passages in 10^6 states move the sum
    assert abs(added - released - stored_end) < 1e-3 * max(abs(added), 1.0), (added, released, stored_end)
    rate = n_ev / (n * T)
    ref = dec.rate_bounds()[0]
    pred = (ref - stored_end / (n * T)) / (1.0 - summ["n_branch"])
    assert abs(pred - rate) / rate < 0.03, (pred, rate)
    assert summ["n_branch_click"] < 0.0 < summ["n_branch_jump"]       # the click takes stored arrivals out, the kicks put them in
    assert abs(stats["rate"] - rate) / rate < 1e-9
    assert summ["model"] == "mimic4" and len(summ["memories"]) == K and summ["typed_fraction"] == 1.0
    assert abs(stats["sim_n_branch"] - summ["n_branch"]) < 0.05


def test_clock_and_groups():
    """kappa is the clock of the emitters: rates and decay both run kappa times
    faster.  A stream drawn at kappa has Exp(1) compensators under the
    likelihood with that clock and not with clock 1; its rate is about kappa
    times the rate at clock 1 (the backbone, which reads the gaps as they
    are, is the only part that does not rescale).  Groups are blocks of rows."""
    from volume_set_mtpp.evaluation import stylized_facts as sf
    model = make_model(seed=14, kick=4.0)
    dec = model.decoder
    model.eval()
    th = random_angles(20, seed=3)
    u = torch.full((20,), 0.3, dtype=torch.float64)
    with torch.no_grad():
        r1, c1, f1 = dec.field_type_rates(th), dec.closed_gap_compensators(th, 1.6 * u), dec._decay_field(th, 1.6 * u)
        dec.clock = 1.6
        try:
            assert torch.allclose(dec.field_type_rates(th), 1.6 * r1, rtol=1e-9)
            assert torch.allclose(dec.closed_gap_compensators(th, u), c1, rtol=1e-9)
            assert ray_gap(dec._decay_field(th, u), f1) < 1e-12
        finally:
            dec.clock = 1.0
    n, T, kappa = 16, 40.0, 1.6
    (_, _, cum1), s1 = _simulate(model, n, T, seed=5, kappa=1.0)
    (m2, d2, cum2), s2 = _simulate(model, n, T, seed=5, kappa=kappa)
    assert s2["clock"] == kappa and abs(s2["rate"] / (kappa * s1["rate"]) - 1.0) < 0.1, (s1["rate"], s2["rate"])
    assert abs(s2["dark_rate"] / (kappa * s1["dark_rate"]) - 1.0) < 1e-9
    us = {}
    for clock in (kappa, 1.0):
        dec.clock = clock
        try:
            parts = []
            with torch.no_grad():
                for i in range(n):
                    keep = cum2[i] <= T
                    m = torch.as_tensor(m2[i][keep]).double().unsqueeze(0)
                    d = torch.as_tensor(d2[i][keep]).double().unsqueeze(0)
                    parts.append(dec.closed_gap_compensators(states_of(model, m, d)[0][:, :-1], d)[0])
            us[clock] = torch.cat(parts).numpy()
        finally:
            dec.clock = 1.0
    assert abs(us[kappa].mean() - 1.0) < 0.03 and _ks(us[kappa]) < 0.02, (us[kappa].mean(), _ks(us[kappa]))
    assert abs(us[1.0].mean() - 1.0) > 0.2
    (_, _, _), s3 = _simulate(model, 16, 20.0, seed=5, burn_in=10.0, groups=4)
    assert len(sf.LAST_THINNING_GROUP_STATS) == 4
    assert sum(g["arrivals"] for g in sf.LAST_THINNING_GROUP_STATS) == s3["arrivals"]


def test_streaming_evaluator_closed_form():
    """genuine_eval's streaming metrics on a stream drawn from the model: the
    closed-form path gives mean u = 1 and a small KS, and lanes agree with the
    one-lane walk."""
    from volume_set_mtpp.evaluation.genuine_eval import streaming_metrics, _ks_vs_exp1
    model = make_model(seed=15, kick=4.0, double=False)
    model.eval()
    (marks, dts, cum), _ = _simulate(model, 1, 300.0, seed=7)
    keep = cum[0] <= 300.0
    td = torch.as_tensor(dts[0][keep]).float()
    mk = torch.as_tensor(marks[0][keep]).float()

    class DS:
        time_deltas, marks, zones = td, mk, [(0, int(td.numel()))]
    a = streaming_metrics(model, DS, 1, torch.device("cpu"), 60.0, 64, chunk_events=256)
    assert a["n_ev"] == int(td.numel())
    assert abs(a["u"].mean() - 1.0) < 0.05, a["u"].mean()
    assert _ks_vs_exp1(a["u"]) < 0.03
    b = streaming_metrics(model, DS, 1, torch.device("cpu"), 60.0, 64, chunk_events=256, lanes=4)
    assert b["lanes"] > 1
    assert abs(a["time_nll_sum"] - b["time_nll_sum"]) < 1e-3 * abs(a["time_nll_sum"]) + 1e-2
    assert abs(a["nll_sum"] - b["nll_sum"]) < 1e-3 * abs(a["nll_sum"]) + 1e-2
    assert abs(a["dt_err_sum"] - b["dt_err_sum"]) < 1e-3 * a["dt_err_sum"] + 1e-3


def test_training_reduces_the_loss():
    """A few optimiser steps on a stream drawn from another setting of the
    model lower the loss on it, and the states stay finite."""
    teacher = make_model(seed=16, kick=5.0)
    teacher.eval()
    (marks, dts, cum), _ = _simulate(teacher, 4, 30.0, seed=9)
    n = int(min((cum[i] <= 30.0).sum() for i in range(4))) - 1
    n = min(n, 400)
    m = torch.as_tensor(marks[:, :n + 1]).double()
    d = torch.as_tensor(dts[:, :n + 1]).double()
    batch = {"input_times": d[:, :n], "input_marks": m[:, :n], "target_time": d[:, n], "target_marks": m[:, n]}
    model = make_model(seed=17)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    losses = []
    for step in range(40):
        loss, _ = model.compute_loss(batch, torch.device("cpu"))
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        opt.step()
        losses.append(float(loss))
    assert sum(losses[-5:]) / 5.0 < losses[0], (losses[0], losses[-5:])


def test_train_defaults_and_name():
    """train.py: --decoder-type mimic4 gives the closed-form compensator, every
    arrival, and the model name mimic4; the other names keep theirs."""
    from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults

    def parse(*argv):
        a = build_parser().parse_args(list(argv))
        filled = resolve_decoder_defaults(a)
        return a, filled
    a, filled = parse("--decoder-type", "mimic4")
    assert (a.decoder_type, a.model_name, a.compensator, a.count_untyped) == ("mimic4", "mimic4", "closed", True)
    assert "compensator" in filled and "count_untyped" in filled
    assert [float(v) for v in a.mimic4_memory_range.split(",")] == list(MEMORY_RANGE)
    assert (a.mimic4_branch_table, a.mimic4_branch_network, a.mimic4_memory_start) == (0.1, 0.3, 0.0)
    b, _ = parse("--decoder-type", "mimic3")
    assert (b.decoder_type, b.model_name) == ("mimic2", "mimic3")
    c, _ = parse("--decoder-type", "mimic2")
    assert (c.decoder_type, c.model_name, c.compensator) == ("mimic2", "mimic2", "closed")
    assert parse("--decoder-type", "ss2p2")[0].compensator == "endpoint"
    assert STORED_FLOOR > 0


TESTS = [test_init_scales, test_rules_are_those_of_homodyne_counting, test_closed_compensator,
         test_two_computations_match_loop_and_carry, test_long_window_is_stable, test_left_limits,
         test_loss_is_the_point_process_likelihood, test_gradients, test_local_bound_dominates_the_rate,
         test_sampler_matches_likelihood, test_clock_and_groups, test_streaming_evaluator_closed_form,
         test_training_reduces_the_loss, test_train_defaults_and_name]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(TESTS)} tests passed")
