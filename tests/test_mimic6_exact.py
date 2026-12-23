"""Checks for mimic6_exact (mimic6_exact_decoder.py): mimic6 as s emitters that
each keep their own state, where an arrival is the click of one of them.

One emitter against mimic6 at gain 1; every path of clicked emitters against
the operators of the emitters; the law of the drawn emitter; the gradient of
a drawn path against autograd through a plain loop; the quantities between
arrivals from the aggregates and the bound of the sampler; the sampler against
the likelihood; carried state, single precision, training, the evaluator.

Run:  PYTHONPATH=. python3 tests/test_mimic6_exact.py     (or pytest tests/test_mimic6_exact.py)
"""
from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mimic6 as t6                                             # noqa: E402  (its stream and operator helpers)

from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp   # noqa: E402
from volume_set_mtpp.models.ss2p2_decoder import SS2P2SetDecoder            # noqa: E402
from volume_set_mtpp.models.mimic6_decoder import RATE_FLOOR                # noqa: E402
from volume_set_mtpp.models.mimic6_exact_decoder import Mimic6ExactDecoder  # noqa: E402

K = t6.K
CPU = torch.device("cpu")
DECODER_TYPE = "mimic6_exact"        # tests/test_mimic6_v4.py runs the rule-independent checks with "mimic6_v4"
GAIN_SHIFT = 0.0                     # added to the log of a LEARNED gain (mimic6_v4), so that a stored emitter
                                     # carries a weight exp(GAIN_SHIFT) that is not 1; a decoder with a count ignores it


def make_exact(seed=0, rate=40.0, hidden=16, emitters=4, kick=1.0, single=False, double=True, **extra):
    torch.manual_seed(seed)
    cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=hidden,
               decoder_type=DECODER_TYPE, s2p2_layers=2, s2p2_scan=True, s2p2_readout="output",
               target_rate=rate, mark_head="categorical", quad_compensator=True, s2p2_consistent_query=True,
               count_untyped_arrivals=True, mimic6_type_rates=t6.type_rates(rate), mimic6_emitters=emitters,
               mimic6_ens_single=single, mimic6_ckpt=4)
    cfg.update(extra)
    model = create_volume_set_mtpp(K, cfg, CPU, use_volume=False)
    model = model.double() if double else model
    if kick != 1.0:
        with torch.no_grad():
            model.decoder.amp_raw.mul_(kick)
            model.decoder.bg_table.mul_(kick)
    if GAIN_SHIFT and getattr(model.decoder, "learn_gain", False):
        with torch.no_grad():
            model.decoder.log_gain.add_(GAIN_SHIFT)
        assert model.decoder.recount() == max(emitters, 1) or emitters == 0      # the shift must not move the count
    return model


def weight_of(dec, s):
    """The weight of one of s stored emitters, in the graph: s_gain / N for a learned gain
    (the per-emitter weight of the decoder, whatever the count s of this window), else 1."""
    if getattr(dec, "learn_gain", False):
        return torch.exp(dec.log_gain).double() / float(dec.emitters)
    return torch.ones((), dtype=torch.float64)


def batch_of(marks, dt):
    """A training batch: the last arrival of the stream is the target."""
    return {"input_marks": marks[:, :-1].float(), "input_times": dt[:, :-1].float(),
            "target_marks": marks[:, -1].float(), "target_time": dt[:, -1].float()}


def batch64(marks, dt):
    return {"input_marks": marks[:, :-1], "input_times": dt[:, :-1],
            "target_marks": marks[:, -1], "target_time": dt[:, -1]}


def random_carry(dec, B, s, seed=0, scale=0.5):
    """A carried row with every emitter in its own random state."""
    g = torch.Generator().manual_seed(seed)
    gg = torch.randn(B, s, generator=g, dtype=torch.float64)
    psi = torch.randn(B, s, dec.K, dec.M, generator=g, dtype=torch.float64) * scale
    C = dec._consts(torch.float64, CPU)
    flat = dec.ensemble_to_flat(gg, psi, C).double()
    init = dec.init_state.detach().reshape(1, -1).double().expand(B, -1)
    return torch.cat([init, flat], dim=1)


# --------------------------------------------------------------------------- one emitter = mimic6 at gain 1
@torch.no_grad()
def test_one_emitter_is_mimic6_at_gain_one():
    """With s = 1 the rates, the compensators and the loss are those of mimic6 with gain 1 and
    the same parameters (where its floors of g(u) and of the click factor do not act)."""
    ex = make_exact(seed=1, emitters=1, kick=3.0)
    m6 = t6.make_model(seed=1, kick=3.0)
    de, d6 = ex.decoder, m6.decoder
    sd = {k: v for k, v in ex.state_dict().items() if "n_emitters" not in k}
    missing = m6.load_state_dict(sd, strict=False)
    assert [k for k in missing.missing_keys] == ["decoder.log_gain"], missing
    d6.log_gain.zero_()
    marks, dt = t6.random_stream(3, 40, seed=2)
    out = de.window_terms(marks, dt)
    right, left = t6.states_of(m6, marks, dt)
    n = d6.n
    rates6 = d6.field_type_rates(left[..., -n:].double())
    comp6 = d6.closed_gap_compensators(right[:, :-1], dt)
    assert torch.allclose(out.rates, rates6, rtol=1e-8, atol=1e-12)
    assert torch.allclose(out.comp, comp6, rtol=1e-8, atol=1e-12)
    assert int(out.labels.max()) == 0
    l_ex, _ = ex.compute_loss(batch64(marks, dt), CPU)
    l_6, _ = m6.compute_loss(batch64(marks, dt), CPU)
    assert abs(float(l_ex) - float(l_6)) < 1e-5 * abs(float(l_6)), (float(l_ex), float(l_6))


# --------------------------------------------------------------------------- the gradient of a drawn path
def path_loop(model, marks, dt, labels, s, tmark=None, tdt=None):
    """Minus log w of the path `labels` by a plain loop with every dependence in the graph:
    the rules X1-X5 written from the docstring, every emitter with a state (g, psi) of any
    norm that is scaled by its norm (a number) after every arrival."""
    dec = model.decoder
    B, N = dt.shape
    M = dec.M
    om = dec.omega
    sg = torch.sqrt(2.0 * om)
    S = dec.overlap
    b = dec.reference_amplitudes()
    Bsum = (b * b).sum()
    A, Cb = dec.amplitudes().double(), dec.network_table().double()
    _, left_b = SS2P2SetDecoder.get_states_and_event_left_states(dec, marks, torch.cumsum(dt, 1))
    sizes = dec._kick_sizes(left_b).double()
    typed, types = marks.sum(-1) > 0, marks.argmax(-1)
    g = torch.ones(B, s, dtype=torch.float64)
    psi = torch.zeros(B, s, K, M, dtype=torch.float64)
    ar = torch.arange(B)
    nll = torch.zeros(B, dtype=torch.float64)
    wl = weight_of(dec, s)                                  # V0 of mimic6_v4 (1 for mimic6_exact)

    def quiet(g, psi, u):
        d = torch.exp(-u.view(B, 1, 1, 1) * om)
        n0 = g * g + torch.einsum("bscm,mn,bscn->bs", psi, S, psi)
        g = g - (b.view(1, 1, K, 1) * (2.0 / sg) * (1.0 - d) * psi).sum(dim=(2, 3))
        psi = psi * d
        amp = (psi * sg).sum(-1)
        E = torch.einsum("bscm,mn,bscn->bs", psi, S, psi)
        n2 = g * g + E
        r = ((amp + b * g.unsqueeze(-1)) ** 2 + b * b * E.unsqueeze(-1)) / n2.unsqueeze(-1) + RATE_FLOOR
        comp = wl * (Bsum * u.view(B, 1) - torch.log(n2 / n0)).sum(1)
        return g, psi, amp, r, comp

    for i in range(N):
        g, psi, amp, r, comp = quiet(g, psi, dt[:, i])
        R = wl * r.sum(1)
        lam = R.sum(-1)
        e, ty, j = types[:, i], typed[:, i], labels[:, i]
        tyf = ty.double()
        nll = nll + comp - torch.log(lam) - tyf * (torch.log(R[ar, e]) - torch.log(lam))
        p = (R / lam.unsqueeze(-1)).detach()
        gj = amp[ar, j, e] + b[e] * g[ar, j]                                    # X4: (L_e + beta_e) Psi_j
        g = g.index_put((ar, j), torch.where(ty, gj, g[ar, j]))
        psi = psi.index_put((ar, j), torch.where(ty.view(B, 1, 1), b[e].view(B, 1, 1) * psi[ar, j], psi[ar, j]))
        k = ((A[e] - p @ A) + (Cb[e] - p @ Cb) * sizes[:, i]) * tyf.unsqueeze(-1)
        if getattr(dec, "pulse", False):                                        # V5 of mimic6_v4, from its angle
            kk = k.reshape(B, K, M)
            kS = kk @ S
            k2 = (kk * kS).sum(dim=(1, 2))
            on = k2 > 0
            kap = torch.sqrt(torch.where(on, k2, torch.ones_like(k2))).unsqueeze(1)
            th = torch.atan(kap)
            al = torch.einsum("bscm,bcm->bs", psi, kS) / kap                    # amplitude along the unit direction
            g_rot = g * torch.cos(th) - al * torch.sin(th)
            al_rot = al * torch.cos(th) + g * torch.sin(th)
            psi_rot = psi + ((al_rot - al) / kap).view(B, s, 1, 1) * kk.unsqueeze(1)
            g = torch.where(on.unsqueeze(1), g_rot, g)
            psi = torch.where(on.view(B, 1, 1, 1), psi_rot, psi)
        else:
            psi = psi + g.view(B, s, 1, 1) * k.reshape(B, 1, K, M)              # X5
        nrm = torch.sqrt(g * g + torch.einsum("bscm,mn,bscn->bs", psi, S, psi)).detach()
        g, psi = g / nrm, psi / nrm.view(B, s, 1, 1)
    if tmark is not None:
        g, psi, amp, r, comp = quiet(g, psi, tdt)
        R = wl * r.sum(1)
        lam = R.sum(-1)
        tyf = (tmark.sum(-1) > 0).double()
        nll = nll + comp - torch.log(lam) - tyf * (torch.log(R[ar, tmark.argmax(-1)]) - torch.log(lam))
    return nll


def test_gradient_is_that_of_the_drawn_path():
    """compute_loss returns -log w of the path it drew, and its gradient with respect to every
    parameter is the gradient of that path's -log w (autograd through the plain loop), with
    the states saved and rebuilt in chunks and with several lane groups."""
    for s, ckpt, lanes in ((1, 4, 3), (3, 4, 3), (5, 3, 1), (4, 64, 2)):
        model = make_exact(seed=4, emitters=s, kick=3.0, mimic6_memories=[1e-3, 0.05, 2.0], mimic6_ckpt=ckpt)
        dec = model.decoder
        if lanes == 1:
            dec.state_bytes = 1.0                              # one lane per group
        marks, dt = t6.random_stream(3, 14, seed=7)
        model.zero_grad()
        loss, _ = model.compute_loss(batch64(marks, dt), CPU)
        loss.backward()
        got = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        labels = dec._last_labels
        model.zero_grad()
        ref = path_loop(model, marks[:, :-1], dt[:, :-1], labels, s, marks[:, -1], dt[:, -1]).mean()
        assert abs(float(ref) - float(loss)) < 1e-8 * max(1.0, abs(float(ref))), (s, float(ref), float(loss))
        ref.backward()
        n_checked = 0
        for name, p in model.named_parameters():
            if p.grad is None:
                assert name not in got or float(got[name].abs().max()) == 0.0, name
                continue
            scale = float(p.grad.abs().max())
            if scale == 0.0:
                continue
            assert name in got, name
            err = float((got[name] - p.grad).abs().max())
            assert err < 1e-6 * scale + 1e-12, (s, ckpt, name, err, scale)
            n_checked += 1
        assert n_checked >= 6, n_checked
        for name in ("decoder.ref_raw", "decoder.amp_raw", "decoder.bg_table", "decoder.kick.weight"):
            assert float(got[name].abs().max()) > 0.0, name


# --------------------------------------------------------------------------- every path against the operators
def _path_setup(s, Kc, N, seed):
    """A decoder whose kicks pump the first Kc colours only, a record of N arrivals of those
    types, and a carried row with every emitter in its own state on those colours."""
    model = make_exact(seed=seed, emitters=s, kick=4.0, mimic6_memories=[1e-3, 0.05, 2.0])
    dec = model.decoder
    with torch.no_grad():
        dec.amp_raw[:, Kc:] = 0.0
        dec.bg_table[:, Kc:] = 0.0
    g = torch.Generator().manual_seed(seed + 1)
    types = torch.randint(0, Kc, (1, N), generator=g)
    marks = F.one_hot(types, K).double()
    dt = torch.round(10.0 ** (2.0 + 3.5 * torch.rand(1, N, generator=g, dtype=torch.float64))) * 1e-6
    g0 = 0.5 + torch.rand(1, s, generator=g, dtype=torch.float64)
    psi0 = torch.zeros(1, s, K, dec.M, dtype=torch.float64)
    psi0[:, :, :Kc] = torch.randn(1, s, Kc, dec.M, generator=g, dtype=torch.float64) * 0.4
    C = dec._consts(torch.float64, CPU)
    flat = dec.ensemble_to_flat(g0, psi0, C).double()
    carry = torch.cat([dec.init_state.detach().reshape(1, -1).double(), flat], dim=1)
    g0n, psi0n = dec.ensemble_from_flat(flat)                # what the decoder starts from (float32 rounding)
    return model, marks, dt, types, carry, g0n, psi0n


@torch.no_grad()
def _path_density_by_operators(dec, Kc, marks, dt, types, g0, psi0, path):
    """Joint density of the record and of the path of clicked emitters, from the operators of
    every emitter: exp(G u) between arrivals, (L_e + beta_e) on the emitter that clicked, the
    kick on every emitter (followed by a scaling to unit norm, which is no measurement)."""
    from scipy.linalg import expm
    op = t6._operators(dec, colours=Kc)
    s, N, M = g0.shape[1], dt.shape[1], dec.M
    Gm = (-1j * (op.H - 0.5j * sum(c.T @ c for c in op.C))).real
    beta = dec.reference_amplitudes().numpy()
    B_all, B_c = float((beta ** 2).sum()), float((beta[:Kc] ** 2).sum())
    A, Cb = dec.amplitudes().double().numpy(), dec.network_table().double().numpy()
    _, left_b = SS2P2SetDecoder.get_states_and_event_left_states(dec, marks, torch.cumsum(dt, 1))
    sizes = dec._kick_sizes(left_b).double().numpy()[0]
    Psi = [op.to_phys(float(g0[0, i]), psi0[0, i, :Kc].double().numpy()) for i in range(s)]
    Psi = [v / np.linalg.norm(v) for v in Psi]
    wt = float(dec.weight())                                 # 1, or s_gain / N for a learned gain
    log_dens = 0.0
    for n in range(N):
        u, e, j = float(dt[0, n]), int(types[0, n]), int(path[n])
        P = expm(Gm * u)
        new = [P @ v for v in Psi]
        log_dens += wt * (sum(math.log((a @ a) / (v @ v)) for a, v in zip(new, Psi)) - s * (B_all - B_c) * u)
        Psi = [v / np.linalg.norm(v) for v in new]
        r = np.array([[np.linalg.norm(c @ v) ** 2 for c in op.C] for v in Psi]) + RATE_FLOOR      # [s, Kc]
        R = np.concatenate([r.sum(0), s * (beta[Kc:] ** 2 + RATE_FLOOR)])
        p = R / R.sum()
        log_dens += math.log(wt * r[j, e])
        Psi[j] = op.C[e] @ Psi[j]
        Psi[j] = Psi[j] / np.linalg.norm(Psi[j])
        k = ((A[e] - p @ A) + (Cb[e] - p @ Cb) * sizes[n]).reshape(K, M)
        assert np.abs(k[Kc:]).max() == 0.0
        kp = op.to_phys(0.0, k[:Kc])
        if getattr(dec, "pulse", False):                     # V5 of mimic6_v4: the unitary of a drive along k
            kap = float(np.linalg.norm(kp))
            if kap > 0.0:
                Gf = np.zeros((len(kp), len(kp)))
                Gf[:, 0] = kp / kap
                Gf[0, :] = -kp / kap
                U = expm(math.atan(kap) * Gf)
                assert np.abs(U.T @ U - np.eye(len(kp))).max() < 1e-12
                Psi = [U @ v for v in Psi]
        else:
            Psi = [v + v[0] * kp for v in Psi]
        Psi = [v / np.linalg.norm(v) for v in Psi]
    return log_dens


@torch.no_grad()
def test_every_path_is_the_textbook_density():
    """For every path of clicked emitters, exp(log w + log q) of the decoder is the joint
    density of the record and the path from the operators of the emitters (the no-click
    evolution of each, the click operator on one, kicks on all).  The laws q of the paths sum
    to one, and the sum of the joint densities, the likelihood of the pooled record, is the
    mean of w under q."""
    for s, Kc, N in ((2, 3, 5), (3, 2, 4)):
        model, marks, dt, types, carry, g0, psi0 = _path_setup(s, Kc, N, seed=11 + s)
        dec = model.decoder
        tot_q, tot_joint, ws, qs = 0.0, 0.0, [], []
        for path in itertools.product(range(s), repeat=N):
            lab = torch.tensor([path])
            out = dec.window_terms(marks, dt, carry, labels=lab)
            lw, lq = -float(out.nll), float(out.logq)
            ref = _path_density_by_operators(dec, Kc, marks, dt, types, g0, psi0, path)
            assert abs((lw + lq) - ref) < 2e-6 * max(1.0, abs(ref)), (s, path, lw + lq, ref)
            tot_q += math.exp(lq)
            tot_joint += math.exp(ref)
            ws.append(lw); qs.append(lq)
        assert abs(tot_q - 1.0) < 1e-9, tot_q
        mean_w = sum(math.exp(a + b) for a, b in zip(ws, qs))
        assert abs(mean_w - tot_joint) < 1e-5 * tot_joint
        # one path is a lower bound in expectation: E_q[log w] <= log E_q[w]
        assert sum(math.exp(b) * a for a, b in zip(ws, qs)) <= math.log(mean_w) + 1e-12


@torch.no_grad()
def test_the_drawn_emitter_follows_its_law():
    """The emitter the decoder draws at an arrival has the law r_e(i) / rate_e."""
    s, lanes = 5, 20000
    model = make_exact(seed=3, emitters=s, kick=4.0, mimic6_memories=[1e-3, 0.05, 2.0])
    dec = model.decoder
    row = random_carry(dec, 1, s, seed=5, scale=0.6)
    marks = F.one_hot(torch.tensor([[7]]), K).double()
    dt = torch.tensor([[3e-3]], dtype=torch.float64)
    q = torch.tensor([math.exp(float(dec.window_terms(marks, dt, row, labels=torch.tensor([[j]])).logq))
                      for j in range(s)])
    assert abs(float(q.sum()) - 1.0) < 1e-9
    assert float(q.max() / q.min()) > 1.5                      # a law worth testing
    torch.manual_seed(0)
    out = dec.window_terms(marks.expand(lanes, -1, -1), dt.expand(lanes, -1), row.expand(lanes, -1))
    freq = torch.bincount(out.labels[:, 0], minlength=s).double() / lanes
    sd = torch.sqrt(q * (1 - q) / lanes)
    assert float(((freq - q).abs() / sd).max()) < 4.5, (freq, q)


@torch.no_grad()
def test_carried_state_and_cold_start():
    """Two windows with the carried row between them give the rates of one window; a cold row
    is the start without old states; rows after the last valid one do not move the ensemble."""
    model = make_exact(seed=6, emitters=4, kick=3.0)
    dec = model.decoder
    marks, dt = t6.random_stream(2, 30, seed=9)
    torch.manual_seed(1)
    whole = dec.window_terms(marks, dt)
    lab = whole.labels
    a = dec.window_terms(marks[:, :13], dt[:, :13], labels=lab[:, :13])
    b = dec.window_terms(marks[:, 13:], dt[:, 13:], a.carry, labels=lab[:, 13:])
    assert torch.allclose(a.rates, whole.rates[:, :13], rtol=1e-10)
    assert torch.allclose(b.rates, whole.rates[:, 13:], rtol=2e-4, atol=1e-9)          # float32 carry
    assert torch.allclose(b.comp, whole.comp[:, 13:], rtol=2e-4, atol=1e-9)
    assert torch.allclose(b.carry, whole.carry, rtol=1e-3, atol=1e-5)
    cold = dec.window_terms(marks, dt, dec.cold_carry(2, CPU), labels=lab)
    assert torch.allclose(cold.rates, whole.rates, rtol=1e-6)
    assert whole.carry.shape[1] == (2 * dec.num_layers - 1) * dec.recurrent_hidden_size + dec.carry_extra_dim
    # padding: empty rows with gap 0 after the valid ones
    pm = torch.cat([marks[:, :13], torch.zeros(2, 5, K, dtype=torch.float64)], dim=1)
    pd = torch.cat([dt[:, :13], torch.zeros(2, 5, dtype=torch.float64)], dim=1)
    valid = torch.cat([torch.ones(2, 13, dtype=torch.bool), torch.zeros(2, 5, dtype=torch.bool)], dim=1)
    padded = dec.window_terms(pm, pd, labels=torch.cat([lab[:, :13], lab[:, :5]], dim=1), valid=valid)
    assert torch.allclose(padded.carry, a.carry, rtol=1e-5, atol=1e-6)
    # another number of emitters at a cold start
    more = dec.window_terms(marks, dt, emitters=9)
    assert more.emitters == 9 and more.carry.shape[1] == a.carry.shape[1] + 5 * (1 + dec.n)


@torch.no_grad()
def test_single_precision_agrees():
    """psi in float32 (the default of a run) against float64, same path of clicked emitters,
    with gaps from a microsecond to a second."""
    md = make_exact(seed=8, emitters=6, kick=3.0, single=False)
    ms = make_exact(seed=8, emitters=6, kick=3.0, single=True)
    marks, dt = t6.random_stream(2, 60, seed=12)
    torch.manual_seed(2)
    d = md.decoder.window_terms(marks, dt)
    sgl = ms.decoder.window_terms(marks, dt, labels=d.labels)
    assert ms.decoder._ens_dtype(CPU) == torch.float32 and md.decoder._ens_dtype(CPU) == torch.float64
    assert torch.allclose(sgl.rates, d.rates, rtol=2e-4, atol=1e-10)
    assert float((sgl.comp - d.comp).abs().max()) < 1e-5 * float(d.comp.abs().max()) + 1e-9
    assert float((sgl.nll - d.nll).abs().max()) < 1e-4


# --------------------------------------------------------------------------- between arrivals
@torch.no_grad()
def test_aggregates_give_rate_compensator_and_bound():
    """From G, beta^T psi and g alone: the pooled rate and the compensator at any elapsed
    time equal those of the states; the bound over a window dominates the rate inside it and
    tends to the rate as the window shrinks; thinning_window respects its proposal budget."""
    model = make_exact(seed=9, emitters=7, kick=3.0)
    dec = model.decoder
    C = dec._consts(torch.float64, CPU)
    gen = torch.Generator().manual_seed(4)
    b, s = 4, 7
    for scale in (0.02, 0.5, 5.0):
        g = torch.randn(b, s, generator=gen, dtype=torch.float64)
        psi = torch.randn(b, s, K, dec.M, generator=gen, dtype=torch.float64) * scale \
            * 10.0 ** (-2.0 * torch.rand(b, s, 1, dec.M, generator=gen, dtype=torch.float64))
        ag = dec.aggregates(g, psi, C)
        t = 10.0 ** torch.linspace(-7, 1.5, 40, dtype=torch.float64).unsqueeze(0).expand(b, -1)
        lam = dec.total_rate(ag, t, C)
        comp = dec.compensator_at(ag, t, C)
        for i in range(0, 40, 3):
            L = dec.left_at(g, psi, t[:, i], C)
            assert torch.allclose(lam[:, i], C.w * L.r.sum(dim=(1, 2)), rtol=1e-8), (scale, i)
            assert torch.allclose(comp[:, i], C.w * (L.comp.sum(dim=1) + s * C.B * t[:, i]), rtol=1e-8, atol=1e-13), (scale, i)
        t0 = torch.tensor([0.0, 1e-5, 2e-3, 0.3], dtype=torch.float64)
        hs = 10.0 ** torch.linspace(-7, 1, 9, dtype=torch.float64).unsqueeze(0).expand(b, -1)
        bd = dec.rate_bound(ag, t0, hs, C)
        for jj in range(hs.shape[1]):
            inside = t0.unsqueeze(1) + hs[:, jj:jj + 1] * torch.linspace(0, 1, 400, dtype=torch.float64).unsqueeze(0)
            top = dec.total_rate(ag, inside, C).max(dim=1).values
            assert bool((bd[:, jj] >= top * (1 - 1e-12)).all()), (scale, jj, bd[:, jj], top)
        tiny = dec.rate_bound(ag, t0, torch.full((b, 1), 1e-12, dtype=torch.float64), C).squeeze(1)
        assert torch.allclose(tiny, dec.total_rate(ag, t0.unsqueeze(1), C).squeeze(1), rtol=1e-5)
        h, m_b = dec.thinning_window(ag, t0, C)
        assert bool((h * m_b <= 4.0 * (1 + 1e-9)).all()) and bool((h > 0).all())


# --------------------------------------------------------------------------- the sampler
def _simulate(model, n, T, seed, burn_in=0.0, kappa=1.0, groups=1, labels_out=None):
    from volume_set_mtpp.evaluation import stylized_facts as sf
    dec = model.decoder
    model._sim_rate_k = kappa
    try:
        if labels_out is None:                                 # through the entry point of the pipeline
            out = sf.simulate_stream_thinning_exact(model, None, CPU, 0, n, seed=seed, duration=T,
                                                    init_packed=dec.cold_carry(n, CPU), burn_in=burn_in, groups=groups)
        else:
            out = sf.simulate_stream_mimic6_exact(model, None, CPU, n, seed, T, init_packed=dec.cold_carry(n, CPU),
                                                  burn_in=burn_in, groups=groups, labels_out=labels_out)
    finally:
        model._sim_rate_k = 1.0
    return out, dict(sf.LAST_THINNING_STATS)


def _paths(labels_out, n):
    """Per sequence: the clicked emitters, the types and the gaps of every arrival, in order."""
    lab = [[] for _ in range(n)]
    typ = [[] for _ in range(n)]
    gap = [[] for _ in range(n)]
    for rows, j, e, u in labels_out:
        for r, jj, ee, uu in zip(rows.tolist(), j.tolist(), e.tolist(), u.tolist()):
            lab[r].append(jj); typ[r].append(ee); gap[r].append(uu)
    return lab, typ, gap


def test_sampler_matches_likelihood():
    """Arrivals drawn by the sampler, scored by the likelihood code along the path of emitters
    that clicked: the per-gap compensators are Exp(1), the drawn types follow p, no proposal
    sees a rate above its bound, and the stored arrivals of the sampler agree with those of the
    scoring.  Scored along freshly drawn paths the compensators stay close to Exp(1)."""
    model = make_exact(seed=13, emitters=12, kick=2.5)
    dec = model.decoder
    model.eval()
    n, T = 8, 12.0
    lo = []
    (marks, dts, cum), stats = _simulate(model, n, T, seed=3, labels_out=lo)
    assert stats["sampler"] == "ogata-thinning-window-bound" and stats["model"] == DECODER_TYPE
    assert stats["emitters"] == 12 and stats["max_rate_over_local_bound"] <= 1.0 + 1e-9
    assert 0.03 < stats["accept_rate"] <= 1.0, stats["accept_rate"]
    lab, typ, gap = _paths(lo, n)
    us, us_fresh, got, want, n_ev = [], [], 0.0, 0.0, 0
    dec.stats_every = 1                                        # every arrival, to compare with the sampler's own sum
    dec.reset_stats(); dec.collect_stats = True
    with torch.no_grad():
        for i in range(n):
            N = len(lab[i])
            m = F.one_hot(torch.tensor(typ[i]), K).double().unsqueeze(0)
            d = torch.tensor(gap[i], dtype=torch.float64).unsqueeze(0)
            keep = int((cum[i] <= T).sum())
            assert np.allclose(np.cumsum(gap[i])[:keep], cum[i][:keep], rtol=1e-9)      # the record the sampler returned
            out = dec.window_terms(m, d, labels=torch.tensor([lab[i]]))
            us.append(out.comp[0])
            p = out.rates[0] / out.rates[0].sum(-1, keepdim=True)
            got += float(torch.log(p.gather(-1, torch.tensor(typ[i]).unsqueeze(-1))).sum())
            want += float((p * torch.log(p)).sum())
            n_ev += N
            dec.collect_stats = False
            us_fresh.append(dec.window_terms(m, d).comp[0])
            dec.collect_stats = True
    dec.collect_stats = False
    u = torch.cat(us).numpy()
    assert n_ev > 2500, n_ev
    assert abs(u.mean() - 1.0) < 0.05, u.mean()
    assert t6._ks(u) < 0.03, t6._ks(u)
    assert abs(got - want) < 0.03 * abs(want), (got, want)
    uf = torch.cat(us_fresh).numpy()
    assert abs(uf.mean() - 1.0) < 0.08 and t6._ks(uf) < 0.06, (uf.mean(), t6._ks(uf))
    summ = dec.stats_summary()
    assert summ["model"] == DECODER_TYPE and summ["emitters"] == 12 and summ["typed_fraction"] == 1.0
    assert len(summ["memory_energy"]) == dec.M and 0.0 < summ["participation"] <= 1.0
    assert 0.0 <= summ["clicked_after"] <= 1.0 and 0.0 <= summ["excitation"] <= 1.0
    assert abs(stats["sim_n_branch"] - summ["n_branch"]) < 0.02, (stats["sim_n_branch"], summ["n_branch"])


def test_kappa_is_the_number_of_emitters():
    """A rollout at kappa runs round(kappa s) emitters: scored along its path with that many
    emitters the compensators are Exp(1), and with the trained count they are not.  Groups are
    blocks of rows, and the pipeline's entry point reaches this sampler."""
    from volume_set_mtpp.evaluation import stylized_facts as sf
    model = make_exact(seed=14, emitters=8, kick=2.5)
    dec = model.decoder
    model.eval()
    n, T, kappa = 6, 10.0, 1.5
    lo = []
    (_, _, cum), st = _simulate(model, n, T, seed=5, kappa=kappa, labels_out=lo)
    assert st["kappa"] == kappa and st["emitters"] == 12 and st["emitters_trained"] == 8
    assert abs(st["dark_rate"] / (kappa * dec.rate_bounds()[0]) - 1.0) < 1e-9
    lab, typ, gap = _paths(lo, n)
    u12 = []
    with torch.no_grad():
        for i in range(n):
            m = F.one_hot(torch.tensor(typ[i]), K).double().unsqueeze(0)
            d = torch.tensor(gap[i], dtype=torch.float64).unsqueeze(0)
            u12.append(dec.window_terms(m, d, emitters=12, labels=torch.tensor([lab[i]])).comp[0])
            assert int(max(lab[i])) >= 8                       # emitters beyond the trained count clicked
    u12 = torch.cat(u12).numpy()
    assert abs(u12.mean() - 1.0) < 0.06 and t6._ks(u12) < 0.04, (u12.mean(), t6._ks(u12))
    (_, _, _), s3 = _simulate(model, 8, 6.0, seed=5, burn_in=3.0, groups=4)
    assert s3["model"] == DECODER_TYPE and len(sf.LAST_THINNING_GROUP_STATS) == 4
    assert sum(g["arrivals"] for g in sf.LAST_THINNING_GROUP_STATS) == s3["arrivals"]
    # fewer emitters than trained, from a warm state
    marks, dt = t6.random_stream(4, 20, seed=3)
    warm = dec.window_terms(marks, dt).carry
    model._sim_rate_k = 0.5
    try:
        sf.simulate_stream_thinning_exact(model, None, CPU, 0, 4, seed=1, duration=2.0, init_packed=warm)
    finally:
        model._sim_rate_k = 1.0
    assert sf.LAST_THINNING_STATS["emitters"] == 4


# --------------------------------------------------------------------------- the pipeline around it
def test_streaming_evaluator_and_warm_start():
    """genuine_eval's streaming metrics on a stream drawn from the model: every arrival is
    scored once, the sums are those of window_terms chunk by chunk, mean u is near 1; the
    warm start of the rollouts carries the whole ensemble."""
    from volume_set_mtpp.evaluation.genuine_eval import streaming_metrics, _ks_vs_exp1
    from volume_set_mtpp.evaluation import stylized_facts as sf
    model = make_exact(seed=15, emitters=10, kick=2.5, double=False, single=True, mimic6_time_quantum=0.0)
    dec = model.decoder
    model.eval()
    (marks, dts, cum), _ = _simulate(model, 1, 40.0, seed=7)
    keep = cum[0] <= 40.0
    td = torch.as_tensor(dts[0][keep]).float()
    mk = torch.as_tensor(marks[0][keep]).float()

    class DS:
        time_deltas, marks, zones = td, mk, [(0, int(td.numel()))]
    a = streaming_metrics(model, DS, 1, CPU, 60.0, 64, chunk_events=128, lanes=4)
    assert a["n_ev"] == int(td.numel()) and a["lanes"] == dec.eval_paths and a["paths"] == dec.eval_paths
    assert abs(a["u"].mean() - 1.0) < 0.1, a["u"].mean()
    assert _ks_vs_exp1(a["u"]) < 0.08
    assert 0.0 < a["dt_err_sum"] / a["n_ev"] < 10.0
    # E[gap] against a fine quadrature of the survival curve of the first arrival's gap
    with torch.no_grad():
        C = dec._consts(torch.float64, CPU)
        g, psi = dec.cold_ensemble(1, 10, CPU)
        ag = dec.aggregates(g, psi, C)
        tt = torch.linspace(0.0, 3.0, 300001, dtype=torch.float64).unsqueeze(0)
        fine = float(torch.trapezoid(torch.exp(-dec.compensator_at(ag, tt, C)), tt))
        grid = torch.logspace(-7, math.log10(60.0), 96, dtype=torch.float64)
        mine = float(dec.window_terms(mk[:1].unsqueeze(0).double(), td[:1].unsqueeze(0).double(), grid=grid).e_dt[0, 0])
        assert abs(mine - fine) < 2e-2 * fine, (mine, fine)      # the 96-point log grid of the evaluator: about 1%

    class Win:
        sequence_length, stride = 32, 32
        starts = torch.arange(0, 8 * 32, 32)

        def __getitem__(self, i):
            return {"input_marks": mk[i * 32:(i + 1) * 32], "input_times": td[i * 32:(i + 1) * 32]}
    warm, used = sf.warm_carry_from_stream(dec, Win(), 3, 2, CPU)
    assert used == 2 and warm.shape == (3, (2 * dec.num_layers - 1) * dec.recurrent_hidden_size + dec.carry_extra_dim)
    assert float(warm[:, -dec.carry_extra_dim:].abs().max()) > 0.0


def test_training_reduces_the_loss():
    """A few optimiser steps on a stream drawn from another setting of the model lower the
    loss on it (a fresh path of emitters at every step), with carried state between two
    windows as in the TBPTT loop, and the diagnostics are collected by a pass without
    gradients."""
    teacher = make_exact(seed=16, emitters=8, kick=3.0)
    teacher.eval()
    (marks, dts, cum), _ = _simulate(teacher, 3, 12.0, seed=9)
    n = min(int(min((cum[i] <= 12.0).sum() for i in range(3))) - 1, 160)
    m = torch.as_tensor(marks[:, :n + 1]).double()
    d = torch.as_tensor(dts[:, :n + 1]).double()
    half = n // 2
    b1 = {"input_times": d[:, :half], "input_marks": m[:, :half], "target_time": d[:, half], "target_marks": m[:, half]}
    b2 = {"input_times": d[:, half:n], "input_marks": m[:, half:n], "target_time": d[:, n], "target_marks": m[:, n]}
    model = make_exact(seed=17, emitters=8)
    dec = model.decoder
    assert any("log_gain" in k for k, _ in model.named_parameters()) == bool(dec.learn_gain)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    L, H = dec.num_layers, dec.recurrent_hidden_size
    losses = []
    for step in range(24):
        total = 0.0
        old = dec.cold_carry(3, CPU).double()
        for b in (b1, b2):
            loss, metrics = model.compute_loss(b, CPU, old_states=old)
            assert torch.isfinite(loss) and metrics["emitters"] == dec.emitters
            assert dec.emitters == 8 or dec.learn_gain
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            assert torch.isfinite(gn)
            opt.step()
            packed = model._last_final_state
            E = dec.carry_extra_dim                                                     # as train_epoch_tbptt does
            old = torch.cat([packed[:, :L * H], packed[:, -E:]], dim=1).double()
            total += float(loss)
        losses.append(total)
    assert sum(losses[-4:]) / 4.0 < losses[0], (losses[0], losses[-4:])
    model.eval()
    dec.reset_stats(); dec.collect_stats = True
    with torch.no_grad():
        model.compute_loss(b1, CPU)
    dec.collect_stats = False
    summ = dec.stats_summary()
    assert summ["model"] == DECODER_TYPE and math.isfinite(summ["n_branch"]) and summ["click_interval_s"] > 0
    spread = dec.label_spread(b1["input_marks"], b1["input_times"], draws=6)
    assert spread["std_over_paths_per_window"] >= 0.0 and spread["jensen_gap_per_arrival"] >= -1e-12


def test_train_loops_carry_the_ensemble():
    """train.py's own loops with this decoder: the TBPTT epoch carries the row [backbone | every
    emitter] between batches and restarts the lanes flagged in reset_mask from the ground
    state; the stateful validation walks lanes with their carried rows and prints the
    diagnostics line the report reads."""
    import contextlib
    import io
    import json
    from volume_set_mtpp.training.train import train_epoch_tbptt, evaluate_stateful
    model = make_exact(seed=21, emitters=6, kick=2.0, double=False, single=True)
    dec = model.decoder
    marks, dt = t6.random_stream(3, 3 * 20 + 1, seed=4)
    marks, dt = marks.float(), dt.float()

    def window(i, lanes=slice(None)):
        a = i * 20
        return {"input_marks": marks[lanes, a:a + 20], "input_times": dt[lanes, a:a + 20],
                "target_marks": marks[lanes, a + 20], "target_time": dt[lanes, a + 20]}

    class Train(list):
        pass
    loader = Train()
    for i in range(3):
        b = window(i)
        b["reset_mask"] = torch.tensor([i == 0, i == 0, i != 1])          # lane 2 restarts in the third batch
        loader.append(b)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with contextlib.redirect_stderr(io.StringIO()):
        loss = train_epoch_tbptt(model, loader, opt, CPU, 0)
    assert math.isfinite(loss)
    D = (2 * dec.num_layers - 1) * dec.recurrent_hidden_size + dec.carry_extra_dim
    assert model._last_final_state.shape == (3, D) and model._last_final_state.dtype == torch.float32

    class Stream(list):
        lanes = [0, 1]
    stream = Stream()
    for i in range(3):
        b = window(i, slice(0, 2))
        b["lane_ids"] = torch.tensor([0, 1])
        b["reset_mask"] = torch.tensor([i == 0, i == 0])
        stream.append(b)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        torch.manual_seed(5)
        val = evaluate_stateful(model, stream, CPU, 0, tag="Val")
    line = [l for l in out.getvalue().splitlines() if l.startswith("CHANNEL[Val epoch 0] ")]
    assert len(line) == 1 and math.isfinite(val)
    summ = json.loads(line[0][len("CHANNEL[Val epoch 0] "):])
    assert summ["model"] == DECODER_TYPE and summ["emitters"] == 6 and abs(summ["typed_fraction"] - 0.95) < 0.1
    # the same walk by hand: three windows with the carried row between them
    torch.manual_seed(5)
    model.eval()
    total, old = 0.0, None
    with torch.no_grad():
        for i in range(3):
            l, _ = model.compute_loss(window(i, slice(0, 2)), CPU, old_states=old)
            total += float(l)
            pk = model._last_final_state
            old = torch.cat([pk[:, :dec.num_layers * dec.recurrent_hidden_size], pk[:, -dec.carry_extra_dim:]], dim=1)
    assert abs(total / 3 - val) < 1e-9 * abs(val), (total / 3, val)


def test_train_defaults_and_name():
    """train.py: --decoder-type mimic6_exact gives the closed-form compensator, every arrival
    and the model name mimic6_exact; it refuses the option that removes the click; the count of
    emitters defaults to the starting gain of mimic6, rounded, with the same starting rates."""
    from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults
    a = build_parser().parse_args(["--decoder-type", "mimic6_exact"])
    filled = resolve_decoder_defaults(a)
    assert (a.decoder_type, a.model_name, a.compensator, a.count_untyped) == ("mimic6_exact", "mimic6_exact", "closed", True)
    assert "compensator" in filled and "count_untyped" in filled
    assert (a.mimic6_emitters, a.mimic6_ens_double, a.mimic6_ckpt) == (0, False, 32)
    m6 = t6.make_model(seed=2).decoder
    ex = make_exact(seed=2, emitters=0).decoder
    assert isinstance(ex, Mimic6ExactDecoder) and not ex.is_mimic6 and ex.is_mimic6_exact
    s0 = float(m6.init_scales["gain"])                     # mimic6 keeps log(gain) in float32
    assert ex.emitters == max(1, round(s0)) and ex.carry_extra_dim == ex.emitters * (1 + ex.n)
    assert float(ex.gain()) == float(ex.emitters) and ex.init_scales["emitters"] == ex.emitters
    # the same starting reference rates and stored arrivals per kick as mimic6
    ref = torch.tensor(m6.init_scales["reference_rates"], dtype=torch.float64)
    assert torch.allclose(ex.emitters * ex.dark(), ref, rtol=1e-9)
    assert torch.allclose(ex.emitters * ex.alpha ** 2, s0 * m6.alpha ** 2, rtol=1e-5)
    assert abs(ex.rate_bounds()[0] - float(ref.sum())) < 1e-9 * float(ref.sum())
    few = make_exact(seed=2, emitters=5).decoder
    assert few.emitters == 5 and torch.allclose(5 * few.dark(), ref, rtol=1e-9)
    for name in ("get_states_and_event_left_states", "hidden_from_right", "closed_gap_compensators"):
        try:
            getattr(ex, name)(None, None)
        except NotImplementedError:
            continue
        raise AssertionError(f"{name} should say that this decoder has no packed states")


TESTS = [test_one_emitter_is_mimic6_at_gain_one, test_every_path_is_the_textbook_density,
         test_the_drawn_emitter_follows_its_law, test_gradient_is_that_of_the_drawn_path,
         test_carried_state_and_cold_start, test_single_precision_agrees,
         test_aggregates_give_rate_compensator_and_bound, test_sampler_matches_likelihood,
         test_kappa_is_the_number_of_emitters, test_streaming_evaluator_and_warm_start,
         test_training_reduces_the_loss, test_train_loops_carry_the_ensemble, test_train_defaults_and_name]

if __name__ == "__main__":
    import time
    only = sys.argv[1:]
    ran = 0
    for t in TESTS:
        if only and not any(o in t.__name__ for o in only):
            continue
        t0 = time.time()
        t()
        ran += 1
        print(f"ok  {t.__name__}  ({time.time() - t0:.1f} s)", flush=True)
    print(f"{ran} tests passed")
