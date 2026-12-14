"""Checks for mimic2 (mimic2_decoder.py): the photon-counting rate law, its
closed-form compensator and its exact sampler.

Run:  PYTHONPATH=. python3 tests/test_mimic2.py        (or pytest tests/test_mimic2.py)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp

K = 68
MO_B, MO_A = 40, 41                 # sell / buy market order in the fixed vocabulary
MEMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def make_model(seed=0, memories=MEMS, rate=60.0, hidden=16, double=True, **extra):
    torch.manual_seed(seed)
    cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=hidden,
               decoder_type="mimic2", s2p2_layers=2, s2p2_scan=True, s2p2_readout="output",
               target_rate=rate, mark_head="categorical", mimic2_memories=list(memories),
               intf_signed_fraction=0.2, quad_compensator=True, s2p2_consistent_query=True,
               count_untyped_arrivals=True)
    cfg.update(extra)
    model = create_volume_set_mtpp(K, cfg, torch.device("cpu"), use_volume=False)
    return model.double() if double else model


def random_stream(B, N, seed=0, untyped=0.05, multi=0.05):
    """Gaps in whole microseconds spread over 1 us .. 1 s, marks with signed
    types, some untyped arrivals and some multi-type records."""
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


def test_rate_law():
    """M1, M3-M5, M9: the analysers sum to diag(gamma), the type rates sum to
    the total rate, softmax(mark_score) is rate_e / lambda, and the rate stays
    between the dark rate and the ceiling whatever the field."""
    model = make_model()
    dec = model.decoder
    L = dec.analysers()
    gamma = 2.0 * dec.omega
    assert torch.allclose(L.t() @ L, torch.diag(gamma), rtol=1e-10, atol=1e-8 * float(gamma.max()))
    g = torch.Generator().manual_seed(1)
    psi = torch.randn(4000, dec.n, generator=g, dtype=torch.float64) * \
        10.0 ** (4.0 * torch.rand(4000, 1, generator=g, dtype=torch.float64) - 3.0)
    h = torch.cat([torch.zeros(4000, dec.recurrent_hidden_size, dtype=torch.float64), psi], dim=1)
    lam = dec.ground_intensity(h)
    rates = float(dec.gain()) * dec.field_type_rates(psi)
    assert torch.allclose(rates.sum(-1), lam, rtol=1e-10)
    assert torch.allclose(torch.softmax(dec.mark_score(h), -1), rates / lam.unsqueeze(-1), rtol=1e-10)
    lo, hi = dec.rate_bounds()
    assert float(lam.min()) >= lo * (1 - 1e-12) and float(lam.max()) < hi
    assert float(lam.max()) > 0.5 * hi          # the bound is approached when the fastest mode dominates


def test_closed_compensator():
    """M7 against a fine numerical integral of the rate along the decaying
    field, and the rate never rises inside a gap."""
    model = make_model()
    dec = model.decoder
    marks, dt = random_stream(3, 40, seed=2)
    with torch.no_grad():
        right, _ = states_of(model, marks, dt)
        gaps = 10.0 ** torch.linspace(-6.5, 1.5, 120, dtype=torch.float64).reshape(3, 40)
        closed = dec.closed_gap_compensators(right[:, :-1], gaps)
        rel = torch.cat([torch.zeros(1, dtype=torch.float64),
                         torch.logspace(-12, 0, 40001, dtype=torch.float64)])
        worst = 0.0
        for b in range(3):
            for i in range(0, 40, 3):
                u = gaps[b, i] * rel
                lam = dec.field_rate(dec.field_from_right(right[b:b + 1, i:i + 1], u.reshape(1, 1, -1))[0, 0])
                assert bool((lam[1:] <= lam[:-1] * (1 + 1e-12)).all())
                num = float((0.5 * (lam[1:] + lam[:-1]) * (u[1:] - u[:-1])).sum())
                worst = max(worst, abs(num - float(closed[b, i])) / float(closed[b, i]))
    assert worst < 2e-6, worst


def reference_loop(model, marks, dt, psi0=None):
    """Sequential, independent implementation of M2 and M6 for one window."""
    dec = model.decoder
    B, N = dt.shape
    base_r, _ = super(type(dec), dec).get_states_and_event_left_states(marks, torch.cumsum(dt, 1))
    u_right = super(type(dec), dec).hidden_from_right(base_r[:, 1:], torch.zeros(B, N, 1, dtype=dt.dtype))[:, :, 0]
    g = torch.sigmoid(dec.gate(u_right)) * torch.tanh(u_right)
    kicks = dec.kick(g) * dec.beta
    A, L, dark = dec.amplitudes(), dec.analysers(), dec.dark()
    psi = torch.zeros(B, dec.n, dtype=dt.dtype) if psi0 is None else psi0.clone()
    lefts, rights, probs = [], [psi.clone()], []
    for i in range(N):
        psi = psi * torch.exp(-dt[:, i:i + 1] * dec.omega)
        amp = psi @ L.t()
        rel = amp ** 2 / (1 + (psi ** 2).sum(-1, keepdim=True)) + dark
        p = rel / rel.sum(-1, keepdim=True)
        lefts.append(psi.clone()); probs.append(p)
        typed = (marks[:, i].sum(-1, keepdim=True) > 0).double()
        e = marks[:, i].argmax(-1)
        psi = psi.clone()
        psi[:, :dec.R] += (A[e] - p @ A) * typed
        psi[:, dec.R:] += kicks[:, i]
        rights.append(psi.clone())
    return torch.stack(rights, 1), torch.stack(lefts, 1), torch.stack(probs, 1)


def test_scan_matches_loop_and_carry():
    """The two-pass computation (sequential mark probabilities, parallel scan)
    equals the plain loop; a window cut in two with the carried state equals
    the uncut window; untyped arrivals do not jump the channel."""
    model = make_model(seed=3)
    dec = model.decoder
    with torch.no_grad():
        dec.kick.bias.normal_(0.0, 0.3)           # uncentred kicks too
        dec.amp_raw.add_(0.3 * torch.randn_like(dec.amp_raw))
    marks, dt = random_stream(3, 48, seed=4)
    H, n, Lh = dec.recurrent_hidden_size, dec.n, dec.num_layers
    with torch.no_grad():
        right, left = states_of(model, marks, dt)
        r_ref, l_ref, p_ref = reference_loop(model, marks, dt)
        scale = float(r_ref.abs().max())
        assert float((right[..., -n:] - r_ref).abs().max()) < 1e-10 * scale
        assert float((left[..., -n:] - l_ref).abs().max()) < 1e-10 * scale
        assert torch.allclose(torch.softmax(dec.mark_score(left), -1), p_ref, rtol=1e-8, atol=1e-12)
        # carry: first 20 arrivals, then the rest from the packed state
        r1, _ = states_of(model, marks[:, :20], dt[:, :20])
        for old in (r1[:, -1], torch.cat([r1[:, -1, :Lh * H], r1[:, -1, -n:]], dim=1)):
            r2, l2 = states_of(model, marks[:, 20:], dt[:, 20:], old=old)
            assert float((r2[:, 1:, -n:] - right[:, 21:, -n:]).abs().max()) < 1e-10 * scale
            assert float((l2[..., -n:] - left[:, 20:, -n:]).abs().max()) < 1e-10 * scale
            assert float((l2[..., :H] - left[:, 20:, :H]).abs().max()) < 1e-9
        untyped = marks.sum(-1) == 0
        assert bool(untyped.any())
        dZ = right[:, 1:, -n:-n + dec.R] - left[..., -n:-n + dec.R]
        assert float(dZ[untyped].abs().max()) == 0.0


def test_left_limits():
    """An arrival's own type and its own jump do not enter its own rate or
    mark distribution; they do enter the next one."""
    model = make_model(seed=5)
    marks, dt = random_stream(2, 30, seed=6, untyped=0.0, multi=0.0)
    other = marks.clone()
    other[:, 17] = F.one_hot(torch.tensor([MO_A, MO_B]), K).double()
    with torch.no_grad():
        _, la = states_of(model, marks, dt)
        _, lb = states_of(model, other, dt)
    assert torch.equal(la[:, :18], lb[:, :18])
    assert not torch.allclose(la[:, 18], lb[:, 18])


def test_loss_is_the_point_process_likelihood():
    """compute_loss = -(sum_i log rate_{e_i}(t_i) - sum of M7 over the gaps),
    with log lambda for untyped arrivals, for the window and its target."""
    model = make_model(seed=7)
    dec = model.decoder
    marks, dt = random_stream(4, 33, seed=8)
    batch = {"input_times": dt[:, :32], "input_marks": marks[:, :32],
             "target_time": dt[:, 32], "target_marks": marks[:, 32]}
    with torch.no_grad():
        loss, _ = model.compute_loss(batch, torch.device("cpu"))
        right, left = states_of(model, marks, dt)
        s = float(dec.gain())
        psi = left[..., -dec.n:]
        rates = s * dec.field_type_rates(psi)
        lam = dec.field_rate(psi)
        typed = marks.sum(-1) > 0
        e = marks.argmax(-1)
        logp = torch.where(typed, torch.log(rates.gather(-1, e.unsqueeze(-1)).squeeze(-1)), torch.log(lam))
        comp = dec.closed_gap_compensators(right[:, :-1], dt)
        ref = -(logp.sum(1) - comp.sum(1)).mean()
    assert abs(float(loss) - float(ref)) < 1e-6 * abs(float(ref)), (float(loss), float(ref))


def test_gradients():
    """Every part of the model is trained by the likelihood, and the centring
    probabilities are detached (the jump's gradient reaches A, not p)."""
    model = make_model(seed=9)
    dec = model.decoder
    marks, dt = random_stream(4, 33, seed=10)
    batch = {"input_times": dt[:, :32], "input_marks": marks[:, :32],
             "target_time": dt[:, 32], "target_marks": marks[:, 32]}
    loss, _ = model.compute_loss(batch, torch.device("cpu"))
    loss.backward()
    for name in ("amp_raw", "frame_raw", "log_gain", "log_dark"):
        g = getattr(dec, name).grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0, name
    for mod in (dec.kick, dec.gate, dec.impulse_projections[0], dec.output_projections[-1]):
        g = mod.weight.grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0
    assert not hasattr(dec, "rate_w") and not hasattr(dec, "mark")


def test_gaps_need_their_own_precision():
    """Float32 cumulative timestamps lose microsecond gaps; the gaps= path
    does not.  (Why compute_loss hands the gaps to this decoder.)"""
    model = make_model(seed=11, double=False)
    marks, dt = random_stream(2, 512, seed=12)
    marks, dt32 = marks.float(), dt.float()
    with torch.no_grad():
        exact = states_of(model, marks, dt32)[1][..., -model.decoder.n:]
        lossy = model.decoder.get_states_and_event_left_states(marks, torch.cumsum(dt32, 1))[1][..., -model.decoder.n:]
        ref = reference_loop(make_model(seed=11), marks.double(), dt32.double())[1]
    scale = float(ref.abs().max())
    assert float((exact.double() - ref).abs().max()) < 2e-5 * scale
    assert float((lossy.double() - ref).abs().max()) > 100 * float((exact.double() - ref).abs().max())
    snapped = model.decoder.snap_gaps(dt32 + 2.4e-7 * torch.rand_like(dt32) - 1.2e-7)
    assert float((snapped - dt32).abs().max()) < 1e-9 + 1e-6 * float(dt32.max())


def _simulate(model, n, T, seed, burn_in=0.0, kappa=1.0, groups=1, method=None):
    """method None = the module default (Ogata thinning under a local bound)."""
    from volume_set_mtpp.evaluation import stylized_facts as sf
    dec = model.decoder
    L, H = dec.num_layers, dec.recurrent_hidden_size
    packed0 = torch.cat([dec.init_state.detach().reshape(1, -1).expand(n, -1),
                         torch.zeros(n, dec.carry_extra_dim, dtype=dec.init_state.dtype)], dim=1)
    model._sim_rate_k = kappa
    old = sf.CLOSED_SAMPLER
    sf.CLOSED_SAMPLER = method or old
    try:
        out = sf.simulate_stream_thinning_exact(model, None, torch.device("cpu"), 0, n, seed=seed, duration=T,
                                                init_packed=packed0, burn_in=burn_in, groups=groups)
    finally:
        sf.CLOSED_SAMPLER = old
    return out, dict(sf.LAST_THINNING_STATS)


def _rescaled_gaps(model, marks, dts, cum, T):
    """Per-gap compensators of simulated sequences, scored by the likelihood code."""
    dec = model.decoder
    us, n_ev = [], 0
    with torch.no_grad():
        for i in range(marks.shape[0]):
            keep = cum[i] <= T
            m = torch.as_tensor(marks[i][keep]).double().unsqueeze(0)
            d = torch.as_tensor(dts[i][keep]).double().unsqueeze(0)
            right, _ = states_of(model, m, d)
            us.append(dec.closed_gap_compensators(right[:, :-1], d)[0])
            n_ev += int(keep.sum())
    return torch.cat(us).numpy(), n_ev


def test_ogata_thinning_matches_inversion():
    """Ogata thinning under the local bound is the same process as inversion:
    its arrivals have Exp(1) compensators under the likelihood, its rate and
    type frequencies agree with the inversion sampler's within sampling
    error, and no proposal ever sees a rate above its bound."""
    model = make_model(seed=13, memories=(1e-4, 1e-2, 1.0), rate=40.0)
    model.eval()
    n, T = 24, 60.0
    (m_t, d_t, c_t), s_t = _simulate(model, n, T, seed=21, burn_in=20.0, method="thinning")
    (m_i, d_i, c_i), s_i = _simulate(model, n, T, seed=22, burn_in=20.0, method="inversion")
    assert s_t["sampler"] == "ogata-thinning-local-bound" and s_i["sampler"] == "inversion-exact"
    assert s_t["max_rate_over_local_bound"] <= 1.0 + 1e-9
    assert 0.0 < s_t["accept_rate"] <= 1.0
    # per-sequence rates: two samples of the same law
    r_t = np.array([(c_t[i] <= T).sum() for i in range(n)]) / T
    r_i = np.array([(c_i[i] <= T).sum() for i in range(n)]) / T
    se = math.sqrt(r_t.var(ddof=1) / n + r_i.var(ddof=1) / n)
    assert abs(r_t.mean() - r_i.mean()) < 4.0 * se, (r_t.mean(), r_i.mean(), se)
    # type frequencies
    f_t = m_t[c_t <= T].sum(0) / (c_t <= T).sum()
    f_i = m_i[c_i <= T].sum(0) / (c_i <= T).sum()
    assert np.abs(f_t - f_i).max() < 0.02, np.abs(f_t - f_i).max()
    # the thinning sampler against the likelihood (cold start, no burn-in, so the scoring sees the same history)
    (m0, d0, c0), _ = _simulate(model, n, T, seed=23, method="thinning")
    u, n_ev = _rescaled_gaps(model, m0, d0, c0, T)
    assert n_ev > 20000, n_ev
    assert abs(u.mean() - 1.0) < 0.03, u.mean()
    srt = np.sort(u)
    ks = np.abs(np.arange(1, len(srt) + 1) / len(srt) - (1 - np.exp(-srt))).max()
    assert ks < 0.02, ks


def test_sampler_matches_likelihood():
    """Arrivals drawn by the default sampler (Ogata thinning under a local
    bound), scored by the likelihood code: the per-gap compensators are
    Exp(1), the drawn types follow p, and the mean rate obeys
    rate = dark rate / (1 - n_branch)."""
    from volume_set_mtpp.evaluation import stylized_facts as sf
    assert sf.CLOSED_SAMPLER == "thinning"
    model = make_model(seed=13, memories=(1e-4, 1e-2, 1.0), rate=40.0)
    dec = model.decoder
    model.eval()
    n, T = 24, 60.0
    (marks, dts, cum), stats = _simulate(model, n, T, seed=3)
    assert stats["sampler"] == "ogata-thinning-local-bound"
    assert stats["max_rate_over_local_bound"] <= 1.0 + 1e-9
    us, n_ev, stored_end, got, want = [], 0, 0.0, 0.0, 0.0
    dec.reset_stats(); dec.collect_stats = True
    s = float(dec.gain())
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
            stored_end += s * float(torch.log1p((right[0, -1, -dec.n:] ** 2).sum()))
            n_ev += int(keep.sum())
    dec.collect_stats = False
    u = torch.cat(us).numpy()
    assert n_ev > 20000, n_ev
    assert abs(u.mean() - 1.0) < 0.03, u.mean()
    srt = np.sort(u)
    ks = np.abs(np.arange(1, len(srt) + 1) / len(srt) - (1 - np.exp(-srt))).max()
    assert ks < 0.02, ks
    assert abs(got - want) < 0.02 * abs(want), (got, want)       # drawn types follow p
    # Energy balance, exact on every path: what the arrivals stored, minus what
    # the gaps released, is what the field holds at the end (cold start).
    summ = dec.stats_summary()
    acc = dec._stats
    released, added = s * float(acc["field_comp"]), s * float(acc["stored_added"])
    assert abs(added - released - stored_end) < 1e-8 * added, (added, released, stored_end)
    # ... and so the rate is the dark rate over 1 - n_branch, less the arrivals still stored
    rate = n_ev / (n * T)
    lo = dec.rate_bounds()[0]
    pred = (lo - stored_end / (n * T)) / (1.0 - summ["n_branch"])
    assert abs(pred - rate) / rate < 0.03, (pred, rate)
    assert 0.0 < summ["n_branch"] < 1.0
    assert abs(stats["rate"] - rate) / rate < 1e-9


def test_sampler_scale_and_groups():
    """kappa multiplies the rate only: same field law, compensators scaled.
    Groups are blocks of rows of one batch."""
    model = make_model(seed=14, memories=(1e-4, 1e-2, 1.0), rate=40.0)
    model.eval()
    (_, _, cum1), s1 = _simulate(model, 16, 40.0, seed=5, kappa=1.0)
    (_, _, cum2), s2 = _simulate(model, 16, 40.0, seed=5, kappa=1.5)
    assert s2["rate"] > s1["rate"] * 1.2
    (_, _, _), s3 = _simulate(model, 16, 20.0, seed=5, burn_in=10.0, groups=4)
    from volume_set_mtpp.evaluation import stylized_facts as sf
    assert len(sf.LAST_THINNING_GROUP_STATS) == 4
    assert sum(g["arrivals"] for g in sf.LAST_THINNING_GROUP_STATS) == s3["arrivals"]


def test_streaming_evaluator_closed_form():
    """genuine_eval's streaming metrics on a stream drawn from the model: the
    closed-form path gives mean u = 1 and a small KS, and lanes agree with the
    one-lane walk."""
    from volume_set_mtpp.evaluation.genuine_eval import streaming_metrics, _ks_vs_exp1
    model = make_model(seed=15, memories=(1e-4, 1e-2, 1.0), rate=40.0, double=False)
    model.eval()
    (marks, dts, cum), _ = _simulate(model, 1, 400.0, seed=7)
    keep = cum[0] <= 400.0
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


def test_train_defaults():
    """train.py: --decoder-type mimic2 alone gives the closed-form compensator
    and every arrival; the other decoders keep theirs."""
    from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults

    def parse(*argv):
        a = build_parser().parse_args(list(argv))
        resolve_decoder_defaults(a)
        return a.compensator, a.count_untyped
    assert parse("--decoder-type", "mimic2") == ("closed", True)
    assert parse("--decoder-type", "ss2p2i") == ("quadrature", True)
    assert parse("--decoder-type", "ss2p2") == ("endpoint", False)
    a = build_parser().parse_args(["--decoder-type", "mimic2"])
    assert [float(x) for x in a.mimic2_memories.split(",")] == list(MEMS)


def test_centred_background():
    """bg_centre (M6c): the two-pass computation equals a plain loop, the kick
    has mean zero under the model's own mark distribution at every arrival
    (so the expected energy an arrival adds does not depend on the standing
    field), a carried window equals the uncut one, untyped arrivals do not
    kick, the parameters get gradients and the sampler runs."""
    model = make_model(seed=13, mimic2_bg_centre=True)
    dec = model.decoder
    assert dec.bg_centre and tuple(dec.bg_table.shape) == (K, dec.P)
    with torch.no_grad():
        dec.kick.bias.normal_(0.0, 0.3)
        dec.amp_raw.add_(0.3 * torch.randn_like(dec.amp_raw))
    marks, dt = random_stream(3, 48, seed=14)
    B, N = dt.shape
    n, R, H, Lh = dec.n, dec.R, dec.recurrent_hidden_size, dec.num_layers
    with torch.no_grad():
        right, left = states_of(model, marks, dt)
        # independent loop: kick size from the backbone's left-limit output
        u_left = left[..., :H]
        size = dec.kick(torch.sigmoid(dec.gate(u_left)) * torch.tanh(u_left)) * dec.beta
        A, L, dark, C = dec.amplitudes(), dec.analysers(), dec.dark(), dec.bg_table
        psi = torch.zeros(B, n, dtype=dt.dtype)
        worst_mean = 0.0
        for i in range(N):
            psi = psi * torch.exp(-dt[:, i:i + 1] * dec.omega)
            amp = psi @ L.t()
            rel = amp ** 2 / (1 + (psi ** 2).sum(-1, keepdim=True)) + dark
            p = rel / rel.sum(-1, keepdim=True)
            assert float((left[:, i, -n:] - psi).abs().max()) < 1e-10 * (1.0 + float(psi.abs().max()))
            # kick of every possible type, weighted by its probability: zero
            all_kicks = (C.unsqueeze(0) - (p @ C).unsqueeze(1)) * size[:, i].unsqueeze(1)      # [B, K, P]
            mean_kick = (p.unsqueeze(-1) * all_kicks).sum(1)
            worst_mean = max(worst_mean, float(mean_kick.abs().max()) / float(all_kicks.abs().max()))
            typed = (marks[:, i].sum(-1, keepdim=True) > 0).double()
            e = marks[:, i].argmax(-1)
            psi = psi.clone()
            psi[:, :R] += (A[e] - p @ A) * typed
            psi[:, R:] += (C[e] - p @ C) * size[:, i] * typed
            assert float((right[:, i + 1, -n:] - psi).abs().max()) < 1e-10 * (1.0 + float(psi.abs().max()))
        assert worst_mean < 1e-12, worst_mean
        untyped = marks.sum(-1) == 0
        assert bool(untyped.any())
        d_field = right[:, 1:, -n:] - left[..., -n:]
        assert float(d_field[untyped].abs().max()) == 0.0
        assert float(d_field[~untyped][:, R:].abs().max()) > 0.0
        r1, _ = states_of(model, marks[:, :20], dt[:, :20])
        r2, l2 = states_of(model, marks[:, 20:], dt[:, 20:], old=r1[:, -1])
        scale = float(right[..., -n:].abs().max())
        assert float((r2[:, 1:, -n:] - right[:, 21:, -n:]).abs().max()) < 1e-10 * scale
        assert float((l2[..., -n:] - left[:, 20:, -n:]).abs().max()) < 1e-10 * scale
    right, left = states_of(model, marks, dt)
    loss = (dec.closed_gap_compensators(right[:, :-1], dt).sum()
            - torch.log(dec.ground_intensity(left)).sum())
    loss.backward()
    # (the total rate does not depend on the frame Q, so frame_raw is not in this list)
    for name in ("bg_table", "amp_raw", "log_gain", "log_dark"):
        g = getattr(dec, name).grad
        assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0, name
    assert float(dec.kick.weight.grad.abs().sum()) > 0
    (m, d, cum), st = _simulate(model, 4, 20.0, seed=3)
    assert st["arrivals"] > 0 and np.isfinite(st["rate"])
    # the default model has no table and is unchanged by the option existing
    assert not make_model(seed=13).decoder.bg_centre
    assert not hasattr(make_model(seed=13).decoder, "bg_table")


def test_centred_rule_in_the_sampler():
    """With bg_centre every mode follows the centred rule in the model's own
    rollouts, read from the field trace of the sampler: at each simulated
    arrival the channel jump is a_e - abar and the background jump is
    (c_e - cbar) times the kick size the same arrival would get for any other
    type, with abar and cbar taken under the mark distribution of the field
    the arrival finds.  So the jump of every mode has mean zero given the
    past.  Without bg_centre the background jump does not depend on the type
    drawn and its mean is the jump itself."""
    from volume_set_mtpp.evaluation import stylized_facts as sf

    def traced(model, seed):
        sf.FIELD_TRACE = {}
        try:
            _, st = _simulate(model, 6, 30.0, seed=seed)
            tr = dict(sf.FIELD_TRACE)
        finally:
            sf.FIELD_TRACE = None
        assert len(tr["t"]) == st["arrivals"] and st["arrivals"] > 50, st["arrivals"]
        assert tr["left"].shape == tr["jump"].shape == (st["arrivals"], model.decoder.n)
        return (torch.from_numpy(tr["left"]).double(), torch.from_numpy(tr["jump"]).double(),
                torch.from_numpy(tr["type"]).long())

    model = make_model(seed=21, mimic2_bg_centre=True)
    dec = model.decoder
    with torch.no_grad():
        dec.kick.bias.normal_(0.0, 0.3)
        dec.amp_raw.add_(0.3 * torch.randn_like(dec.amp_raw))
    R = dec.R
    left, jump, e = traced(model, seed=5)
    with torch.no_grad():
        rel = dec.field_type_rates(left)
        p = rel / rel.sum(-1, keepdim=True)                        # mark distribution each arrival finds
        A, C = dec.amplitudes().double(), dec.bg_table.double()
        # channel: the recorded jump is the centred one (the trace is stored in float32)
        want = A[e] - p @ A
        assert float((jump[:, :R] - want).abs().max()) < 1e-4 * float(want.abs().max())
        # background: jump = (c_e - cbar) * size, so jump / (c_e - cbar) is the size, and with it
        # the jump any other type would have made; their mean under p is zero
        dc = C[e] - p @ C                                          # [M, P]
        ok = dc.abs() > 1e-3
        size = torch.where(ok, jump[:, R:] / torch.where(ok, dc, torch.ones_like(dc)), torch.zeros_like(dc))
        all_bg = (C.unsqueeze(0) - (p @ C).unsqueeze(1)) * size.unsqueeze(1)          # [M, K, P]
        mean_bg = (p.unsqueeze(-1) * all_bg).sum(1)
        assert float(mean_bg.abs().max()) < 1e-9 * (1.0 + float(all_bg.abs().max()))
        all_ch = A.unsqueeze(0) - (p @ A).unsqueeze(1)                                 # [M, K, R]
        mean_ch = (p.unsqueeze(-1) * all_ch).sum(1)
        assert float(mean_ch.abs().max()) < 1e-9 * (1.0 + float(all_ch.abs().max()))
        assert float(jump[:, R:].abs().max()) > 0.0
    # the model as built: channel centred, background kick the same whatever type is drawn
    plain = make_model(seed=21)
    with torch.no_grad():
        plain.decoder.kick.bias.normal_(0.0, 0.3)
    left, jump, e = traced(plain, seed=5)
    with torch.no_grad():
        dp = plain.decoder
        rel = dp.field_type_rates(left)
        p = rel / rel.sum(-1, keepdim=True)
        A = dp.amplitudes().double()
        want = A[e] - p @ A
        assert float((jump[:, :R] - want).abs().max()) < 1e-4 * float(want.abs().max())
        mean_over_rms = jump[:, R:].mean(0).abs() / jump[:, R:].pow(2).mean(0).sqrt()
        assert float(mean_over_rms.max()) > 0.2, mean_over_rms      # a common component: not centred


def _reference_model(seed, double=True, **kw):
    """Centred mimic2 with the reference amplitude (M3h), moved away from its
    starting values so that Q is not orthogonal to the constant vector and the
    reference amplitudes differ between types and in sign."""
    model = make_model(seed=seed, double=double, mimic2_bg_centre=True, mimic2_reference=True, **kw)
    dec = model.decoder
    with torch.no_grad():
        dec.frame_raw.add_(0.7 * torch.randn_like(dec.frame_raw))
        dec.ref_raw.mul_(1.0 + 0.8 * torch.randn_like(dec.ref_raw))
        dec.kick.bias.normal_(0.0, 0.3)
        dec.amp_raw.add_(0.3 * torch.randn_like(dec.amp_raw))
    return model


def test_reference_amplitude():
    """reference (M3h): rate_e = s [((l_e.psi)^2 + 2 beta_e l_e.psi) / (1 + |psi|^2) + beta_e^2]
    with sum_e beta_e l_e = 0.  The condition holds by construction, the type
    rates are non-negative and sum to the unchanged total rate M4 with
    d = |beta|^2, so M7 is the integral of their sum; the rate is linear in the
    field (a sign flip of psi moves the marks and leaves the total); the
    two-pass scan equals a plain loop; every jump has mean zero under the new
    mark distribution; compute_loss is the likelihood; all parameters train."""
    from volume_set_mtpp.models.mimic2_decoder import DARK_FLOOR
    fresh = make_model(seed=31, mimic2_bg_centre=True, mimic2_reference=True)
    d0 = fresh.decoder
    assert d0.reference and hasattr(d0, "ref_raw") and not hasattr(d0, "log_dark")
    b0 = d0.reference_amplitudes()
    start = math.sqrt(d0.init_scales["dark"] / K)                 # equal amplitudes, the starting dark rate
    # (to float32 rounding: the parameters are created in single precision)
    assert float((b0 - start).abs().max()) < 1e-6 * start
    assert abs(float(d0.dark().sum()) - d0.init_scales["dark"]) < 1e-6 * d0.init_scales["dark"]

    model = _reference_model(seed=31)
    dec = model.decoder
    L, beta, s = dec.analysers(), dec.reference_amplitudes(), float(dec.gain())
    gamma = 2.0 * dec.omega
    assert float(beta.min()) < 0.0 < float(beta.max())            # the test model has both signs
    assert torch.allclose(L.t() @ L, torch.diag(gamma), rtol=1e-10, atol=1e-8 * float(gamma.max()))
    assert float((L.t() @ beta).abs().max()) < 1e-12 * float(beta.norm()) * float(gamma.max().sqrt())   # the condition
    g = torch.Generator().manual_seed(2)
    psi = torch.randn(4000, dec.n, generator=g, dtype=torch.float64) * \
        10.0 ** (4.0 * torch.rand(4000, 1, generator=g, dtype=torch.float64) - 3.0)
    h = torch.cat([torch.zeros(4000, dec.recurrent_hidden_size, dtype=torch.float64), psi], dim=1)
    x = psi @ L.t()
    norm1 = 1.0 + (psi ** 2).sum(-1, keepdim=True)
    formula = (x ** 2 + 2.0 * beta * x) / norm1 + beta ** 2       # the rule as written
    rel = dec.field_type_rates(psi)
    assert torch.allclose(rel, formula + DARK_FLOOR, rtol=1e-9, atol=1e-13)   # plus the numerical floor
    assert float(rel.min()) > 0.0
    lam = dec.ground_intensity(h)
    assert torch.allclose(s * rel.sum(-1), lam, rtol=1e-9)        # M4 with d = |beta|^2
    assert torch.allclose(torch.softmax(dec.mark_score(h), -1), s * rel / lam.unsqueeze(-1), rtol=1e-9)
    assert torch.allclose(dec.dark(), beta ** 2 + DARK_FLOOR, rtol=1e-12, atol=0.0)
    lo, hi = dec.rate_bounds()
    assert abs(lo - s * float((beta ** 2).sum())) < 1e-6 * lo and float(lam.min()) >= lo * (1 - 1e-12) and float(lam.max()) < hi
    # signed readout: psi -> -psi leaves the total and moves the type rates; M3 does not see the sign
    assert torch.allclose(dec.field_rate(-psi), dec.field_rate(psi), rtol=1e-12)
    flip = dec.field_type_rates(-psi)
    assert float(((flip - rel).abs() / rel).max()) > 0.5
    plain = make_model(seed=31, mimic2_bg_centre=True).decoder
    assert torch.allclose(plain.field_type_rates(-psi), plain.field_type_rates(psi), rtol=1e-12)
    # float32 parameters: the condition and the sum still hold to rounding of the wide type
    m32 = _reference_model(seed=31, double=False)
    d32 = m32.decoder
    assert d32.ref_raw.dtype == torch.float32 and d32.reference_amplitudes().dtype == torch.float64
    assert torch.allclose(float(d32.gain()) * d32.field_type_rates(psi).sum(-1), d32.field_rate(psi), rtol=1e-9)

    marks, dt = random_stream(3, 48, seed=32)
    B, N = dt.shape
    n, R, H = dec.n, dec.R, dec.recurrent_hidden_size
    with torch.no_grad():
        right, left = states_of(model, marks, dt)
        u_left = left[..., :H]
        size = dec.kick(torch.sigmoid(dec.gate(u_left)) * torch.tanh(u_left)) * dec.beta
        A, C = dec.amplitudes(), dec.bg_table
        f = torch.zeros(B, n, dtype=dt.dtype)
        worst_mean = 0.0
        for i in range(N):
            f = f * torch.exp(-dt[:, i:i + 1] * dec.omega)
            xi = f @ L.t()
            r_i = (xi ** 2 + 2.0 * beta * xi) / (1 + (f ** 2).sum(-1, keepdim=True)) + beta ** 2 + DARK_FLOOR
            p = r_i / r_i.sum(-1, keepdim=True)
            assert float((left[:, i, -n:] - f).abs().max()) < 1e-10 * (1.0 + float(f.abs().max()))
            assert torch.allclose(torch.softmax(dec.mark_score(left[:, i]), -1), p, rtol=1e-8, atol=1e-12)
            all_ch = A.unsqueeze(0) - (p @ A).unsqueeze(1)                                  # [B, K, R]
            all_bg = (C.unsqueeze(0) - (p @ C).unsqueeze(1)) * size[:, i].unsqueeze(1)      # [B, K, P]
            for jumps in (all_ch, all_bg):
                worst_mean = max(worst_mean, float((p.unsqueeze(-1) * jumps).sum(1).abs().max()) / float(jumps.abs().max()))
            typed = (marks[:, i].sum(-1, keepdim=True) > 0).double()
            e = marks[:, i].argmax(-1)
            f = f.clone()
            f[:, :R] += (A[e] - p @ A) * typed
            f[:, R:] += (C[e] - p @ C) * size[:, i] * typed
            assert float((right[:, i + 1, -n:] - f).abs().max()) < 1e-10 * (1.0 + float(f.abs().max()))
        assert worst_mean < 1e-12, worst_mean
        # M7 against the integral of the SUM OF THE TYPE RATES along the decaying field
        gaps = 10.0 ** torch.linspace(-6.5, 1.5, B * N, dtype=torch.float64).reshape(B, N)
        closed = dec.closed_gap_compensators(right[:, :-1], gaps)
        grid = torch.cat([torch.zeros(1, dtype=torch.float64), torch.logspace(-12, 0, 40001, dtype=torch.float64)])
        worst = 0.0
        for b in range(B):
            for i in range(0, N, 5):
                u = gaps[b, i] * grid
                fld = dec.field_from_right(right[b:b + 1, i:i + 1], u.reshape(1, 1, -1))[0, 0]
                tot = s * dec.field_type_rates(fld).sum(-1)
                assert bool((tot[1:] <= tot[:-1] * (1 + 1e-9)).all())                       # thinning bound
                num = float((0.5 * (tot[1:] + tot[:-1]) * (u[1:] - u[:-1])).sum())
                worst = max(worst, abs(num - float(closed[b, i])) / float(closed[b, i]))
        assert worst < 2e-6, worst
        # the loss is the point-process likelihood with these type rates
        m2, d2 = random_stream(4, 33, seed=33)
        batch = {"input_times": d2[:, :32], "input_marks": m2[:, :32], "target_time": d2[:, 32], "target_marks": m2[:, 32]}
        loss, _ = model.compute_loss(batch, torch.device("cpu"))
        r2, l2 = states_of(model, m2, d2)
        f2 = l2[..., -n:]
        typed = m2.sum(-1) > 0
        logp = torch.where(typed, torch.log(s * dec.field_type_rates(f2).gather(-1, m2.argmax(-1).unsqueeze(-1)).squeeze(-1)),
                           torch.log(dec.field_rate(f2)))
        ref = -(logp.sum(1) - dec.closed_gap_compensators(r2[:, :-1], d2).sum(1)).mean()
        assert abs(float(loss) - float(ref)) < 1e-6 * abs(float(ref)), (float(loss), float(ref))
    loss, _ = model.compute_loss(batch, torch.device("cpu"))
    loss.backward()
    for name in ("ref_raw", "frame_raw", "amp_raw", "bg_table", "log_gain"):
        gr = getattr(dec, name).grad
        assert gr is not None and bool(torch.isfinite(gr).all()) and float(gr.abs().max()) > 0, name
    assert any(k.endswith("decoder.ref_raw") for k in model.state_dict()) and \
        not any(k.endswith("decoder.log_dark") for k in model.state_dict())
    # the option is off unless asked for: models and checkpoints made before it are unchanged
    old = make_model(seed=13, mimic2_bg_centre=True).decoder
    assert not old.reference and hasattr(old, "log_dark") and not hasattr(old, "ref_raw")
    from volume_set_mtpp.training.train import build_parser
    assert build_parser().parse_args(["--decoder-type", "mimic2"]).mimic2_reference is False
    assert build_parser().parse_args(["--decoder-type", "mimic2", "--mimic2-reference"]).mimic2_reference is True


def test_reference_amplitude_in_the_sampler():
    """Rollouts of the model with the reference amplitude, scored by the
    likelihood code: the per-gap compensators are Exp(1) (the total rate and
    the thinning bound are those of M4), the drawn types follow the M3h mark
    distribution, the energy balance is exact and the mean rate is the
    reference's rate s |beta|^2 over 1 - n_branch."""
    model = _reference_model(seed=41, memories=(1e-4, 1e-2, 1.0), rate=40.0)
    dec = model.decoder
    model.eval()
    n, T = 24, 60.0
    (marks, dts, cum), stats = _simulate(model, n, T, seed=3)
    assert stats["sampler"] == "ogata-thinning-local-bound"
    assert stats["max_rate_over_local_bound"] <= 1.0 + 1e-9
    us, n_ev, stored_end, got, want = [], 0, 0.0, 0.0, 0.0
    dec.reset_stats(); dec.collect_stats = True
    s = float(dec.gain())
    with torch.no_grad():
        for i in range(n):
            keep = cum[i] <= T
            m = torch.as_tensor(marks[i][keep]).double().unsqueeze(0)
            d = torch.as_tensor(dts[i][keep]).double().unsqueeze(0)
            right, left = states_of(model, m, d)
            us.append(dec.closed_gap_compensators(right[:, :-1], d)[0])
            p = torch.softmax(dec.mark_score(left), -1)[0]
            got += float(torch.log(p.gather(-1, m[0].argmax(-1).unsqueeze(-1))).sum())
            want += float((p * torch.log(p)).sum())
            stored_end += s * float(torch.log1p((right[0, -1, -dec.n:] ** 2).sum()))
            n_ev += int(keep.sum())
    dec.collect_stats = False
    u = torch.cat(us).numpy()
    assert n_ev > 10000, n_ev
    assert abs(u.mean() - 1.0) < 0.03, u.mean()
    srt = np.sort(u)
    ks = np.abs(np.arange(1, len(srt) + 1) / len(srt) - (1 - np.exp(-srt))).max()
    assert ks < 0.02, ks
    assert abs(got - want) < 0.02 * abs(want), (got, want)
    summ = dec.stats_summary()
    assert summ["reference_amplitude"] is True
    acc = dec._stats
    released, added = s * float(acc["field_comp"]), s * float(acc["stored_added"])
    assert abs(added - released - stored_end) < 1e-8 * added, (added, released, stored_end)
    rate = n_ev / (n * T)
    lo = dec.rate_bounds()[0]
    assert abs(lo - s * float((dec.reference_amplitudes() ** 2).sum())) < 1e-6 * lo
    pred = (lo - stored_end / (n * T)) / (1.0 - summ["n_branch"])
    assert abs(pred - rate) / rate < 0.03, (pred, rate)
    assert 0.0 < summ["n_branch"] < 1.0


def _click_model(seed, double=True, **kw):
    """Centred mimic2 with the reference amplitude and the click rule (M6h)."""
    return _reference_model(seed, double=double, mimic2_backaction=True, **kw)


def test_click_rule(**kw):
    """backaction (M6h): the state after an arrival of type e is the one of
    homodyne counting, Psi <- (L_e + beta_e) Psi with Psi = (1, psi) and
    L_e = |0><l_e|, i.e. psi <- psi / (1 + l_e.psi / beta_e), and the centred
    jump is added to it.  Checked: the factor against the operators; one step
    of the trajectory rule (no-click decay, click rates, state after a click)
    averages to the master equation of the emitter with the operators L_e,
    which the rule without the click does not; the two-pass scan equals a
    plain loop; a cut window equals the uncut one; untyped arrivals leave the
    field in place; the jump still has mean zero under the mark distribution;
    compute_loss is the likelihood; the floor at r = -1; the options.
    Options of the model (the sorter of mimic5) come in as keywords."""
    from volume_set_mtpp.models.mimic2_decoder import BACKACTION_FLOOR, DARK_FLOOR
    model = _click_model(seed=51, **kw)
    dec = model.decoder
    assert dec.backaction and dec.reference
    n, R, H, Lh = dec.n, dec.R, dec.recurrent_hidden_size, dec.num_layers
    L, beta, s = dec.analysers(), dec.reference_amplitudes(), float(dec.gain())
    g = torch.Generator().manual_seed(3)
    M = 300
    psi = torch.randn(M, n, generator=g, dtype=torch.float64) * \
        10.0 ** (3.0 * torch.rand(M, 1, generator=g, dtype=torch.float64) - 2.5)
    e = torch.randint(0, K, (M,), generator=g)
    with torch.no_grad():
        # the factor against the operators: (L_e + beta_e) Psi = (l_e.psi + beta_e, beta_e psi)
        f = dec.click_factors(psi, e)
        x = (psi * L[e]).sum(-1)
        first = x + beta[e]
        assert torch.allclose(f, 1.0 / (1.0 + x / beta[e]), rtol=1e-9)
        assert torch.allclose(beta[e].unsqueeze(-1) * psi / first.unsqueeze(-1), f.unsqueeze(-1) * psi, rtol=1e-9, atol=0.0)

        # one step of length h: p_noclick * P(decayed state) + h sum_e rate_e P(state after a click of e)
        # = rho + h * Lindblad(rho) + O(h^2), single emitter (rates and compensator without the gain)
        ops = torch.zeros(K, n + 1, n + 1, dtype=torch.float64)
        ops[:, 0, 1:] = L
        S = torch.einsum("eij,eik->jk", ops, ops)

        def proj(v):
            return torch.outer(v, v) / (v @ v)

        def step_error(pk, h, click):
            one = torch.ones(1, dtype=torch.float64)
            rho = proj(torch.cat([one, pk]))
            lind = torch.einsum("eij,jk,elk->il", ops, rho, ops) - 0.5 * (S @ rho + rho @ S)
            ht = torch.tensor(h, dtype=torch.float64)
            p_no = torch.exp(-dec.closed_gap_compensators(pk, ht) / s)
            rel = dec.field_type_rates(pk) - DARK_FLOOR
            fe = dec.click_factors(pk.expand(K, n), torch.arange(K)) if click else torch.ones(K, dtype=torch.float64)
            V = torch.cat([torch.ones(K, 1, dtype=torch.float64), fe.unsqueeze(-1) * pk], dim=1)
            jumped = torch.einsum("e,ei,ej->ij", rel / (V * V).sum(-1), V, V)
            avg = p_no * proj(torch.cat([one, dec._decay_field(pk, ht)])) + h * jumped
            return float((avg - rho - h * lind).abs().max()), h * float(lind.abs().max())

        for pk in psi[:6] * 0.0 + torch.randn(6, n, generator=g, dtype=torch.float64) * 0.4:
            e1, first_order = step_error(pk, 1e-9, True)
            e2, _ = step_error(pk, 5e-10, True)
            assert e1 < 2e-2 * first_order, (e1, first_order)             # only the O(h^2) term is left
            assert e2 < 0.3 * e1, (e1, e2)                                # and it falls like h^2
            old, _ = step_error(pk, 1e-9, False)                          # field left in place at a click
            assert old > 20.0 * e1, (old, e1)

    marks, dt = random_stream(3, 48, seed=52)
    B, N = dt.shape
    with torch.no_grad():
        right, left = states_of(model, marks, dt)
        u_left = left[..., :H]
        size = dec.kick(torch.sigmoid(dec.gate(u_left)) * torch.tanh(u_left)) * dec.beta
        A, C = dec.amplitudes(), dec.bg_table
        fld = torch.zeros(B, n, dtype=dt.dtype)
        worst_mean, moved = 0.0, 0.0
        for i in range(N):
            fld = fld * torch.exp(-dt[:, i:i + 1] * dec.omega)
            xi = fld @ L.t()
            r_i = (xi ** 2 + 2.0 * beta * xi) / (1 + (fld ** 2).sum(-1, keepdim=True)) + beta ** 2 + DARK_FLOOR
            p = r_i / r_i.sum(-1, keepdim=True)
            scale = 1.0 + float(fld.abs().max())
            assert float((left[:, i, -n:] - fld).abs().max()) < 1e-9 * scale
            assert torch.allclose(torch.softmax(dec.mark_score(left[:, i]), -1), p, rtol=1e-7, atol=1e-12)
            typed = (marks[:, i].sum(-1, keepdim=True) > 0).double()
            ei = marks[:, i].argmax(-1)
            # the click: Psi <- (L_e + beta_e) Psi, scaled back to a first component of 1
            first = xi.gather(1, ei.unsqueeze(1)) + beta[ei].unsqueeze(1)                   # [B, 1]
            after = torch.where(typed > 0, beta[ei].unsqueeze(1) * fld / first, fld)
            moved = max(moved, float((after - fld).abs().max()))
            all_ch = A.unsqueeze(0) - (p @ A).unsqueeze(1)
            all_bg = (C.unsqueeze(0) - (p @ C).unsqueeze(1)) * size[:, i].unsqueeze(1)
            for jumps in (all_ch, all_bg):
                worst_mean = max(worst_mean, float((p.unsqueeze(-1) * jumps).sum(1).abs().max()) / float(jumps.abs().max()))
            fld = after.clone()
            fld[:, :R] += (A[ei] - p @ A) * typed
            fld[:, R:] += (C[ei] - p @ C) * size[:, i] * typed
            assert float((right[:, i + 1, -n:] - fld).abs().max()) < 1e-9 * (1.0 + float(fld.abs().max()))
        assert worst_mean < 1e-12, worst_mean
        assert moved > 1e-3, moved                                        # the click does change the field here
        untyped = marks.sum(-1) == 0
        assert bool(untyped.any())
        assert float((right[:, 1:, -n:] - left[..., -n:])[untyped].abs().max()) == 0.0
        # carry: first 20 arrivals, then the rest from the packed state
        scale = 1.0 + float(right[..., -n:].abs().max())
        r1, _ = states_of(model, marks[:, :20], dt[:, :20])
        for old in (r1[:, -1], torch.cat([r1[:, -1, :Lh * H], r1[:, -1, -n:]], dim=1)):
            r2, l2 = states_of(model, marks[:, 20:], dt[:, 20:], old=old)
            assert float((r2[:, 1:, -n:] - right[:, 21:, -n:]).abs().max()) < 1e-8 * scale
            assert float((l2[..., -n:] - left[:, 20:, -n:]).abs().max()) < 1e-8 * scale
        # the stored arrivals an arrival adds split into the click and the jump
        dec.reset_stats(); dec.collect_stats = True
        states_of(model, marks, dt)
        dec.collect_stats = False
        summ = dec.stats_summary()
        assert summ["click_rule"] is True
        assert abs(summ["n_branch_click"] + summ["n_branch_jump"] - summ["n_branch"]) < 1e-12 * (1.0 + abs(summ["n_branch"]))
        want = s * float((torch.log1p((right[:, 1:, -n:] ** 2).sum(-1)) - torch.log1p((left[..., -n:] ** 2).sum(-1))).sum()) / (B * N)
        assert abs(summ["n_branch"] - want) < 1e-9 * (1.0 + abs(want))
        assert 0.0 <= summ["click_flip_share"] <= 1.0 and len(summ["click_energy_per_arrival"]) == n
        # the loss is the point-process likelihood, with the states of the rule
        m2, d2 = random_stream(4, 33, seed=53)
        batch = {"input_times": d2[:, :32], "input_marks": m2[:, :32], "target_time": d2[:, 32], "target_marks": m2[:, 32]}
        loss, _ = model.compute_loss(batch, torch.device("cpu"))
        r2, l2 = states_of(model, m2, d2)
        f2 = l2[..., -n:]
        typed = m2.sum(-1) > 0
        logp = torch.where(typed, torch.log(s * dec.field_type_rates(f2).gather(-1, m2.argmax(-1).unsqueeze(-1)).squeeze(-1)),
                           torch.log(dec.field_rate(f2)))
        ref = -(logp.sum(1) - dec.closed_gap_compensators(r2[:, :-1], d2).sum(1)).mean()
        assert abs(float(loss) - float(ref)) < 1e-6 * abs(float(ref)), (float(loss), float(ref))
        # the floor: at r = -1 the factor is finite and has the size 1 / BACKACTION_FLOOR
        b = torch.tensor([0.02, -0.02, 0.0], dtype=torch.float64)
        ff = dec._click_factor(-b, b)
        assert bool(torch.isfinite(ff).all()) and abs(float(ff[0].abs()) * BACKACTION_FLOOR - 1.0) < 1e-6 and float(ff[2]) == 0.0
    loss, _ = model.compute_loss(batch, torch.device("cpu"))
    loss.backward()
    for name in ("ref_raw", "frame_raw", "amp_raw", "bg_table", "log_gain"):
        gr = getattr(dec, name).grad
        assert gr is not None and bool(torch.isfinite(gr).all()) and float(gr.abs().max()) > 0, name
    # options: the rule needs the reference; a config without the key keeps the earlier update;
    # train.py switches the rule on with --mimic2-reference unless --mimic2-no-backaction is given
    assert not _reference_model(seed=51, **kw).decoder.backaction
    try:
        make_model(seed=51, mimic2_bg_centre=True, mimic2_backaction=True)
        raise AssertionError("backaction without the reference amplitude was accepted")
    except ValueError:
        pass
    from volume_set_mtpp.training.train import build_parser
    a = build_parser().parse_args(["--decoder-type", "mimic2", "--mimic2-reference"])
    assert a.mimic2_reference is True and a.mimic2_no_backaction is False
    assert build_parser().parse_args(["--decoder-type", "mimic2", "--mimic2-reference",
                                      "--mimic2-no-backaction"]).mimic2_no_backaction is True
    # same parameters with and without the rule: the first left limit agrees, later ones do not
    plain = _reference_model(seed=51, **kw)
    with torch.no_grad():
        _, lp = states_of(plain, marks, dt)
    assert torch.equal(lp[:, 0], left[:, 0]) and not torch.allclose(lp[:, 5:, -n:], left[:, 5:, -n:])


def test_click_rule_in_the_sampler(**kw):
    """Rollouts of the model with the click rule, scored by the likelihood
    code: the per-gap compensators are Exp(1), the drawn types follow the mark
    distribution, the energy balance is exact, the mean rate is the
    reference's rate over 1 - n_branch, and the field trace holds the factor
    of each click with the jump that followed it (right = f left + jump)."""
    from volume_set_mtpp.evaluation import stylized_facts as sf
    model = _click_model(seed=41, memories=(1e-4, 1e-2, 1.0), rate=40.0, **kw)
    dec = model.decoder
    model.eval()
    n, T = 24, 60.0
    sf.FIELD_TRACE = {}
    try:
        (marks, dts, cum), stats = _simulate(model, n, T, seed=3)
        tr = dict(sf.FIELD_TRACE)
    finally:
        sf.FIELD_TRACE = None
    assert stats["sampler"] == "ogata-thinning-local-bound"
    assert stats["max_rate_over_local_bound"] <= 1.0 + 1e-9
    us, n_ev, stored_end, got, want = [], 0, 0.0, 0.0, 0.0
    dec.reset_stats(); dec.collect_stats = True
    s = float(dec.gain())
    with torch.no_grad():
        for i in range(n):
            keep = cum[i] <= T
            m = torch.as_tensor(marks[i][keep]).double().unsqueeze(0)
            d = torch.as_tensor(dts[i][keep]).double().unsqueeze(0)
            right, left = states_of(model, m, d)
            us.append(dec.closed_gap_compensators(right[:, :-1], d)[0])
            p = torch.softmax(dec.mark_score(left), -1)[0]
            got += float(torch.log(p.gather(-1, m[0].argmax(-1).unsqueeze(-1))).sum())
            want += float((p * torch.log(p)).sum())
            stored_end += s * float(torch.log1p((right[0, -1, -dec.n:] ** 2).sum()))
            n_ev += int(keep.sum())
    dec.collect_stats = False
    u = torch.cat(us).numpy()
    assert n_ev > 5000, n_ev
    assert abs(u.mean() - 1.0) < 0.03, u.mean()
    srt = np.sort(u)
    ks = np.abs(np.arange(1, len(srt) + 1) / len(srt) - (1 - np.exp(-srt))).max()
    assert ks < 0.03, ks
    assert abs(got - want) < 0.03 * abs(want), (got, want)
    summ = dec.stats_summary()
    assert summ["click_rule"] is True and summ["reference_amplitude"] is True
    acc = dec._stats
    released, added = s * float(acc["field_comp"]), s * float(acc["stored_added"])
    assert abs(added - released - stored_end) < 1e-8 * (abs(added) + released), (added, released, stored_end)
    rate = n_ev / (n * T)
    lo = dec.rate_bounds()[0]
    assert summ["n_branch"] < 1.0
    pred = (lo - stored_end / (n * T)) / (1.0 - summ["n_branch"])
    assert abs(pred - rate) / rate < 0.03, (pred, rate)
    assert abs(summ["n_branch_click"] + summ["n_branch_jump"] - summ["n_branch"]) < 1e-9
    # the trace: factor of each click, and the jump that followed it is the centred one
    fac = torch.from_numpy(tr["factor"]).double()
    left, jump, e = (torch.from_numpy(tr["left"]).double(), torch.from_numpy(tr["jump"]).double(),
                     torch.from_numpy(tr["type"]).long())
    assert fac.shape == (stats["arrivals"],) and left.shape == jump.shape == (stats["arrivals"], dec.n)
    with torch.no_grad():
        assert torch.allclose(fac, dec.click_factors(left, e), rtol=1e-3, atol=1e-6)      # left is stored in float32
        rel = dec.field_type_rates(left)
        p = rel / rel.sum(-1, keepdim=True)
        A = dec.amplitudes().double()
        wantj = A[e] - p @ A
        ok = fac.abs() <= 10.0
        assert float(ok.double().mean()) > 0.5
        assert float((jump[ok][:, :dec.R] - wantj[ok]).abs().max()) < 2e-3 * float(wantj.abs().max())
    assert bool((fac != 1.0).any())


def test_mimic3_name():
    """train.py: --decoder-type mimic3 is the mimic2 decoder with centred jumps
    (M6c), the reference amplitude (M3h) and the click (M6h).  The configuration
    keeps decoder_type mimic2, so a checkpoint loads through the same factory,
    and the decoder built from it has the three options on."""
    from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults

    def parse(*argv):
        a = build_parser().parse_args(list(argv))
        filled = resolve_decoder_defaults(a)
        resolve_decoder_defaults(a)                   # a second call changes nothing
        click = bool(a.mimic2_reference) and not bool(a.mimic2_no_backaction)      # as train.py writes mimic2_backaction
        return a, filled, click

    a, filled, click = parse("--decoder-type", "mimic3")
    assert (a.decoder_type, a.model_name) == ("mimic2", "mimic3")
    assert a.mimic2_bg_centre and a.mimic2_reference and click
    assert (a.compensator, a.count_untyped) == ("closed", True) and set(filled) >= {"compensator", "count_untyped"}
    # the same three options spelled out are the same model, under the same name
    b, _, click_b = parse("--decoder-type", "mimic2", "--mimic2-bg-centre", "--mimic2-reference")
    assert (b.decoder_type, b.model_name, click_b) == ("mimic2", "mimic3", True)
    # one option off: not mimic3
    for argv in (("--decoder-type", "mimic2"),
                 ("--decoder-type", "mimic2", "--mimic2-bg-centre"),
                 ("--decoder-type", "mimic2", "--mimic2-reference"),
                 ("--decoder-type", "mimic2", "--mimic2-bg-centre", "--mimic2-reference", "--mimic2-no-backaction")):
        c, _, _ = parse(*argv)
        assert (c.decoder_type, c.model_name) == ("mimic2", "mimic2"), argv
    assert parse("--decoder-type", "ss2p2i")[0].model_name == "ss2p2i"
    try:
        parse("--decoder-type", "mimic3", "--mimic2-no-backaction")
        raise AssertionError("mimic3 without the click was accepted")
    except SystemExit:
        pass
    # the decoder that the factory builds from the configuration of mimic3
    model = make_model(seed=3, decoder_type=a.decoder_type, model_name=a.model_name,
                       mimic2_bg_centre=bool(a.mimic2_bg_centre), mimic2_reference=bool(a.mimic2_reference),
                       mimic2_backaction=click)
    dec = model.decoder
    assert dec.bg_centre and dec.reference and dec.backaction
    marks, dt = random_stream(2, 49, seed=5)
    batch = {"input_times": dt[:, :48], "input_marks": marks[:, :48],
             "target_time": dt[:, 48], "target_marks": marks[:, 48]}
    with torch.no_grad():
        f = dec.click_factors(torch.randn(7, dec.n, dtype=torch.float64), torch.randint(0, K, (7,)))
        loss, _ = model.compute_loss(batch, torch.device("cpu"))
    assert f.shape == (7,) and bool(torch.isfinite(f).all()) and bool((f != 1.0).any())
    assert bool(torch.isfinite(loss))


SIDES = dict(mimic2_sorter="sides")       # the sorter of mimic5 (S1-S4 of mimic2_decoder.py)


def test_sides_sorter():
    """sorter="sides" (S1-S4, mimic5): the types are bid / ask pairs, every mode
    is even or odd under the exchange of the two sides, a pair shares one
    reference amplitude, and every memory carries an even and an odd mode.
    Checked: the pairs of the vocabulary; the layout of the modes; the frame
    has orthonormal columns with the parity of S2, in the same number of free
    values as the free frame of half the modes; sum_e beta_e l_e = 0, for the
    odd modes port by port; the type rates are M3h and sum to M4; a pair is a
    balanced detector (difference and sum of its two rates); changing the sign
    of the odd modes exchanges the two rates of every pair and the factors of
    their clicks; the starting values; the options; old configurations."""
    from volume_set_mtpp.models.mimic2_decoder import DARK_FLOOR, mimic2_mode_layout, side_pairs
    from volume_set_mtpp.training.data_loader import _fixed_bfnx_event_names
    names = _fixed_bfnx_event_names(K)
    pairs = side_pairs(names)
    assert len(pairs) == K // 2 and (MO_B, MO_A) in pairs
    assert all(names[b].split("_")[1] == "b" and names[a] == names[b].replace("_b_", "_a_") for b, a in pairs)
    try:
        side_pairs(names[:-1])
        raise AssertionError("a vocabulary with an unpaired type was accepted")
    except ValueError:
        pass
    ch, bg, par0 = mimic2_mode_layout(MEMS, None, "sides")
    assert ch == list(MEMS) * 2 and bg == ch and par0 == [1.0] * 9 + [-1.0] * 9 + [1.0] * 9 + [-1.0] * 9
    assert mimic2_mode_layout(MEMS, None, "free") == (list(MEMS), list(MEMS), [0.0] * 18)

    # ---- a fresh model: sizes and starting values
    opts = dict(mimic2_bg_centre=True, mimic2_reference=True, mimic2_backaction=True)
    d0 = make_model(seed=61, **opts, **SIDES).decoder
    free = make_model(seed=61, **opts).decoder
    assert d0.sorter == "sides" and (d0.R, d0.P, d0.n) == (18, 18, 36)
    assert free.sorter == "free" and (free.R, free.P, free.n) == (9, 9, 18)
    assert tuple(d0.frame_raw.shape) == (K // 2, 36) and tuple(d0.ref_raw.shape) == (K // 2,)
    assert d0.frame_raw.numel() == free.frame_raw.numel()            # twice the modes, the same count
    assert torch.equal(d0.omega[:9], d0.omega[9:18]) and torch.equal(d0.omega[:18], d0.omega[18:])
    bid, ask, par = d0.pair_bid, d0.pair_ask, d0.mode_parity
    assert par.tolist() == par0 and sorted(torch.cat([bid, ask]).tolist()) == list(range(K))
    start = math.sqrt(d0.init_scales["dark"] / K)                     # equal amplitudes, the starting dark rate
    assert float((d0.reference_amplitudes() - start).abs().max()) < 1e-6 * start
    assert abs(float(d0.dark().sum()) - d0.init_scales["dark"]) < 1e-6 * d0.init_scales["dark"]
    assert abs(d0.init_scales["gain"] - free.init_scales["gain"]) < 1e-9 * free.init_scales["gain"]
    # the feedback tables are free tables [K, .] that start with the parity of their mode
    assert tuple(d0.amp_raw.shape) == (K, 18) and tuple(d0.bg_table.shape) == (K, 18)
    assert torch.equal(d0.amp_raw[ask], d0.amp_raw[bid] * par[:18])
    assert torch.equal(d0.bg_table[ask], d0.bg_table[bid] * par[18:])
    sg = d0.type_signs.unsqueeze(1)
    assert torch.equal(d0.amp_raw[:, 9:], sg.expand(K, 9)) and torch.equal(d0.amp_raw[:, :9], sg.abs().expand(K, 9))

    # ---- a model moved away from its start
    model = _click_model(seed=61, **SIDES)
    dec = model.decoder
    n = dec.n
    Q, L, beta, s = dec.frame(), dec.analysers(), dec.reference_amplitudes(), float(dec.gain())
    gamma = 2.0 * dec.omega
    even, odd = par > 0, par < 0
    assert float((Q.t() @ Q - torch.eye(n, dtype=Q.dtype)).abs().max()) < 1e-12
    assert torch.equal(Q[ask], Q[bid] * par.to(Q.dtype))             # S2, exactly
    assert torch.allclose(L.t() @ L, torch.diag(gamma), rtol=1e-10, atol=1e-8 * float(gamma.max()))
    assert torch.equal(beta[bid], beta[ask])                          # S3: one amplitude per pair
    assert float(beta.std()) > 0.1 * float(beta.abs().mean())         # and they differ between pairs here
    assert float((L.t() @ beta).abs().max()) < 1e-12 * float(beta.norm()) * float(gamma.max().sqrt())
    ports = L[bid] * beta[bid].unsqueeze(1) + L[ask] * beta[ask].unsqueeze(1)
    assert float(ports[:, odd].abs().max()) == 0.0                    # odd modes: the two ports of a pair cancel
    assert float(ports[:, even].abs().max()) > 0.0                    # even modes: balanced over the pairs only

    g = torch.Generator().manual_seed(4)
    M = 3000
    psi = torch.randn(M, n, generator=g, dtype=torch.float64) * \
        10.0 ** (4.0 * torch.rand(M, 1, generator=g, dtype=torch.float64) - 3.0)
    x = psi @ L.t()
    energy = (psi ** 2).sum(-1, keepdim=True)
    norm1 = 1.0 + energy
    rel = dec.field_type_rates(psi)
    assert torch.allclose(rel, (x ** 2 + 2.0 * beta * x) / norm1 + beta ** 2 + DARK_FLOOR, rtol=1e-9, atol=1e-13)   # M3h
    assert torch.allclose(s * rel.sum(-1), dec.field_rate(psi), rtol=1e-9)                                           # M4
    # the pair (b, k), (a, k): x+ from the even modes is common, x- from the odd modes has opposite signs
    # (to rounding: the two columns of a matrix product need not agree in the last digit)
    xe, xo = (psi * even) @ L.t(), (psi * odd) @ L.t()
    assert float((xo[:, ask] + xo[:, bid]).abs().max()) <= 1e-12 * float(xo.abs().max())
    assert float((xe[:, ask] - xe[:, bid]).abs().max()) <= 1e-12 * float(xe.abs().max())
    b = beta[bid]
    total = rel[:, bid] + rel[:, ask]
    want_diff = 4.0 * (b + xe[:, bid]) * xo[:, bid] / norm1
    want_sum = 2.0 * ((b + xe[:, bid]) ** 2 + xo[:, bid] ** 2 + b * b * energy) / norm1 + 2.0 * DARK_FLOOR
    assert float(((rel[:, bid] - rel[:, ask] - want_diff).abs() / total).max()) < 1e-9
    assert torch.allclose(total, want_sum, rtol=1e-9, atol=1e-13)
    # the sign of the odd field: exchanges the two rates of every pair, leaves the total
    flipped = dec.field_type_rates(psi * par)
    assert torch.allclose(flipped[:, bid], rel[:, ask], rtol=1e-9, atol=1e-15)
    assert torch.allclose(flipped[:, ask], rel[:, bid], rtol=1e-9, atol=1e-15)
    assert torch.allclose(dec.field_rate(psi * par), dec.field_rate(psi), rtol=1e-12)
    assert float(((flipped - rel).abs() / rel).max()) > 0.5
    partner = torch.empty(K, dtype=torch.long)
    partner[bid], partner[ask] = ask, bid
    e = torch.randint(0, K, (M,), generator=g)
    with torch.no_grad():
        assert torch.allclose(dec.click_factors(psi * par, partner[e]), dec.click_factors(psi, e), rtol=1e-8)
    # a free frame has no such symmetry
    fr = _click_model(seed=61).decoder
    psi_f = psi[:, :fr.n]
    sign_f = torch.cat([torch.ones(9), -torch.ones(9)]).double()
    rel_f = fr.field_type_rates(psi_f)
    assert not torch.allclose(fr.field_type_rates(psi_f * sign_f)[:, bid], rel_f[:, ask], rtol=1e-2)

    # ---- float32 parameters: the condition and the sum hold to rounding of the wide type
    d32 = _click_model(seed=61, double=False, **SIDES).decoder
    assert d32.frame_raw.dtype == torch.float32 and d32.reference_amplitudes().dtype == torch.float64
    assert torch.allclose(float(d32.gain()) * d32.field_type_rates(psi).sum(-1), d32.field_rate(psi), rtol=1e-9)
    b32 = d32.reference_amplitudes()
    assert torch.equal(b32[bid], b32[ask])

    # ---- diagnostics, state dict, options
    marks, dt = random_stream(3, 48, seed=62)
    dec.reset_stats(); dec.collect_stats = True
    with torch.no_grad():
        states_of(model, marks, dt)
    dec.collect_stats = False
    summ = dec.stats_summary()
    assert summ["sorter"] == "sides" and summ["mode_parity"] == [int(v) for v in par0]
    assert (summ["channel_modes"], summ["background_modes"]) == (18, 18) and len(summ["memories"]) == 36
    assert 0.0 <= summ["odd_energy_out_share"] <= 1.0
    fr.reset_stats(); fr.collect_stats = True
    with torch.no_grad():
        fr.get_states_and_event_left_states(marks, torch.cumsum(dt, 1), gaps=dt)
    fr.collect_stats = False
    assert fr.stats_summary()["sorter"] == "free" and "mode_parity" not in fr.stats_summary()
    twin = make_model(seed=99, **opts, **SIDES)
    twin.load_state_dict(model.state_dict())
    assert torch.allclose(twin.decoder.frame(), Q, rtol=0.0, atol=1e-12)
    assert torch.allclose(twin.decoder.reference_amplitudes(), beta, rtol=1e-10, atol=1e-15)
    explicit = make_model(seed=61, **opts, **SIDES, mimic2_type_pairs=[list(p) for p in pairs]).decoder
    assert torch.equal(explicit.pair_bid, d0.pair_bid) and torch.equal(explicit.frame_raw, d0.frame_raw)
    # a configuration written before the option existed keeps the free sorter and its parameters
    assert tuple(free.frame_raw.shape) == (K, 18) and tuple(free.ref_raw.shape) == (K,)
    assert not any("pair_" in k or "mode_parity" in k for k in make_model(seed=61, **opts).state_dict())
    for bad in (dict(mimic2_bg_centre=True, **SIDES),                                       # no reference amplitude
                dict(**opts, **SIDES, mimic2_memories=[10.0 ** (-k / 3.0) for k in range(17)]),   # 34 even modes: no room for b
                dict(**opts, mimic2_sorter="pairs")):
        try:
            make_model(seed=61, **bad)
            raise AssertionError(f"accepted {sorted(bad)}")
        except ValueError:
            pass


def test_click_rule_sides():
    """Every check of test_click_rule for the sorter "sides" (mimic5): the
    factor against the operators, one step of the trajectory rule against the
    master equation, scan against loop, carry, centred jumps, likelihood,
    gradients to every parameter."""
    test_click_rule(**SIDES)


def test_click_rule_in_the_sampler_sides():
    """Every check of test_click_rule_in_the_sampler for the sorter "sides"
    (mimic5): rollouts by Ogata thinning scored by the likelihood code."""
    test_click_rule_in_the_sampler(**SIDES)


def test_mimic5_name():
    """train.py: --decoder-type mimic5 is mimic3 (centred jumps, reference
    amplitude, click) with the sorter "sides".  The configuration keeps
    decoder_type mimic2, so a checkpoint loads through the same factory."""
    from volume_set_mtpp.models.mimic2_decoder import side_pairs
    from volume_set_mtpp.training.data_loader import _fixed_bfnx_event_names
    from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults

    def parse(*argv):
        a = build_parser().parse_args(list(argv))
        filled = resolve_decoder_defaults(a)
        resolve_decoder_defaults(a)                   # a second call changes nothing
        click = bool(a.mimic2_reference) and not bool(a.mimic2_no_backaction)
        return a, filled, click

    a, filled, click = parse("--decoder-type", "mimic5")
    assert (a.decoder_type, a.model_name, a.mimic2_sorter) == ("mimic2", "mimic5", "sides")
    assert a.mimic2_bg_centre and a.mimic2_reference and click
    assert (a.compensator, a.count_untyped) == ("closed", True) and set(filled) >= {"compensator", "count_untyped"}
    b, _, click_b = parse("--decoder-type", "mimic2", "--mimic2-bg-centre", "--mimic2-reference", "--mimic2-sorter", "sides")
    assert (b.decoder_type, b.model_name, click_b) == ("mimic2", "mimic5", True)
    # mimic3 keeps its name and the free sorter; the sorter alone does not make mimic5
    c, _, _ = parse("--decoder-type", "mimic3")
    assert (c.model_name, c.mimic2_sorter) == ("mimic3", "free")
    d, _, _ = parse("--decoder-type", "mimic2", "--mimic2-bg-centre", "--mimic2-reference", "--mimic2-sorter", "sides",
                    "--mimic2-no-backaction")
    assert (d.model_name, d.mimic2_sorter) == ("mimic2", "sides")
    for argv in (("--decoder-type", "mimic3", "--mimic2-sorter", "sides"),
                 ("--decoder-type", "mimic5", "--mimic2-no-backaction"),
                 ("--decoder-type", "mimic2", "--mimic2-sorter", "sides")):
        try:
            parse(*argv)
            raise AssertionError(f"accepted {argv}")
        except SystemExit:
            pass
    # the decoder that the factory builds from the configuration of mimic5
    pairs = [list(p) for p in side_pairs(_fixed_bfnx_event_names(K))]
    model = make_model(seed=3, decoder_type=a.decoder_type, model_name=a.model_name,
                       mimic2_bg_centre=bool(a.mimic2_bg_centre), mimic2_reference=bool(a.mimic2_reference),
                       mimic2_backaction=click, mimic2_sorter=a.mimic2_sorter, mimic2_type_pairs=pairs)
    dec = model.decoder
    assert dec.bg_centre and dec.reference and dec.backaction and dec.sorter == "sides" and dec.n == 36
    marks, dt = random_stream(2, 49, seed=5)
    batch = {"input_times": dt[:, :48], "input_marks": marks[:, :48],
             "target_time": dt[:, 48], "target_marks": marks[:, 48]}
    with torch.no_grad():
        loss, _ = model.compute_loss(batch, torch.device("cpu"))
    assert bool(torch.isfinite(loss))


TESTS = [test_rate_law, test_closed_compensator, test_scan_matches_loop_and_carry, test_left_limits,
         test_loss_is_the_point_process_likelihood, test_gradients, test_gaps_need_their_own_precision,
         test_sampler_matches_likelihood, test_ogata_thinning_matches_inversion, test_sampler_scale_and_groups,
         test_streaming_evaluator_closed_form, test_train_defaults, test_centred_background,
         test_centred_rule_in_the_sampler, test_reference_amplitude, test_reference_amplitude_in_the_sampler,
         test_click_rule, test_click_rule_in_the_sampler, test_mimic3_name,
         test_sides_sorter, test_click_rule_sides, test_click_rule_in_the_sampler_sides, test_mimic5_name]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok  ", t.__name__)
    print(f"{len(TESTS)} tests passed")
