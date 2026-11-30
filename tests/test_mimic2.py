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


TESTS = [test_rate_law, test_closed_compensator, test_scan_matches_loop_and_carry, test_left_limits,
         test_loss_is_the_point_process_likelihood, test_gradients, test_gaps_need_their_own_precision,
         test_sampler_matches_likelihood, test_ogata_thinning_matches_inversion, test_sampler_scale_and_groups,
         test_streaming_evaluator_closed_form, test_train_defaults, test_centred_background,
         test_centred_rule_in_the_sampler]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok  ", t.__name__)
    print(f"{len(TESTS)} tests passed")
