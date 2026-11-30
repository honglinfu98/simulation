"""Checks for the SS2P2 interference channel (ss2p2i_decoder.py) and the
per-gap quadrature compensator.

Run:  PYTHONPATH=. python3 tests/test_ss2p2i.py        (or pytest tests/test_ss2p2i.py)
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp

K = 62
MO_B, MO_A = 40, 41                 # sell / buy market order in the fixed vocabulary
LN2 = math.log(2.0)


def make_model(decoder_type="ss2p2i", mode="full", seed=0, memories=(2.0, 20.0, 200.0),
               cap=14.0, rate=40.0, quad=True, hidden=16, double=True, **extra):
    torch.manual_seed(seed)
    cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=hidden,
               decoder_type=decoder_type, s2p2_layers=2, s2p2_scan=True, s2p2_readout="output",
               ss2p2_wnorm_cap=cap, target_rate=rate, mark_head="categorical",
               intf_mode=mode, intf_memories=list(memories), intf_q0=0.06,
               intf_signed_fraction=0.2, quad_compensator=quad, quad_nodes=8, quad_nodes_eval=32,
               s2p2_consistent_query=True, count_untyped_arrivals=True)
    cfg.update(extra)
    model = create_volume_set_mtpp(K, cfg, torch.device("cpu"), use_volume=False)
    return model.double() if double else model


def random_stream(B, N, seed=0, rate=40.0, untyped=0.05, multi=0.05):
    g = torch.Generator().manual_seed(seed)
    dt = torch.empty(B, N, dtype=torch.float64).exponential_(rate, generator=g)
    dt[:, ::7] = dt[:, ::7] * 30.0                        # some long gaps
    dt[:, 5] = 0.0                                        # a shared timestamp
    types = torch.randint(0, K, (B, N), generator=g)
    types[:, ::3] = torch.where(torch.rand(B, (N + 2) // 3, generator=g) < 0.5, MO_A, MO_B)
    marks = F.one_hot(types, K).double()
    marks[torch.rand(B, N, generator=g) < untyped] = 0.0  # untyped arrivals: no mark
    extra = (torch.rand(B, N, generator=g) < multi).double().unsqueeze(-1) * \
        F.one_hot(torch.randint(0, K, (B, N), generator=g), K).double()
    marks = torch.where(marks.sum(-1, keepdim=True) > 0, (marks + extra).clamp(max=1.0), marks)
    return marks, dt


def test_worked_example():
    """Table 2 of the method: R = 1, memory 2 s, buy +0.5 / sell -0.5, abar = 0,
    backbone term 0, neutral rate 40, z_max = 14."""
    for mode, want in (("full", [48, 67, 95, 46, 41]), ("self", [48, 53, 56, 58, 42])):
        model = make_model(mode=mode, memories=(2.0,))
        dec = model.decoder
        with torch.no_grad():
            dec.rate_w.weight.zero_(); dec.rate_w.bias.zero_()          # w^T g + b = 0
            dec.mark[-1].weight.zero_(); dec.mark[-1].bias.zero_()      # uniform p  -> abar = 0
            dec.amp_raw.zero_()
            dec.amp_raw[MO_A, 0] = 0.5 / dec.alpha[0]
            dec.amp_raw[MO_B, 0] = -0.5 / dec.alpha[0]
        types = torch.tensor([[MO_A, MO_A, MO_A, MO_B]])
        marks = F.one_hot(types, K).double()
        ts = torch.tensor([[0.0, 0.5, 1.0, 1.5]], dtype=torch.float64)
        right, _ = dec.get_states_and_event_left_states(marks, ts)
        Z = right[0, 1:, -2].tolist(); D = right[0, 1:, -1].tolist()
        assert [round(z, 2) for z in Z] == [0.5, 0.89, 1.19, 0.43], Z
        assert [round(d, 2) for d in D] == [0.25, 0.40, 0.49, 0.55], D
        assert [round(z * z, 2) for z in Z] == [0.25, 0.79, 1.42, 0.18]
        # rate just after each event, then 2 s after the last one (t = 3.5 s)
        h_after = dec.hidden_from_right(right[:, 1:], torch.zeros(1, 4, 1, dtype=torch.float64))
        lam = dec.ground_intensity(h_after)[0, :, 0].tolist()
        h_late = dec.get_hidden_h(right, ts, torch.tensor([[3.5]], dtype=torch.float64))
        lam.append(float(dec.ground_intensity(h_late)[0, 0]))
        assert [round(x) for x in lam] == want, (mode, lam)
        assert abs(float(h_late[0, 0, -2]) - 0.16) < 0.005 and abs(float(h_late[0, 0, -1]) - 0.07) < 0.005


def test_scan_matches_loop_and_split():
    """Parallel scan == sequential recursion; q = D + I with I the pair sum of Eq. (9)."""
    model = make_model()
    dec = model.decoder
    with torch.no_grad():
        dec.amp_raw.copy_(torch.randn_like(dec.amp_raw) * 2.0)
    marks, dt = random_stream(3, 40, seed=1)
    ts = dt.cumsum(1)
    Z0 = torch.randn(3, dec.R, dtype=torch.float64) * 0.1
    D0 = torch.rand(3, dec.R, dtype=torch.float64) * 0.1
    L, H = dec.num_layers, dec.recurrent_hidden_size
    base = dec.init_state.detach().reshape(1, -1).expand(3, -1)
    old = torch.cat([base, Z0, D0], dim=1)
    right, left = dec.get_states_and_event_left_states(marks, ts, old_states=old)
    u_left = left[..., :H]
    J = dec._jumps(marks, u_left)
    omega = dec.omega.double()
    Z, D = Z0.clone(), D0.clone()
    for i in range(40):
        a = torch.exp(-omega * dt[:, i:i + 1])
        Z, D = Z * a, D * a * a
        assert torch.allclose(left[:, i, H:H + dec.R], Z, atol=1e-10)
        assert torch.allclose(left[:, i, H + dec.R:], D, atol=1e-10)
        Z, D = Z + J[:, i], D + J[:, i] ** 2
        assert torch.allclose(right[:, i + 1, -2 * dec.R:-dec.R], Z, atol=1e-10)
        assert torch.allclose(right[:, i + 1, -dec.R:], D, atol=1e-10)
    # untyped arrivals do not jump
    untyped = marks.sum(-1) == 0
    assert untyped.any() and float(J[untyped].abs().max()) == 0.0
    # self / cross split from a cold start: Z^2 = D + 2 sum_{i<j} J_i J_j e^{-omega(2t - t_i - t_j)}
    right0, _ = dec.get_states_and_event_left_states(marks, ts)
    t_end = ts[:, -1]
    cross = torch.zeros(3, dec.R, dtype=torch.float64)
    J0 = dec._jumps(marks, _[..., :H])
    for i in range(40):
        for j in range(i + 1, 40):
            cross += 2 * J0[:, i] * J0[:, j] * torch.exp(
                -omega * (2 * t_end - ts[:, i] - ts[:, j]).unsqueeze(-1))
    Zf, Df = right0[:, -1, -2 * dec.R:-dec.R], right0[:, -1, -dec.R:]
    assert torch.allclose(Zf ** 2, Df + cross, atol=1e-10)


def test_carry_equals_one_pass():
    """Windows chained through the carried state reproduce a single pass."""
    model = make_model()
    dec = model.decoder
    marks, dt = random_stream(2, 96, seed=2)
    L, H, E = dec.num_layers, dec.recurrent_hidden_size, dec.carry_extra_dim
    right_all, left_all = dec.get_states_and_event_left_states(marks, dt.cumsum(1))
    for form in ("tbptt", "packed"):
        old, lefts = None, []
        for s in range(0, 96, 32):
            r, l = dec.get_states_and_event_left_states(
                marks[:, s:s + 32], dt[:, s:s + 32].cumsum(1), old_states=old)
            lefts.append(l)
            packed = r[:, -1]
            old = packed if form == "packed" else torch.cat([packed[:, :L * H], packed[:, -E:]], dim=1)
        assert torch.allclose(torch.cat(lefts, dim=1), left_all, atol=1e-9), form
        assert torch.allclose(packed, right_all[:, -1], atol=1e-9), form


def test_query_path_equals_event_path():
    model = make_model()
    dec = model.decoder
    marks, dt = random_stream(2, 48, seed=3)
    ts = dt.cumsum(1)
    right, left = dec.get_states_and_event_left_states(marks, ts)
    # left limit at event i == state after event i-1 relaxed over dt_i
    h = dec.hidden_from_right(right[:, :-1], dt.unsqueeze(-1))[:, :, 0]
    assert torch.allclose(h, left, atol=1e-9)
    # timestamp lookup agrees with the direct form strictly inside gaps
    frac = torch.tensor([0.25, 0.7], dtype=torch.float64)
    inner = dt.unsqueeze(-1) * frac                                    # [B, N, 2]
    prev = torch.cat([torch.zeros(2, 1, dtype=torch.float64), ts[:, :-1]], dim=1)
    q = (prev.unsqueeze(-1) + inner)
    ok = (dt > 1e-9).unsqueeze(-1).expand_as(q)
    h1 = dec.hidden_from_right(right[:, :-1], inner)
    h2 = dec.get_hidden_h(right, ts, q.reshape(2, -1)).reshape(h1.shape)
    assert torch.allclose(h1[ok], h2[ok], atol=1e-9)
    lam_ev = dec.ground_intensity(left)
    assert torch.allclose(dec.ground_intensity(h), lam_ev, rtol=1e-9)


def _dense_reference(model, right, gaps):
    return model.gap_compensators(right, gaps, 256, 9.0)


def test_quadrature_accuracy():
    for mode in ("full", "self"):
        model = make_model(mode=mode, seed=4)
        dec = model.decoder
        with torch.no_grad():
            dec.amp_raw.mul_(6.0)                      # a channel large enough to matter
            dec.rate_w.weight.mul_(8.0)                # and a backbone term with fast transients
        marks, dt = random_stream(2, 64, seed=5)
        right, _ = dec.get_states_and_event_left_states(marks, dt.cumsum(1))
        ref = _dense_reference(model, right[:, :-1], dt)
        q8 = model.gap_compensators(right[:, :-1], dt, 8, 3.0)
        q32 = model.gap_compensators(right[:, :-1], dt, 32, 5.0)
        ok = dt > 0
        e8 = ((q8 - ref).abs() / ref.clamp_min(1e-12))[ok]
        e32 = ((q32 - ref).abs() / ref.clamp_min(1e-12))[ok]
        assert float(e8.max()) < 0.03 and abs(float((q8.sum() - ref.sum()) / ref.sum())) < 0.005, \
            (mode, float(e8.max()), float((q8.sum() - ref.sum()) / ref.sum()))
        assert float(e32.max()) < 1e-3, (mode, float(e32.max()))
        endpoint = (dt * dec.ground_intensity(_)).sum()
        assert float(q8[dt == 0].abs().max()) == 0.0
        print(f"  quadrature[{mode}]: 8 nodes max {float(e8.max()):.2e} "
              f"total {float((q8.sum() - ref.sum()) / ref.sum()):+.2e}; 32 nodes max {float(e32.max()):.2e}; "
              f"endpoint total {float((endpoint - ref.sum()) / ref.sum()):+.2e}")


def _batch(marks, dt):
    return {"input_times": dt[:, :-1], "input_marks": marks[:, :-1],
            "target_time": dt[:, -1], "target_marks": marks[:, -1]}


def test_timing_terms_do_not_train_the_mark_head():
    for mode in ("full", "self"):
        model = make_model(mode=mode, seed=6)
        model.train()
        model.set_loss_weight = 0.0                       # timing terms only
        marks, dt = random_stream(2, 33, seed=7)
        loss, _ = model.compute_loss(_batch(marks, dt), torch.device("cpu"))
        loss.backward()
        dec = model.decoder
        assert all(float(p.grad.abs().max()) == 0.0 for p in dec.mark.parameters()), mode
        assert float(dec.amp_raw.grad.abs().max()) > 0.0, mode
        assert float(dec.rate_w.weight.grad.abs().max()) > 0.0
        assert float(dec.input_projections[1].weight.grad.abs().max()) > 0.0
    # and the mark term alone does not reach the amplitudes or the rate head
    model = make_model(seed=6)
    model.train()
    model.time_loss_weight = 0.0
    loss, _ = model.compute_loss(_batch(*random_stream(2, 33, seed=7)), torch.device("cpu"))
    loss.backward()
    dec = model.decoder
    assert float(dec.amp_raw.grad.abs().max()) == 0.0
    assert float(dec.rate_w.weight.grad.abs().max()) == 0.0
    assert float(dec.mark[0].weight.grad.abs().max()) > 0.0


def test_ceiling_and_floor():
    model = make_model(seed=8)
    dec = model.decoder
    with torch.no_grad():
        dec.amp_raw.mul_(1e4)                             # absurd amplitudes
    marks, dt = random_stream(2, 64, seed=9)
    right, left = dec.get_states_and_event_left_states(marks, dt.cumsum(1))
    lam = dec.ground_intensity(left)
    lo, hi = dec.rate_bounds()
    assert torch.isfinite(lam).all() and float(lam.max()) <= hi * (1 + 1e-12) and float(lam.min()) > 0.0
    assert float(lam.max()) > 0.99 * hi                   # the cap is what binds
    assert abs(hi / (float(F.softplus(dec.raw_scale)) * LN2) - 20.2) < 0.05   # 20x the neutral rate at z_max = 14


def test_channel_off_equals_plain_ss2p2():
    """With the channel switched off the model is SS2P2 under the same
    training: identical loss to the plain decoder with the same weights."""
    full = make_model(seed=10)
    plain = make_model(decoder_type="ss2p2", seed=11)
    sd = {k: v for k, v in full.state_dict().items() if k in plain.state_dict()}
    assert set(sd) == set(plain.state_dict())
    plain.load_state_dict(sd)
    full.decoder.mode = "off"
    marks, dt = random_stream(2, 41, seed=12)
    for m in (full, plain):
        m.eval()
    with torch.no_grad():
        l_full, _ = full.compute_loss(_batch(marks, dt), torch.device("cpu"))
        l_plain, _ = plain.compute_loss(_batch(marks, dt), torch.device("cpu"))
    assert abs(float(l_full - l_plain)) < 1e-8 * max(1.0, abs(float(l_plain))), (float(l_full), float(l_plain))


def test_refactor_keeps_default_query_path():
    """get_hidden_h for a plain SS2P2 with the DEFAULT (held-input) query path
    still equals the previous implementation."""
    model = make_model(decoder_type="ss2p2", seed=13, s2p2_consistent_query=False, quad=False)
    dec = model.decoder
    assert not getattr(dec, "consistent_query_path", False)
    marks, dt = random_stream(2, 24, seed=14)
    ts = dt.cumsum(1)
    right = dec.get_states(marks, ts)
    q = (ts[:, -1:] * torch.rand(2, 50, dtype=torch.float64)).sort(dim=1).values
    got = dec.get_hidden_h(right, ts, q)

    B, M = q.shape                                         # previous implementation, verbatim
    idx = torch.searchsorted(ts.contiguous(), q.contiguous(), right=True).clamp(0, right.shape[1] - 1)
    top = right.gather(1, idx.unsqueeze(-1).expand(-1, -1, right.shape[-1]))
    ev = (idx - 1).clamp(0, ts.shape[1] - 1)
    prev = torch.where(idx > 0, ts.gather(1, ev), torch.zeros_like(q))
    d = (q - prev).clamp(min=0.0).reshape(B * M, 1)
    packed = top.reshape(B * M, -1)
    L, H = dec.num_layers, dec.recurrent_hidden_size
    xs = [packed[:, l * H:(l + 1) * H] for l in range(L)]
    helds = [packed[:, (L + j) * H:(L + j + 1) * H] for j in range(L - 1)]
    zero = packed.new_zeros((packed.shape[0], dec.channel_embedding_size))
    u_new = zero
    for layer in range(L):
        u_held = zero if layer == 0 else helds[layer - 1]
        x_tau = dec._evolve_layer(xs[layer], u_held, d, layer)
        u_new = dec._layer_output(x_tau, u_new, layer)
    assert torch.equal(got, u_new.reshape(B, M, -1))


def _ks_exp1(u):
    u = torch.sort(u.double()).values
    n = u.numel()
    cdf = 1.0 - torch.exp(-u)
    hi = torch.arange(1, n + 1, dtype=torch.float64) / n
    lo = torch.arange(0, n, dtype=torch.float64) / n
    return float(torch.maximum((hi - cdf).abs(), (cdf - lo).abs()).max())


def test_exact_thinning_matches_likelihood():
    """Streams drawn by the exact sampler are scored by the same model with
    Exp(1) compensator masses (time-rescaling), their marks follow the mark
    head (cross terms average to zero, Proposition 3), and no rate exceeds
    the ceiling.  Ties the sampler, the carried channel state and the
    likelihood together."""
    from volume_set_mtpp.evaluation import stylized_facts as sf
    dev = torch.device("cpu")
    for mode in ("full", "self"):
        model = make_model(mode=mode, seed=21, cap=4.0, rate=30.0, double=False, memories=(0.5, 2.0, 8.0))
        model.eval()
        dec = model.decoder
        with torch.no_grad():
            dec.amp_raw.mul_(4.0)
            dec.amp_raw.add_(0.5 * torch.randn_like(dec.amp_raw))      # every type carries amplitude
            dec.rate_w.weight.mul_(4.0)
        n, T = 48, 25.0
        L, H, E = dec.num_layers, dec.recurrent_hidden_size, dec.carry_extra_dim
        init = torch.cat([dec.init_state.detach().reshape(1, -1).expand(n, -1), torch.zeros(n, E)], dim=1)
        with torch.no_grad():       # packed form of a cold state: run one neutral untyped arrival at dt = 0
            packed0 = dec.get_states_and_event_left_states(
                torch.zeros(n, 1, K), torch.zeros(n, 1), old_states=init)[0][:, -1]
        marks, dt, cum = sf.simulate_stream_thinning_exact(
            model, None, dev, 0, n, seed=5, duration=T, init_packed=packed0)
        st = dict(sf.LAST_THINNING_STATS)
        assert st["max_rate_over_ceiling"] <= 1.0 + 1e-6
        us, n_ev = [], 0
        with torch.no_grad():
            for i in range(n):
                keep = cum[i] <= T
                m = torch.from_numpy(marks[i][keep]).float().unsqueeze(0)
                d = torch.from_numpy(dt[i][keep]).float().unsqueeze(0)
                assert float(m.sum(-1).min()) == 1.0                   # one type per simulated arrival
                right, _ = dec.get_states_and_event_left_states(m, d.cumsum(1), old_states=packed0[i:i + 1])
                us.append(model.gap_compensators(right[:, :-1], d, 48, 6.0).reshape(-1))
                n_ev += int(keep.sum())
        u = torch.cat(us)
        ks = _ks_exp1(u)
        se = 1.0 / math.sqrt(u.numel())
        assert abs(float(u.mean()) - 1.0) < 4 * se, (mode, float(u.mean()), se)
        assert ks < 1.63 / math.sqrt(u.numel()), (mode, ks, 1.63 / math.sqrt(u.numel()))   # 1% level
        ratio = st["sim_cross_over_self"]
        assert abs(ratio[0]) < 0.2, (mode, ratio)                      # fast channel: many independent stretches
        print(f"  thinning[{mode}]: {n_ev} arrivals, rate {n_ev / (n * T):.1f}/s, accept {st['accept_rate']:.3f}, "
              f"mean u {float(u.mean()):.4f}, KS {ks:.4f} (1% crit {1.63 / math.sqrt(u.numel()):.4f}), "
              f"cross/self {[round(r, 3) for r in ratio]}")


def test_burn_in_is_the_tail_of_a_longer_rollout():
    """burn_in = B, duration = T returns exactly the arrivals a (B + T)-second
    rollout with the same seed has in (B, B + T], on a clock re-zeroed at B."""
    import contextlib, io
    from volume_set_mtpp.evaluation import stylized_facts as sf
    import numpy as np
    dev = torch.device("cpu")
    model = make_model(mode="full", seed=31, cap=4.0, rate=30.0, double=False, memories=(0.5, 2.0, 8.0))
    model.eval()
    dec = model.decoder
    with torch.no_grad():
        dec.amp_raw.mul_(3.0)
    n, B, T = 6, 4.0, 6.0
    init = torch.cat([dec.init_state.detach().reshape(1, -1).expand(n, -1), torch.zeros(n, dec.carry_extra_dim)], dim=1)
    with torch.no_grad():
        packed0 = dec.get_states_and_event_left_states(torch.zeros(n, 1, K), torch.zeros(n, 1), old_states=init)[0][:, -1]
    with contextlib.redirect_stdout(io.StringIO()):
        m1, d1, c1 = sf.simulate_stream_thinning_exact(model, None, dev, 0, n, seed=9, duration=B + T, init_packed=packed0)
        m2, d2, c2 = sf.simulate_stream_thinning_exact(model, None, dev, 0, n, seed=9, duration=T, init_packed=packed0, burn_in=B)
    st = dict(sf.LAST_THINNING_STATS)
    total = 0
    for i in range(n):
        a = (c1[i] > B) & (c1[i] <= B + T)
        b = c2[i] <= T
        assert a.sum() == b.sum() and a.sum() > 20
        assert np.allclose(c1[i][a] - B, c2[i][b], atol=1e-9)
        assert (m1[i][a] == m2[i][b]).all()
        assert abs(d2[i][0] - c2[i][0]) < 1e-12              # first gap counts from the window start
        total += int(b.sum())
    assert abs(st["rate"] - total / (n * T)) < 1e-9 and st["burn_in"] == B


def test_train_defaults_follow_the_decoder():
    """train.py: --decoder-type ss2p2i alone gives the likelihood and the cap
    of the method (per-gap quadrature, every arrival counted, z_max = 14); a
    flag on the command line wins; other decoders keep the original defaults."""
    from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults

    def parse(*argv):
        args = build_parser().parse_args(list(argv))
        filled = resolve_decoder_defaults(args)
        return (args.compensator, args.count_untyped, args.ss2p2_wnorm_cap), filled

    names = ["compensator", "count_untyped", "ss2p2_wnorm_cap"]
    assert parse("--decoder-type", "ss2p2i") == (("quadrature", True, 14.0), names)
    assert parse("--decoder-type", "ss2p2i", "--intf-mode", "self")[0] == ("quadrature", True, 14.0)
    for other in ("ss2p2", "s2p2", "hawkes"):
        assert parse("--decoder-type", other) == (("endpoint", False, 6.0), names), other
    assert parse()[0] == ("endpoint", False, 6.0)
    # explicit values are kept, for either decoder
    assert parse("--decoder-type", "ss2p2i", "--compensator", "endpoint", "--no-count-untyped",
                 "--ss2p2-wnorm-cap", "8") == (("endpoint", False, 8.0), [])
    assert parse("--decoder-type", "ss2p2", "--compensator", "quadrature", "--count-untyped",
                 "--ss2p2-wnorm-cap", "9") == (("quadrature", True, 9.0), [])
    # the Monte Carlo compensator cannot be combined with the per-gap rule
    assert parse("--decoder-type", "ss2p2i", "--mc-compensator")[0] == ("endpoint", True, 14.0)


def test_streaming_lanes_match_one_lane():
    """genuine_eval.streaming_metrics with lanes: the test zones cut into
    segments that are scored side by side give the scores of the walk with
    one lane per zone, for the interference decoder and for plain SS2P2 (whose
    carried state has another form).  Segments started cold do not."""
    import contextlib, io
    from types import SimpleNamespace
    import numpy as np
    from volume_set_mtpp.evaluation.genuine_eval import streaming_metrics
    dev = torch.device("cpu")
    marks, dt = random_stream(1, 1500, seed=3)
    marks, dt = marks[0].float(), dt[0].float()
    zones = [(0, 830), (830, 1500)]                       # two test files of unequal length
    sums = ("nll_sum", "time_nll_sum", "dt_err_sum", "logdt_err_sum")
    for decoder_type in ("ss2p2i", "ss2p2"):
        model = make_model(decoder_type=decoder_type, seed=41, cap=6.0, double=False,
                           memories=(0.002, 2.0, 200.0))
        model.eval()
        if decoder_type == "ss2p2i":
            with torch.no_grad():
                model.decoder.amp_raw.mul_(3.0)

        def run(zs, lanes=0, max_chunks=0):
            ds = SimpleNamespace(zones=list(zs), time_deltas=dt, marks=marks)
            with contextlib.redirect_stdout(io.StringIO()):
                return streaming_metrics(model, ds, 1, dev, 6.0, 16, chunk_events=32,
                                         dt_grid_min=1e-4, lanes=lanes, max_chunks=max_chunks)

        one = run(zones)
        assert one["lanes"] == 2 and one["n_ev"] > 1300
        for lanes in (7, 16, 1000):                       # 1000: one chunk per lane
            many = run(zones, lanes=lanes)
            assert many["lanes"] > 2 and many["n_ev"] == one["n_ev"] and many["correct"] == one["correct"]
            for k in sums:
                assert abs(many[k] - one[k]) < 1e-5 * abs(one[k]), (decoder_type, lanes, k, many[k], one[k])
            assert np.allclose(np.sort(many["u"]), np.sort(one["u"]), rtol=1e-4, atol=1e-6)
        # the check has power: the same segments started from a cold state score differently
        cold = run([(0, 416), (416, 830), (830, 1150), (1150, 1500)])
        assert cold["n_ev"] == one["n_ev"]
        assert abs(cold["time_nll_sum"] - one["time_nll_sum"]) > 1e-3 * abs(one["time_nll_sum"]), decoder_type
        # a short stretch, as the check on a real checkpoint uses it
        a, b = run(zones, max_chunks=9), run(zones, lanes=6, max_chunks=9)
        assert a["n_ev"] == b["n_ev"] < one["n_ev"] and b["lanes"] > 2
        assert abs(a["time_nll_sum"] - b["time_nll_sum"]) < 1e-5 * abs(a["time_nll_sum"])


def test_rollout_groups_are_blocks_of_one_batch():
    """groups = G in the exact sampler (several rollout seeds drawn in one
    batch): G blocks of rows from the same starting states.  The statistics of
    a block are those of its rows, the blocks pool to the batch statistics,
    and the blocks are different rollouts."""
    import contextlib, io
    from volume_set_mtpp.evaluation import stylized_facts as sf
    dev = torch.device("cpu")
    model = make_model(mode="full", seed=31, cap=4.0, rate=30.0, double=False, memories=(0.5, 2.0, 8.0))
    model.eval()
    dec = model.decoder
    with torch.no_grad():
        dec.amp_raw.mul_(3.0)
    per, G, B, T = 5, 3, 3.0, 8.0
    init = torch.cat([dec.init_state.detach().reshape(1, -1).expand(per, -1), torch.zeros(per, dec.carry_extra_dim)], dim=1)
    with torch.no_grad():
        packed0 = dec.get_states_and_event_left_states(torch.zeros(per, 1, K), torch.zeros(per, 1), old_states=init)[0][:, -1]
    with contextlib.redirect_stdout(io.StringIO()):
        m, d, c = sf.simulate_stream_thinning_exact(model, None, dev, 0, per * G, seed=9, duration=T,
                                                    init_packed=packed0.repeat(G, 1), burn_in=B, groups=G)
    st, gs = dict(sf.LAST_THINNING_STATS), [dict(g) for g in sf.LAST_THINNING_GROUP_STATS]
    assert len(gs) == G and st["n_seq"] == per * G
    counts = [(c[i] <= T).sum() for i in range(per * G)]
    for g in range(G):
        n_g = int(sum(counts[g * per:(g + 1) * per]))         # arrivals inside the measured window
        assert gs[g]["n_seq"] == per and n_g > 50
        assert abs(gs[g]["rate"] - n_g / (per * T)) < 1e-9
        # "arrivals" also counts the arrival that carries a sequence past the window
        assert n_g <= gs[g]["arrivals"] <= n_g + per
    assert sum(g["arrivals"] for g in gs) == st["arrivals"]
    assert sum(g["gaps_over_200_proposals"] for g in gs) == st["gaps_over_200_proposals"]
    for r in range(dec.R):                                # batch average lies between the block averages
        vals = [g["sim_z2"][r] for g in gs]
        assert min(vals) - 1e-12 <= st["sim_z2"][r] <= max(vals) + 1e-12
    for i in range(per):                                  # same start, different draws
        assert abs(c[i][0] - c[per + i][0]) > 1e-9 and abs(c[i][0] - c[2 * per + i][0]) > 1e-9
    with contextlib.redirect_stdout(io.StringIO()):
        sf.simulate_stream_thinning_exact(model, None, dev, 0, per, seed=9, duration=T, init_packed=packed0)
    assert sf.LAST_THINNING_GROUP_STATS == []             # one group: no per-block entries
    try:
        sf.simulate_stream_thinning_exact(model, None, dev, 0, per * G, seed=9, duration=T,
                                          init_packed=packed0.repeat(G, 1), groups=4)
    except ValueError:
        pass
    else:
        raise AssertionError("15 sequences in 4 groups must be refused")


TESTS = [test_worked_example, test_scan_matches_loop_and_split, test_carry_equals_one_pass,
         test_query_path_equals_event_path, test_quadrature_accuracy,
         test_timing_terms_do_not_train_the_mark_head, test_ceiling_and_floor,
         test_channel_off_equals_plain_ss2p2, test_refactor_keeps_default_query_path,
         test_exact_thinning_matches_likelihood, test_burn_in_is_the_tail_of_a_longer_rollout,
         test_streaming_lanes_match_one_lane, test_rollout_groups_are_blocks_of_one_batch,
         test_train_defaults_follow_the_decoder]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok  ", t.__name__)
    print(f"{len(TESTS)} tests passed")
