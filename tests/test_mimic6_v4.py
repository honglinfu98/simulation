"""Checks for mimic6_v4 (mimic6_v4_decoder.py): mimic6_exact with the kick as a
drive pulse (a rotation), several paths of clicked emitters in the streaming
evaluator, and a LEARNED number of emitters (the gain s is a parameter, round(s)
emitters are stored, each with the weight s / round(s)).

Its own checks: the pulse against the matrix exponential of a drive, its limits
(ground state, small kicks), the mixture over paths against the exact sum over
every path, the evaluator with several paths, the learned gain (its gradient,
the count that follows it, the carried states, train.py's loop while the count
moves, a rollout at kappa), one stored emitter against mimic6 at any gain, the
defaults of train.py.  Then the checks of tests/test_mimic6_exact.py that do
not depend on the form of the kick, run with this decoder AND a weight that is
not 1 (the gain 3 % above the count): every path against the operators of the
emitters (with the unitary of the pulse), the gradient of a drawn path against
autograd through a plain loop (with the rotation written from its angle, the
gain included), the drawn emitter, carried state, single precision, the
aggregates and the bound, the sampler, kappa, the evaluator, training and
train.py's loops.

Run:  PYTHONPATH=. python3 tests/test_mimic6_v4.py     (or pytest tests/test_mimic6_v4.py)
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mimic6 as t6                                             # noqa: E402
import test_mimic6_exact as tx                                       # noqa: E402

from volume_set_mtpp.models.mimic6_exact_decoder import Mimic6ExactDecoder  # noqa: E402
from volume_set_mtpp.models.mimic6_v4_decoder import Mimic6V4Decoder        # noqa: E402

K = t6.K
CPU = torch.device("cpu")


SHIFT = 0.03                         # the shared checks run with the gain exp(SHIFT) times the count


class as_v4:
    """The helpers of test_mimic6_exact build mimic6_v4 inside this block; with `shift` the
    learned gain is exp(shift) times the count, so every stored emitter has that weight."""

    def __init__(self, shift: float = 0.0):
        self.shift = float(shift)

    def __enter__(self):
        self.old = (tx.DECODER_TYPE, tx.GAIN_SHIFT)
        tx.DECODER_TYPE, tx.GAIN_SHIFT = "mimic6_v4", self.shift

    def __exit__(self, *exc):
        tx.DECODER_TYPE, tx.GAIN_SHIFT = self.old


def make_v4(**kw):
    with as_v4():
        return tx.make_exact(**kw)


# --------------------------------------------------------------------------- the pulse
@torch.no_grad()
def test_the_pulse_is_the_rotation_of_a_drive():
    """V5 is exp(theta (|k><0| - |0><k|) / |k|) with theta = arctan |k|_S in an orthonormal
    basis of the emitter: it keeps the norm at every size of the kick, gives (1, k) / sqrt(1 +
    |k|^2) from the ground state (as the added kick of mimic6_exact does after its scaling),
    and differs from the added kick in second order for an excited emitter."""
    from scipy.linalg import expm
    dec = make_v4(seed=1, emitters=3, kick=3.0, mimic6_memories=[1e-3, 0.05, 2.0]).decoder
    assert isinstance(dec, Mimic6V4Decoder) and dec.pulse and dec.model_tag == "mimic6_v4"
    Kc, M = 3, dec.M
    op = t6._operators(dec, colours=Kc)
    S = dec.overlap
    gen = torch.Generator().manual_seed(2)
    for scale in (1e-3, 0.3, 4.0, 60.0):
        g = torch.randn(2, 3, generator=gen, dtype=torch.float64)
        psi = torch.zeros(2, 3, K, M, dtype=torch.float64)
        psi[:, :, :Kc] = torch.randn(2, 3, Kc, M, generator=gen, dtype=torch.float64) * 0.7
        k = torch.zeros(2, K, M, dtype=torch.float64)
        k[:, :Kc] = torch.randn(2, Kc, M, generator=gen, dtype=torch.float64) * scale
        g2, psi2 = dec.pulse_states(g, psi, k, S)
        n0 = g * g + torch.einsum("bscm,mn,bscn->bs", psi, S, psi)
        n1 = g2 * g2 + torch.einsum("bscm,mn,bscn->bs", psi2, S, psi2)
        assert torch.allclose(n1, n0, rtol=1e-11), (scale, n1, n0)
        for b in range(2):
            kp = op.to_phys(0.0, k[b, :Kc].numpy())
            kap = float(np.linalg.norm(kp))
            assert abs(kap ** 2 - float((k[b] @ S * k[b]).sum())) < 1e-10 * (1.0 + kap ** 2)     # the S metric
            Gf = np.zeros((len(kp), len(kp)))
            Gf[:, 0] = kp / kap
            Gf[0, :] = -kp / kap
            U = expm(math.atan(kap) * Gf)
            for i in range(3):
                v = op.to_phys(float(g[b, i]), psi[b, i, :Kc].numpy())
                got = op.to_phys(float(g2[b, i]), psi2[b, i, :Kc].numpy())
                assert np.abs(U @ v - got).max() < 1e-10 * (1.0 + np.abs(v).max()), (scale, b, i)
        # the ground state: the added kick of mimic6_exact, scaled to unit norm
        one, zero = torch.ones(2, 3, dtype=torch.float64), torch.zeros_like(psi)
        g3, psi3 = dec.pulse_states(one, zero, k, S)
        nrm = torch.sqrt(1.0 + (k @ S * k).sum(dim=(1, 2))).view(2, 1)
        assert torch.allclose(g3, one / nrm, rtol=1e-12)
        assert torch.allclose(psi3, (k / nrm.view(2, 1, 1)).unsqueeze(1).expand_as(psi3), rtol=1e-12, atol=1e-300)
    # an excited emitter and a small kick: psi + g k up to second order, g moves by -<k, psi>_S
    g = torch.randn(1, 3, generator=gen, dtype=torch.float64)
    psi = torch.randn(1, 3, K, M, generator=gen, dtype=torch.float64) * 0.7
    k = torch.randn(1, K, M, generator=gen, dtype=torch.float64)
    errs = []
    for eps in (1e-2, 1e-3):
        g2, psi2 = dec.pulse_states(g, psi, eps * k, S)
        a = torch.einsum("bscm,cn,nm->bs", psi, eps * k[0], S)
        errs.append((float((psi2 - psi - g.view(1, 3, 1, 1) * eps * k).abs().max()), float((g2 - (g - a)).abs().max())))
    assert errs[1][0] < 0.02 * errs[0][0] and errs[1][1] < 0.02 * errs[0][1], errs          # both fall as eps^2
    # no kick: nothing moves
    g2, psi2 = dec.pulse_states(g, psi, torch.zeros_like(k), S)
    assert torch.equal(g2, g) and torch.equal(psi2, psi)


@torch.no_grad()
def test_without_kicks_it_is_mimic6_exact():
    """V1-V4 are X1-X4: with the tables at zero the two decoders give the same rates,
    compensators and carried rows along the same path; with kicks they differ."""
    v4 = make_v4(seed=3, emitters=4, kick=3.0)
    ex = tx.make_exact(seed=3, emitters=4, kick=3.0)
    assert abs(v4.decoder.weight() - 1.0) < 1e-6 and abs(float(v4.decoder.gain()) - 4.0) < 1e-5     # the gain starts at the count
    with torch.no_grad():
        v4.decoder.log_gain.fill_(math.log(4.0))             # exactly the count (the start is stored in float32)
    ex.load_state_dict({k: v for k, v in v4.state_dict().items() if "log_gain" not in k})
    marks, dt = t6.random_stream(2, 25, seed=5)
    torch.manual_seed(0)
    a = v4.decoder.window_terms(marks, dt)
    b = ex.decoder.window_terms(marks, dt, labels=a.labels)
    assert float((a.rates - b.rates).abs().max()) > 1e-6 * float(a.rates.abs().max())       # the kicks differ
    for m in (v4, ex):
        m.decoder.amp_raw.zero_()
        m.decoder.bg_table.zero_()
    a = v4.decoder.window_terms(marks, dt)
    b = ex.decoder.window_terms(marks, dt, labels=a.labels)
    assert torch.allclose(a.rates, b.rates, rtol=1e-12) and torch.allclose(a.comp, b.comp, rtol=1e-12, atol=1e-15)
    assert torch.allclose(a.carry, b.carry)


# --------------------------------------------------------------------------- several paths
@torch.no_grad()
def test_the_mixture_over_paths_tends_to_the_exact_likelihood():
    """With P paths the sum of the mixture's log densities is log mean w over the paths (an
    identity), and it agrees with the log of the exact likelihood, the sum of the joint
    densities of the record and every one of the s^N paths, within its sampling error."""
    from volume_set_mtpp.evaluation.genuine_eval import _path_mixture, _systematic
    s, Kc, N, P = 2, 3, 6, 4000
    with as_v4(SHIFT):
        model, marks, dt, types, carry, g0, psi0 = tx._path_setup(s, Kc, N, seed=21)
    dec = model.decoder
    assert abs(dec.weight() - math.exp(SHIFT)) < 1e-6 and dec.emitters == s
    exact = 0.0
    for path in itertools.product(range(s), repeat=N):
        out = dec.window_terms(marks, dt, carry, labels=torch.tensor([path]))
        exact += math.exp(-float(out.nll) + float(out.logq))
    torch.manual_seed(4)
    out = dec.window_terms(marks.expand(P, -1, -1), dt.expand(P, -1), carry.expand(P, -1))
    valid = torch.ones(1, N, dtype=torch.bool)
    mx = _path_mixture(out, marks, valid, P, True)
    est = float((mx.log_time + mx.log_mark.gather(-1, types.unsqueeze(-1)).squeeze(-1)).sum())
    lme = float(torch.logsumexp(mx.tot, dim=1) - math.log(P))
    assert abs(est - lme) < 1e-9 * max(1.0, abs(lme)), (est, lme)
    assert torch.allclose(mx.tot[0], -out.nll, rtol=1e-10)                    # a chunk's log w along every path
    wn = torch.exp(mx.tot[0] - mx.tot[0].max())
    se = float(wn.std() / wn.mean()) / math.sqrt(P)
    assert se > 1e-5                                                           # the paths do differ
    assert abs(lme - math.log(exact)) < 5.0 * se + 1e-9, (lme, math.log(exact), se)
    assert float(mx.tot.mean()) <= lme + 1e-12                                 # one path loses on average
    # before the first arrival the paths are the same state: the mixture is any one of them
    assert abs(float(mx.u[0, 0]) - float(out.comp[0, 0])) < 1e-10
    assert abs(float(mx.log_mark[0, 0].exp().sum()) - 1.0) < 1e-10
    # resampling keeps the weights in expectation
    w = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.97, 0.01, 0.01, 0.01]], dtype=torch.float64)
    torch.manual_seed(1)
    cnt = torch.zeros(2, 4)
    for _ in range(4000):
        idx = _systematic(w)
        assert idx.shape == (2, 4) and int(idx.min()) >= 0 and int(idx.max()) <= 3
        cnt += F.one_hot(idx, 4).sum(dim=1)
    assert float((cnt / 16000.0 - w.float()).abs().max()) < 0.01


def test_the_evaluator_follows_several_paths():
    """genuine_eval's streaming metrics with P paths per zone: every arrival is scored once,
    the sum of the reported log densities is the particle filter's log-likelihood (the mean
    log w of the paths plus the gap it reports), the gap is not negative, and one path gives
    the walk of mimic6_exact."""
    from volume_set_mtpp.evaluation.genuine_eval import streaming_metrics, _ks_vs_exp1
    model = make_v4(seed=15, emitters=10, kick=2.5, double=False, single=True, mimic6_time_quantum=0.0, mimic6_paths=6)
    dec = model.decoder
    assert dec.eval_paths == 6
    model.eval()
    with as_v4():
        (marks, dts, cum), stats = tx._simulate(model, 1, 40.0, seed=7)
    assert stats["model"] == "mimic6_v4"
    keep = cum[0] <= 40.0
    td = torch.as_tensor(dts[0][keep]).float()
    mk = torch.as_tensor(marks[0][keep]).float()

    class DS:
        time_deltas, marks, zones = td, mk, [(0, int(td.numel()))]
    torch.manual_seed(3)
    a = streaming_metrics(model, DS, 1, CPU, 60.0, 64, chunk_events=128)
    assert a["n_ev"] == int(td.numel()) and a["paths"] == 6 and a["lanes"] == 6
    assert abs(a["u"].mean() - 1.0) < 0.1 and _ks_vs_exp1(a["u"]) < 0.08, (a["u"].mean(), _ks_vs_exp1(a["u"]))
    assert a["path_gap_per_chunk"] >= -1e-9 and a["path_sd_per_chunk"] > 0.0
    total = a["nll_sum"] + a["time_nll_sum"]
    assert abs(total - (a["path_one_path_nll_sum"] - a["path_gap_sum"])) < 1e-6 * abs(total), (total, a)
    torch.manual_seed(3)
    one = streaming_metrics(model, DS, 1, CPU, 60.0, 64, chunk_events=128, paths=1)
    assert one["paths"] == 1 and one["lanes"] == 1 and "path_gap_per_chunk" not in one
    # One drawn path against the mean over the filter's paths of the same sum (the total plus the gap).
    # The two differ by the spread between paths, sd per chunk x sqrt(chunks): a few nats whatever the
    # size of the total.  The total is the mark part plus the time part, of opposite signs, and can be
    # near 0, so a bound relative to it passes or fails by the draw (the former 2 % failed on the
    # cluster, whose simulated stream differs from the local one, and for 15 of 60 local pairs of a
    # stream seed and a path seed; over those pairs the largest ratio to the spread was 2.8).
    one_total = one["nll_sum"] + one["time_nll_sum"]
    spread = a["path_sd_per_chunk"] * math.sqrt(a["path_chunks"])
    assert abs(one_total - a["path_one_path_nll_sum"]) < 6.0 * spread, (one_total, a["path_one_path_nll_sum"], spread)


def test_train_defaults_and_name():
    """train.py: --decoder-type mimic6_v4 gives the closed-form compensator, every arrival, the
    model name mimic6_v4 and eight paths in the evaluator; the decoder is mimic6_exact with
    the pulse, the same count of emitters and the same starting scales."""
    from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults, ENSEMBLE_DECODERS
    a = build_parser().parse_args(["--decoder-type", "mimic6_v4"])
    filled = resolve_decoder_defaults(a)
    assert (a.decoder_type, a.model_name, a.compensator, a.count_untyped) == ("mimic6_v4", "mimic6_v4", "closed", True)
    assert "compensator" in filled and a.mimic6_paths == 8 and "mimic6_v4" in ENSEMBLE_DECODERS
    assert a.mimic6_gain_cap == 4.0
    v4 = make_v4(seed=2, emitters=0).decoder
    ex = tx.make_exact(seed=2, emitters=0).decoder
    assert isinstance(v4, Mimic6V4Decoder) and isinstance(v4, Mimic6ExactDecoder) and not isinstance(ex, Mimic6V4Decoder)
    assert v4.pulse and not ex.pulse and v4.is_mimic6_exact and v4.ensemble_window and not v4.is_mimic6
    assert (v4.eval_paths, ex.eval_paths) == (8, 1) and (v4.model_tag, ex.model_tag) == ("mimic6_v4", "mimic6_exact")
    assert v4.emitters == ex.emitters and torch.equal(v4.alpha, ex.alpha) and torch.equal(v4.log_ref0, ex.log_ref0)
    assert make_v4(seed=2, emitters=5, mimic6_paths=3).decoder.eval_paths == 3
    # the number of emitters: a parameter here (the gain of mimic6), a count in mimic6_exact
    assert v4.learn_gain and not ex.learn_gain
    assert set(n for n, _ in v4.named_parameters()) - set(n for n, _ in ex.named_parameters()) == {"log_gain"}
    assert v4.log_gain.requires_grad and abs(float(v4.gain()) - v4.emitters) < 1e-3 * v4.emitters
    assert v4.max_emitters == 4 * v4.emitters and v4.init_scales["gain_learned"] is True
    assert make_v4(seed=2, emitters=5, mimic6_gain_cap=1.5).decoder.max_emitters == 8
    assert abs(v4.rate_bounds()[0] - ex.rate_bounds()[0]) < 1e-3 * ex.rate_bounds()[0]      # the same starting rates


# --------------------------------------------------------------------------- the learned number of emitters
def test_the_gain_is_learned():
    """log_gain is a parameter.  The stored emitters carry the weight s / N, which multiplies
    every rate and every compensator; the gradient of the loss in log s is the mean over the
    lanes of (compensator - arrivals counted), and it is the finite difference of -log w along
    the same path of clicked emitters."""
    model = make_v4(seed=31, emitters=3, kick=3.0, mimic6_memories=[1e-3, 0.05, 2.0])
    dec = model.decoder
    assert "decoder.log_gain" in [n for n, p in model.named_parameters() if p.requires_grad]
    lg0 = math.log(3.3)
    with torch.no_grad():
        dec.log_gain.fill_(lg0)
    model.train()
    assert dec.emitters == 3 and abs(dec.weight() - 1.1) < 1e-12
    marks, dt = t6.random_stream(3, 14, seed=7)
    model.zero_grad()
    loss, _ = model.compute_loss(tx.batch64(marks, dt), CPU)
    loss.backward()
    grad = float(dec.log_gain.grad)
    labels = dec._last_labels
    args = dict(target_gap=dt[:, -1], target_marks=marks[:, -1], labels=labels)

    def nll_at(lg, weightless=False):
        with torch.no_grad():
            dec.log_gain.fill_(lg)
            return dec.window_terms(marks[:, :-1], dt[:, :-1], **args)

    out = nll_at(lg0)
    assert abs(float(out.nll.mean()) - float(loss)) < 1e-10 * max(1.0, abs(float(loss)))
    want = float((out.survival + out.target_comp - marks.shape[1]).mean())      # every row is counted in log lambda
    assert abs(grad - want) < 1e-9 * max(1.0, abs(want)), (grad, want)
    h = 1e-5
    fd = (float(nll_at(lg0 + h).nll.mean()) - float(nll_at(lg0 - h).nll.mean())) / (2.0 * h)
    assert abs(fd - grad) < 1e-6 * max(1.0, abs(grad)), (fd, grad)
    assert abs(grad) > 1e-3                                                      # the stream is not at its stationary count
    # the weight is a factor of the rates and of the compensators, and leaves the marks and the path law alone
    one = nll_at(math.log(3.0))
    assert torch.allclose(out.rates, 1.1 * one.rates, rtol=1e-12) and torch.allclose(out.comp, 1.1 * one.comp, rtol=1e-12)
    assert torch.allclose(out.log_mark, one.log_mark, rtol=1e-12) and torch.allclose(out.logq, one.logq, rtol=1e-12)
    assert torch.allclose(out.carry, one.carry)


@torch.no_grad()
def test_one_stored_emitter_is_mimic6_at_any_gain():
    """V0-V4 with ONE stored emitter of weight s, and the added kick in place of the pulse, are
    the rules of mimic6 at gain s: its rates, its compensators and its loss (where mimic6's
    floors of g(u) and of the click factor do not act)."""
    v4 = make_v4(seed=1, emitters=1, kick=3.0)
    dec = v4.decoder
    dec.pulse = False                                       # the kick of mimic6 and mimic6_exact
    dec.max_emitters = 1                                    # the count stays 1 whatever the gain
    dec.log_gain.fill_(math.log(5.3))
    v4.eval()
    assert dec.emitters == 1 and abs(dec.weight() - 5.3) < 1e-12 and abs(float(dec.gain()) - 5.3) < 1e-12
    m6 = t6.make_model(seed=1, kick=3.0)
    d6 = m6.decoder
    res = m6.load_state_dict({k: v for k, v in v4.state_dict().items() if "n_emitters" not in k}, strict=False)
    assert not res.missing_keys and not res.unexpected_keys, res
    assert abs(float(d6.gain()) - 5.3) < 1e-12
    marks, dt = t6.random_stream(3, 40, seed=2)
    out = dec.window_terms(marks, dt)
    right, left = t6.states_of(m6, marks, dt)
    rates6 = d6.gain() * d6.field_type_rates(left[..., -d6.n:].double())
    comp6 = d6.closed_gap_compensators(right[:, :-1], dt)
    assert torch.allclose(out.rates, rates6, rtol=1e-8, atol=1e-12)
    assert torch.allclose(out.comp, comp6, rtol=1e-8, atol=1e-12)
    l_v4, _ = v4.compute_loss(tx.batch64(marks, dt), CPU)
    l_6, _ = m6.compute_loss(tx.batch64(marks, dt), CPU)
    assert abs(float(l_v4) - float(l_6)) < 1e-5 * abs(float(l_6)), (float(l_v4), float(l_6))


def test_the_count_follows_the_gain():
    """N = round(s): when the module changes between training and evaluation and before every
    training window, never inside an evaluation; at least 1 and at most max_emitters.  A
    training window resizes a state carried with another count; a checkpoint carries the count;
    train.py's TBPTT epoch runs while the count moves from batch to batch."""
    import contextlib
    import io
    from volume_set_mtpp.training.train import train_epoch_tbptt, evaluate_stateful
    model = make_v4(seed=33, emitters=6, kick=2.0, double=False, single=True)
    dec = model.decoder
    per = 1 + dec.n
    assert dec.emitters == 6 and dec.max_emitters == 24 and abs(dec.weight() - 1.0) < 1e-6
    assert dec.carry_extra_dim == 6 * per
    marks, dt = t6.random_stream(2, 4 * 20 + 1, seed=4)
    marks, dt = marks.float(), dt.float()
    w1, w2 = (marks[:, :20], dt[:, :20]), (marks[:, 20:40], dt[:, 20:40])
    model.eval()
    with torch.no_grad():
        dec.log_gain.fill_(math.log(8.4))
        a = dec.window_terms(*w1)
        assert a.emitters == 6 and abs(dec.weight() - 1.4) < 1e-6           # an evaluation does not recount
        model.train()
        assert dec.emitters == 8 and abs(dec.weight() - 1.05) < 1e-6 and dec.carry_extra_dim == 8 * per
        model.eval()
        assert dec.emitters == 8
        model.train()
        a = dec.window_terms(*w1)
        dec.log_gain.fill_(math.log(10.7))
        b = dec.window_terms(*w2, a.carry)                                   # 8 carried, 11 now
        assert (a.emitters, b.emitters) == (8, 11) and b.carry.shape[1] == a.carry.shape[1] + 3 * per
        dec.log_gain.fill_(math.log(4.2))
        c = dec.window_terms(*w1, b.carry)                                   # 11 carried, 4 now
        assert c.emitters == 4 and c.carry.shape[1] == a.carry.shape[1] - 4 * per
        assert bool(torch.isfinite(b.nll).all()) and bool(torch.isfinite(c.nll).all())
        model.eval()
        d = dec.window_terms(*w1, b.carry)                                   # evaluation keeps the carried count
        assert d.emitters == 11 and dec.emitters == 4
        dec.log_gain.fill_(math.log(1e3))
        assert dec.recount() == 24 and abs(dec.weight() - 1e3 / 24.0) < 1e-3  # the cap: the weight takes the rest
        dec.log_gain.fill_(math.log(0.2))
        assert dec.recount() == 1 and abs(dec.weight() - 0.2) < 1e-6
        dec.log_gain.fill_(float("inf"))
        try:
            dec.recount()
        except RuntimeError:
            pass
        else:
            raise AssertionError("a gain that is not finite must stop the run")
        dec.log_gain.fill_(math.log(9.3))
        model.eval()
        sd = {k: v.clone() for k, v in model.state_dict().items()}
    fresh = make_v4(seed=34, emitters=6, kick=2.0, double=False, single=True)
    fresh.load_state_dict(sd)
    fresh.eval()
    assert fresh.decoder.emitters == 9 and abs(float(fresh.decoder.gain()) - 9.3) < 1e-4
    assert int(sd["decoder.n_emitters"]) == 9

    # train.py's loop while the gain moves by 12 % per batch
    model = make_v4(seed=35, emitters=6, kick=2.0, double=False, single=True)
    dec = model.decoder

    class Train(list):
        pass
    loader = Train()
    for i in range(4):
        a0 = i * 20
        loader.append({"input_marks": marks[:, a0:a0 + 20], "input_times": dt[:, a0:a0 + 20],
                       "target_marks": marks[:, a0 + 20], "target_time": dt[:, a0 + 20],
                       "reset_mask": torch.tensor([i == 0, i == 0 or i == 2])})
    seen = []

    class Mover:                                             # stands for the optimiser: only the gain moves
        def zero_grad(self):
            model.zero_grad()

        def step(self):
            assert dec.log_gain.grad is not None and bool(torch.isfinite(dec.log_gain.grad))
            seen.append(dec.emitters)
            with torch.no_grad():
                dec.log_gain.add_(0.12)
    with contextlib.redirect_stderr(io.StringIO()):
        loss = train_epoch_tbptt(model, loader, Mover(), CPU, 0)
    assert math.isfinite(loss) and seen == [6, 7, 8, 9], seen               # round(6 e^(0.12 i))
    D = (2 * dec.num_layers - 1) * dec.recurrent_hidden_size
    assert model._last_final_state.shape == (2, D + 9 * per)
    model.eval()
    assert dec.emitters == round(6.0 * math.exp(0.48)) == 10                 # the count of the evaluation that follows

    class Stream(list):
        lanes = [0, 1]
    stream = Stream()
    for i in range(3):
        a0 = i * 20
        stream.append({"input_marks": marks[:, a0:a0 + 20], "input_times": dt[:, a0:a0 + 20],
                       "target_marks": marks[:, a0 + 20], "target_time": dt[:, a0 + 20],
                       "lane_ids": torch.tensor([0, 1]), "reset_mask": torch.tensor([i == 0, i == 0])})
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        val = evaluate_stateful(model, stream, CPU, 0, tag="Val")
    line = [l for l in out.getvalue().splitlines() if l.startswith("CHANNEL[Val epoch 0] ")]
    summ = json.loads(line[0][len("CHANNEL[Val epoch 0] "):])
    assert math.isfinite(val) and summ["emitters"] == 10 and summ["gain_learned"] is True
    assert abs(summ["gain"] - 6.0 * math.exp(0.48)) < 1e-3 and abs(summ["weight"] - summ["gain"] / 10.0) < 1e-4
    assert summ["max_emitters"] == 24


def test_a_rollout_has_the_gain_kappa_s():
    """A rollout at kappa runs round(kappa N) stored emitters with the weight kappa s / round(kappa
    N): its reference rate is kappa times the trained one whatever the rounding, and scored
    along its path with that count and that weight the compensators are Exp(1)."""
    model = make_v4(seed=14, emitters=8, kick=2.5)
    dec = model.decoder
    model.eval()
    n, T, kappa = 6, 10.0, 1.3
    lo = []
    with as_v4():
        (_, _, cum), st = tx._simulate(model, n, T, seed=5, kappa=kappa, labels_out=lo)
    assert st["emitters"] == 10 and st["emitters_trained"] == 8 and abs(st["weight"] - 1.04) < 1e-6
    assert abs(st["gain"] - kappa * 8.0) < 1e-5 and abs(st["dark_rate"] / (kappa * dec.rate_bounds()[0]) - 1.0) < 1e-9
    lab, typ, gap = tx._paths(lo, n)
    with torch.no_grad():
        dec.log_gain.fill_(math.log(8.0 * 1.04))            # the per-emitter weight of the rollout; the count stays 8
    assert dec.emitters == 8 and abs(dec.weight() - 1.04) < 1e-12
    us = []
    with torch.no_grad():
        for i in range(n):
            m = F.one_hot(torch.tensor(typ[i]), K).double().unsqueeze(0)
            d = torch.tensor(gap[i], dtype=torch.float64).unsqueeze(0)
            us.append(dec.window_terms(m, d, emitters=10, labels=torch.tensor([lab[i]])).comp[0])
    u = torch.cat(us).numpy()
    assert len(u) > 1500, len(u)
    assert abs(u.mean() - 1.0) < 0.06 and t6._ks(u) < 0.04, (u.mean(), t6._ks(u))


# --------------------------------------------------------------------------- the checks of mimic6_exact, with this decoder
def _with_v4(fn):
    def run():
        with as_v4(SHIFT):
            fn()
    run.__name__ = fn.__name__ + "_v4"
    run.__doc__ = fn.__doc__
    return run


SHARED = [tx.test_every_path_is_the_textbook_density, tx.test_the_drawn_emitter_follows_its_law,
          tx.test_gradient_is_that_of_the_drawn_path, tx.test_carried_state_and_cold_start,
          tx.test_single_precision_agrees, tx.test_aggregates_give_rate_compensator_and_bound,
          tx.test_sampler_matches_likelihood, tx.test_kappa_is_the_number_of_emitters,
          tx.test_streaming_evaluator_and_warm_start, tx.test_training_reduces_the_loss,
          tx.test_train_loops_carry_the_ensemble]
for _f in SHARED:
    globals()[_f.__name__ + "_v4"] = _with_v4(_f)

TESTS = [test_the_pulse_is_the_rotation_of_a_drive, test_without_kicks_it_is_mimic6_exact,
         test_the_mixture_over_paths_tends_to_the_exact_likelihood, test_the_evaluator_follows_several_paths,
         test_the_gain_is_learned, test_one_stored_emitter_is_mimic6_at_any_gain, test_the_count_follows_the_gain,
         test_a_rollout_has_the_gain_kappa_s,
         test_train_defaults_and_name] + [globals()[_f.__name__ + "_v4"] for _f in SHARED]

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
