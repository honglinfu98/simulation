#!/usr/bin/env python3
"""The proxy series, the statistics and the legacy samplers of
evaluation/stylized_facts.py, on inputs with known answers (fixes of
2026-12-02).  Run: python3 tests/test_stylized_facts.py"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from volume_set_mtpp.evaluation import stylized_facts as sf  # noqa: E402
from volume_set_mtpp.models.ss2p2i_decoder import price_direction_signs  # noqa: E402
from volume_set_mtpp.training.data_loader import _fixed_bfnx_event_names  # noqa: E402


# ---------------------------------------------------------------- proxy series
def test_every_inside_spread_type_moves_the_price():
    for k in (62, 68):
        names = _fixed_bfnx_event_names(k)
        sign, moving = sf.build_sign_vectors({str(i): n for i, n in enumerate(names)}, k)
        for i, n in enumerate(names):
            kind, side = n.split("_")[:2]
            want = {"MO": 1.0 if side == "a" else -1.0, "IS": 1.0 if side == "b" else -1.0}.get(kind, 0.0)
            assert sign[i] == want and moving[i] == (want != 0.0), n
        # the same signs as the model's own table
        assert np.array_equal(sign, price_direction_signs(names).numpy()), k
    assert moving.sum() == 2 + 20 + 2                       # MO, IS L1..L10, IS out-of-K (68 types)


def test_activity_counts_arrivals_not_types():
    marks = np.zeros((4, 5), bool)
    marks[0, [0, 3]] = True          # two types in one arrival
    marks[1, 3] = True
    marks[3, [1, 2, 4]] = True       # row 2 carries no type: still an arrival
    sign = np.array([0.0, 0.0, 0.0, 1.0, -1.0]); moving = sign != 0
    r, a = sf.bucketize(marks, np.array([0.2, 0.2, 0.2, 0.2]), sign, moving, 1.0)
    assert a.tolist() == [4.0] and r.tolist() == [1.0]      # +1 +1 -1


def test_scored_type_is_the_first_in_vocabulary_order():
    marks = np.zeros((3, 5), bool)
    marks[0, [1, 3]] = True
    marks[2, 4] = True
    one = sf.scored_types(marks)
    assert one.sum(axis=1).tolist() == [1, 0, 1]
    assert one[0, 1] and one[2, 4] and not one[0, 3]
    assert one.dtype == bool and marks[0, 3]                # the input is not changed


def test_bucketize_with_a_duration():
    sign = np.zeros(1); moving = np.zeros(1, bool)
    dt = np.array([0.5, 1.0, 0.25, 7.5])                    # arrivals at 0.5, 1.5, 1.75, 9.25
    marks = np.ones((4, 1), bool)
    r, a = sf.bucketize(marks, dt, sign, moving, 1.0, duration=6.0)
    assert a.tolist() == [1, 2, 0, 0, 0, 0]                  # quiet buckets are zeros; 9.25 is outside
    r, a = sf.bucketize(marks, dt, sign, moving, 1.0)
    assert len(a) == 10 and a.sum() == 4                     # without it: up to the last arrival
    r, a = sf.bucketize(marks[:0], dt[:0], sign, moving, 1.0, duration=3.0)
    assert a.tolist() == [0, 0, 0] and r.tolist() == [0, 0, 0]
    r, a = sf.bucketize(marks, np.array([1.0, 1.0, 1.0, 1.0]), sign, moving, 1.0, duration=3.0)
    assert a.tolist() == [0, 1, 1]                           # arrivals at 3.0 and 4.0 are outside [0, 3)


def test_segment_clock_starts_at_the_segment():
    rng = np.random.default_rng(0)
    dt = rng.exponential(1 / 64.0, size=64 * 1500)
    t = np.cumsum(dt)
    marks = np.ones((len(dt), 1), bool)
    sign = np.zeros(1); moving = np.zeros(1, bool)
    for _ in range(200):
        t0 = rng.uniform(0, t[-1] - 600.0)
        m, d = sf.cut_segment(marks, dt, t, t0, 600.0)
        inside = (t >= t0) & (t < t0 + 600.0)
        assert len(d) == inside.sum()
        assert np.allclose(np.cumsum(d), t[inside] - t0)
        _, a = sf.bucketize(m, d, sign, moving, 1.0, duration=600.0)
        assert len(a) == 600 and a.sum() == inside.sum()
        want = np.bincount(np.floor(t[inside] - t0).astype(int), minlength=600)
        assert np.array_equal(a, want)


def test_rate_over_the_observed_time():
    rng = np.random.default_rng(1)
    busy = rng.exponential(1 / 50.0, size=50 * 300)
    busy = busy[np.cumsum(busy) < 300.0]
    n = len(busy)
    pad = 4 * 600.0 + 1.0
    # exact samplers: a padding column after the last arrival -> the whole 600 s were observed
    dts = np.concatenate([busy, [pad]])[None]
    cum = np.cumsum(dts, axis=1)
    marks = np.ones((1, dts.shape[1], 1), bool)
    assert abs(sf._measured_rate(marks, dts, cum, 600.0) - n / 600.0) < 1e-9
    assert sf._observed_span(cum[0], 600.0) == 600.0
    # a legacy sampler stopped by its step cap at 300 s: observed up to its last arrival
    dts, cum = busy[None], np.cumsum(busy)[None]
    marks = np.ones((1, n, 1), bool)
    assert abs(sf._measured_rate(marks, dts, cum, 600.0) - n / cum[0, -1]) < 1e-9
    # fixed-steps mode: arrivals over the time they span
    assert abs(sf._measured_rate(marks, dts, cum, 0.0) - n / cum[0, -1]) < 1e-9


# ---------------------------------------------------------------- estimators
def test_hill_index():
    rng = np.random.default_rng(2)
    est = [sf.hill_index(rng.pareto(3.0, size=19200) + 1.0) for _ in range(100)]
    assert abs(np.mean(est) - 3.0) < 0.03, np.mean(est)
    est = [sf.hill_index(rng.pareto(3.0, size=400) + 1.0) for _ in range(2000)]      # k = 20
    assert abs(np.mean(est) - 3.0 * 20 / 19) < 0.06, np.mean(est)                    # E[1/mean] = alpha k / (k - 1)
    # zeros count in the sample size: the tail is the top 5% of all buckets
    x = np.concatenate([np.zeros(9000), rng.pareto(3.0, size=1000) + 1.0])
    k = int(0.05 * 10000)
    s = np.sort(x)
    assert abs(sf.hill_index(x) - 1.0 / np.mean(np.log(s[-k:] / s[-k - 1]))) < 1e-12
    assert np.isnan(sf.hill_index(np.concatenate([np.zeros(1000), np.ones(5)])))     # fewer than 10 above a positive threshold
    assert np.isnan(sf.hill_index(np.ones(1000)))                                    # a tail of ties
    g = np.mean([sf.hill_index(rng.normal(size=200_000)) for _ in range(20)])
    assert abs(g - sf.hill_gaussian_reference()) < 0.08, (g, sf.hill_gaussian_reference())
    assert 5.8 < sf.hill_gaussian_reference() < 6.2


def test_decay_exponent_is_nan_on_noise_and_right_on_a_power_law():
    rng = np.random.default_rng(3)
    n = 19200
    n_fit = sum(not np.isnan(sf.powerlaw_decay_exponent(sf.acf(np.abs(rng.normal(size=n)), 50), n))
                for _ in range(200))
    assert n_fit == 0, n_fit
    lags = np.arange(1, 51)
    for beta in (0.3, 1.0):
        assert abs(sf.powerlaw_decay_exponent(0.5 * lags ** -beta, n) - beta) < 1e-9
    # the fit stops at the first lag inside the noise band
    ac = 0.5 * lags ** -1.0
    ac[20:] = rng.normal(0.0, 1.0 / math.sqrt(n), 30)
    assert abs(sf.powerlaw_decay_exponent(ac, n) - 1.0) < 0.05
    assert np.isnan(sf.powerlaw_decay_exponent(np.full(50, np.nan), n))


def test_rescaled_returns():
    rng = np.random.default_rng(4)
    r = rng.normal(size=600)
    out = sf.rescaled_returns(r, 20)
    c = r - r.mean(); v = (c * c).mean()
    ref = np.array([c[i] / math.sqrt(0.5 * ((c[i - 20:i] ** 2).mean() + v)) for i in range(20, 600)])
    assert np.allclose(out, ref)
    assert len(sf.rescaled_returns(np.ones(600))) == 0 and len(sf.rescaled_returns(r[:20])) == 0
    # iid Gaussian: no heavy tail appears
    k = np.mean([sf.excess_kurtosis(np.concatenate([sf.rescaled_returns(rng.normal(size=600)) for _ in range(32)]))
                 for _ in range(20)])
    assert abs(k - 0.07) < 0.1, k
    # iid sparse integers: close to the raw kurtosis, no blow-up
    raw, res = [], []
    for _ in range(20):
        seqs = [(rng.poisson(0.2, 600) - rng.poisson(0.2, 600)).astype(float) for _ in range(32)]
        raw.append(sf.excess_kurtosis(np.concatenate(seqs)))
        res.append(sf.excess_kurtosis(np.concatenate([sf.rescaled_returns(s) for s in seqs])))
    assert np.mean(res) < 1.25 * np.mean(raw), (np.mean(raw), np.mean(res))
    # a clustered variance: the rescaled kurtosis is well below the raw one
    raw, res = [], []
    for _ in range(20):
        seqs = []
        for _ in range(32):
            h = np.zeros(600); e = rng.normal(size=600)
            for i in range(1, 600):
                h[i] = 0.97 * h[i - 1] + 0.25 * e[i]
            seqs.append(np.exp(h) * rng.normal(size=600))
        raw.append(sf.excess_kurtosis(np.concatenate([(s - s.mean()) / s.std() for s in seqs])))
        res.append(sf.excess_kurtosis(np.concatenate([sf.rescaled_returns(s) for s in seqs])))
    assert np.mean(res) < 0.75 * np.mean(raw), (np.mean(raw), np.mean(res))


# ---------------------------------------------------------------- facts inside sequences
def _iid_sequences(levels, rng, q=0.1, n=600):
    r_c, a_c = [], []
    for lam in levels:
        up = rng.poisson(lam * q / 2, n); dn = rng.poisson(lam * q / 2, n)
        r_c.append((up - dn).astype(float)); a_c.append((up + dn + rng.poisson(lam * (1 - q), n)).astype(float))
    return r_c, a_c


def test_levels_between_sequences_do_not_enter_any_fact():
    """Nothing is clustered inside a sequence; the level differs between
    sequences.  Pooled, that looks like clustering, a correlation and a heavy
    tail; inside sequences the facts equal those of sequences of one level."""
    rng = np.random.default_rng(5)
    acc = {"same": [], "diff": [], "pool": []}
    for _ in range(12):
        s = math.sqrt(math.log(1 + (29 / 71) ** 2))
        lv = np.clip(71 * np.exp(rng.normal(-s * s / 2, s, 32)), 30, 157)
        for key, levels in (("same", np.full(32, 71.0)), ("diff", lv)):
            r_c, a_c = _iid_sequences(levels, rng)
            f = sf.all_facts(np.concatenate(r_c), np.concatenate(a_c), a_seqs=a_c, r_seqs=r_c)
            acc[key].append([f["f6_mean_acf_abs_1_10"], f["f10_volume_volatility_corr"], f["f2_excess_kurtosis"],
                             f["f5_fano_vs_scale"][0], f["f5_fano_vs_scale"][5], f["f4_kurtosis_vs_scale"][5],
                             f["f9_mean_leverage_1_10"], f["f1_mean_abs_acf_1_10"], f["f7_rescaled_kurtosis"]])
            if key == "diff":
                p = sf.all_facts(np.concatenate(r_c), np.concatenate(a_c))
                acc["pool"].append([p["f6_mean_acf_abs_1_10"], p["f10_volume_volatility_corr"], p["f2_excess_kurtosis"]])
    same, diff, pool = (np.mean(acc[k], axis=0) for k in ("same", "diff", "pool"))
    assert abs(diff[0]) < 0.004 and abs(same[0]) < 0.004, (same[0], diff[0])     # ACF of |r|: none inside a sequence
    assert pool[0] > 0.03, pool[0]                                             # pooled: the levels show as clustering
    assert abs(diff[1] - same[1]) < 0.02 and pool[1] > diff[1] + 0.1, (same[1], diff[1], pool[1])
    assert abs(diff[2] - same[2]) < 0.15 and pool[2] > diff[2] + 0.2, (same[2], diff[2], pool[2])
    assert abs(diff[3] - 1.0) < 0.05 and abs(diff[4] - 1.0) < 0.1                # Fano 1 at 1 s and 50 s
    assert abs(diff[5]) < 0.4 and abs(diff[6]) < 0.01 and diff[7] < 0.012
    assert abs(diff[8] - same[8]) < 0.2


def test_one_sequence_is_the_pooled_statistic():
    rng = np.random.default_rng(6)
    r = rng.standard_t(4, size=3000) * np.exp(0.3 * np.sin(np.arange(3000) / 40.0))
    a = rng.poisson(30.0, size=3000).astype(float) + np.abs(r)
    one = sf.all_facts(r, a, a_seqs=[a], r_seqs=[r])
    pooled = sf.all_facts(r, a)
    for k in pooled:
        if not k.startswith("f5_"):
            assert np.allclose(np.asarray(pooled[k], float), np.asarray(one[k], float), equal_nan=True), k
    # and the pooled statistics are the textbook ones
    assert np.allclose(pooled["f1_acf_returns"], sf.acf(r, 50))
    assert abs(pooled["f2_excess_kurtosis"] - sf.excess_kurtosis(r)) < 1e-9
    assert abs(pooled["f3_skewness"] - sf.skewness(r)) < 1e-9
    assert abs(pooled["f4_kurtosis_vs_scale"][3] - sf.excess_kurtosis(sf.aggregate(r, 10))) < 1e-9
    assert abs(pooled["f2_hill_index"] - sf.hill_index(r)) < 1e-9
    assert abs(pooled["f10_volume_volatility_corr"] - np.corrcoef(a, np.abs(r))[0, 1]) < 1e-12
    assert abs(pooled["f1_mean_abs_acf_noise_floor"] - math.sqrt(2 / (math.pi * 3000))) < 1e-12
    assert pooled["n_sequences"] == 1 and pooled["n_buckets"] == 3000


def test_within_sequence_definitions():
    rng = np.random.default_rng(7)
    rs = [rng.normal(size=600) * s + m for s, m in zip((1.0, 3.0, 9.0), (0.0, 2.0, -5.0))]
    as_ = [rng.poisson(40.0, 600).astype(float) + np.abs(x) for x in rs]
    f = sf.all_facts(np.concatenate(rs), np.concatenate(as_), a_seqs=as_, r_seqs=rs)
    z = [(x - x.mean()) / x.std() for x in rs]
    assert np.allclose(f["f1_acf_returns"], np.mean([sf.acf(x, 50) for x in rs], axis=0))
    assert np.allclose(f["f6_acf_abs_returns"], np.mean([sf.acf(np.abs(x), 50) for x in rs], axis=0))
    assert abs(f["f2_excess_kurtosis"] - sf.excess_kurtosis(np.concatenate(z))) < 1e-9
    assert abs(f["f3_skewness"] - sf.skewness(np.concatenate(z))) < 1e-9
    assert abs(f["f4_kurtosis_vs_scale"][5]
               - sf.excess_kurtosis(np.concatenate([sf.aggregate(x, 50) for x in z]))) < 1e-9
    assert abs(f["f2_hill_index"] - sf.hill_index(np.concatenate([np.abs(x) / x.std() for x in rs]))) < 1e-9
    assert abs(f["f10_volume_volatility_corr"]
               - np.mean([np.corrcoef(a, np.abs(x))[0, 1] for x, a in zip(rs, as_)])) < 1e-12
    assert abs(f["f11_timescale_asymmetry"] - np.mean([sf.timescale_asymmetry(x) for x in rs])) < 1e-12
    assert np.allclose(f["f9_leverage"], np.mean([sf.leverage_curve(x) for x in rs], axis=0))
    assert abs(f["f7_rescaled_kurtosis"]
               - sf.excess_kurtosis(np.concatenate([sf.rescaled_returns(x) for x in rs]))) < 1e-9
    assert f["n_sequences"] == 3 and f["n_buckets"] == 1800 and f["f5_fano_kind"] == "within sequence"
    # sequences of different lengths: weights are the lengths; a constant sequence is left out
    rs2 = [rs[0], rs[1][:300], np.zeros(600)]
    as2 = [as_[0], as_[1][:300], np.full(600, 7.0)]
    f2 = sf.all_facts(np.concatenate(rs2), np.concatenate(as2), a_seqs=as2, r_seqs=rs2)
    want = (600 * sf.acf(rs2[0], 50) + 300 * sf.acf(rs2[1], 50)) / 900
    assert np.allclose(f2["f1_acf_returns"], want)
    # a constant series has no defined facts
    c = sf.all_facts(np.zeros(600), np.full(600, 3.0))
    assert np.isnan(c["f1_mean_abs_acf_1_10"]) and np.isnan(c["f2_excess_kurtosis"]) and np.isnan(c["f2_hill_index"])
    try:
        sf.all_facts(np.concatenate(rs), np.concatenate(as_), r_seqs=rs)
    except ValueError:
        pass
    else:
        raise AssertionError("r_seqs without a_seqs was accepted")


# ---------------------------------------------------------------- legacy samplers on a Poisson model
class _StubDecoder:
    def __init__(self, rate):
        self.rate = rate

    def get_states(self, marks, timestamps):
        return torch.zeros(marks.shape[0], marks.shape[1], 4)

    def get_hidden_h(self, state_values, state_times, timestamps):
        return torch.zeros(timestamps.shape[0], timestamps.shape[1], 4)

    def rate_bounds(self):
        return 0.0, 2.0 * self.rate


class _StubModel:
    """A Poisson process of rate `rate` with three equally likely types;
    `ceiling_error` < 1 makes rate_bounds() understate the rate."""
    mark_head = "categorical"
    num_channels = 3

    def __init__(self, rate, ceiling_error=1.0):
        self.rate = rate
        self.decoder = _StubDecoder(rate * ceiling_error)

    def get_total_intensity_and_items(self, h, *_a, **_k):
        b, q, _ = h.shape
        return {"total_intensity": torch.full((b, q, 1), self.rate),
                "item_probability": torch.full((b, q, 3), 1.0 / 3)}


_BATCH = {"input_marks": torch.zeros(8, 16, 3), "input_times": torch.full((8, 16), 0.01)}


def test_grid_inversion_covers_short_gaps():
    for rate in (10.0, 2000.0, 20000.0):
        m, d, c = sf.simulate_stream(_StubModel(rate), _BATCH, torch.device("cpu"), 4000, 8, 10.0, 64, 0)
        assert abs(d.mean() * rate - 1.0) < 0.03, (rate, d.mean() * rate)
        short = 1.0 - math.exp(-rate * 1e-4)                 # share of gaps below the first grid node
        assert abs((d < 1e-4).mean() - short) < 0.02, (rate, (d < 1e-4).mean(), short)
        assert m.sum(axis=-1).max() == 1


def test_capped_thinning_no_forced_accept_no_clipping():
    m, d, c = sf.simulate_stream_thinning(_StubModel(50.0), _BATCH, torch.device("cpu"), 4000, 8, 0)
    assert abs(d.mean() * 50.0 - 1.0) < 0.03
    # a ceiling 500 times the rate: gaps need about 500 proposals each, far more than the old cap of 200
    slow = _StubModel(50.0)
    slow.decoder.rate = 50.0 * 250.0                         # rate_bounds() -> 2 * 250 * 50
    m, d, c = sf.simulate_stream_thinning(slow, _BATCH, torch.device("cpu"), 300, 8, 0)
    assert abs(d.mean() * 50.0 - 1.0) < 0.08, d.mean() * 50.0
    for bad, kw in ((_StubModel(50.0, ceiling_error=0.4), {}), (_StubModel(50.0), {"max_inner": 1})):
        try:
            sf.simulate_stream_thinning(bad, _BATCH, torch.device("cpu"), 400, 8, 0, **kw)
        except RuntimeError:
            pass
        else:
            raise AssertionError("an invalid ceiling / an exhausted proposal budget did not raise")


def test_step_cap_is_reported_and_scored_over_the_covered_time():
    old = sf.ROLLOUT_HARD_CAP
    sf.ROLLOUT_HARD_CAP = 500
    try:
        m, d, c = sf.simulate_stream(_StubModel(100.0), _BATCH, torch.device("cpu"), 0, 8, 10.0, 64, 0, duration=60.0)
    finally:
        sf.ROLLOUT_HARD_CAP = old
    assert m.shape[1] == 500 and (c[:, -1] < 60.0).all()     # about 5 s of the 60 s
    assert abs(sf._measured_rate(m, d, c, 60.0) / 100.0 - 1.0) < 0.1
    assert all(sf._observed_span(c[i], 60.0) == c[i, -1] for i in range(8))


# ---------------------------------------------------------------- main(), end to end
def test_main_end_to_end():
    """main() with the flags of scripts/ss2p2i_book.sh, scaled down: synthetic
    days, an untrained mimic2 checkpoint, two rollout seeds in one batch."""
    import contextlib
    import io
    import json
    import tempfile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_event_schema as tes
    import test_mimic2 as tm

    extra = dict(use_volume=False, split_mode="day", split_days="1,1,1", event_schema=68)
    cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=16,
               decoder_type="mimic2", s2p2_layers=2, s2p2_scan=True, s2p2_readout="output",
               target_rate=30.0, mark_head="categorical", mimic2_memories=[1e-4, 1e-2, 1.0],
               intf_signed_fraction=0.2, quad_compensator=True, s2p2_consistent_query=True,
               count_untyped_arrivals=True, **extra)
    saved_argv = sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        new_dir, _old, _ = tes.build_days(tmp, seeds=(7, 8, 9), n_records=6000)
        model = tm.make_model(seed=3, memories=(1e-4, 1e-2, 1.0), rate=30.0, double=False, **extra)
        ck = os.path.join(tmp, "ck.pt")
        torch.save({"config": cfg, "model_state_dict": model.state_dict()}, ck)
        base = ["stylized_facts", "--data-dir", new_dir, "--checkpoint", ck, "--label", "e2e", "--device", "cpu",
                "--max-files", "3", "--cache-dir", os.path.join(tmp, "cache"), "--seq-length", "64",
                "--stride", "64", "--batch-size", "32", "--rollout-duration", "20", "--rollout-sequences", "6",
                "--bucket-seconds", "1.0", "--max-real-windows", "4096"]
        exact = ["--sampler", "thinning-exact", "--calibrate-sampler", "thinning-exact", "--warm-windows", "2",
                 "--burn-in", "5", "--context-mode", "carried", "--match-durations"]
        log = io.StringIO()
        try:
            # the default sampler (grid inversion) is refused for this decoder
            sys.argv = base + ["--output-dir", os.path.join(tmp, "default")]
            try:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(io.StringIO()):
                    sf.main()
            except SystemExit as e:
                assert "thinning-exact" in str(e)
            else:
                raise AssertionError("grid inversion was accepted for a closed-form compensator")
            sys.argv = base + exact + ["--output-dir", os.path.join(tmp, "sf_r{seed}"), "--rollout-seeds", "1,2",
                                       "--fixed-k", "1.0"]
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(io.StringIO()):
                sf.main()
        finally:
            sys.argv = saved_argv
        out = log.getvalue()
        js = [json.load(open(os.path.join(tmp, f"sf_r{s}", "stylized_facts_e2e.json"))) for s in (1, 2)]
    real_seconds = float(out.split("REAL events")[1].split("seconds")[1].split()[0])
    assert "FACTS within sequences of 20s" in out and "REAL_TYPES" in out
    for j in js:
        fr, fm = j["facts_real"], j["facts_model"]
        assert j["statistics"] == "within sequence" and j["fano"] == "within sequence"
        assert j["activity"] == "arrivals per bucket" and j["truncated_sequences"] == 0
        assert j["real_types"].startswith("scored type")
        assert fm["n_sequences"] == 6 and fm["n_buckets"] == 6 * 20            # every sequence has its 20 buckets
        assert fr["n_sequences"] == j["real_sequences"] == int(real_seconds // 20)
        assert fr["n_buckets"] == 20 * fr["n_sequences"]
        # the rate of the facts is the sampler's own: arrivals in the window over sequences x duration
        assert abs(j["headline"]["F0 mean event rate (ev/s)"]["model"] - j["thinning_stats"]["rate"]) < 1e-9
        assert j["facts_real_pooled"]["f5_fano_kind"] == "pooled" and j["facts_model_pooled"]["n_sequences"] == 1
        assert np.isfinite(fr["f5_fano_vs_scale"][0]) and np.isfinite(fm["f5_fano_vs_scale"][0])
        assert np.isfinite(fr["f2_excess_kurtosis"]) and np.isfinite(fr["f10_volume_volatility_corr"])
    # the real column does not depend on the rollout seed; the simulated one does
    assert json.dumps(js[0]["facts_real"], sort_keys=True) == json.dumps(js[1]["facts_real"], sort_keys=True)
    assert js[0]["facts_model"]["f5_fano_vs_scale"] != js[1]["facts_model"]["f5_fano_vs_scale"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
