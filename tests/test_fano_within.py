#!/usr/bin/env python3
"""F5 of the stylized facts is the Fano factor INSIDE sequences (rule of
2026-12-02), not the pooled one.  Run: python3 tests/test_fano_within.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from volume_set_mtpp.evaluation.stylized_facts import all_facts, fano, fano_within, split_sequences  # noqa: E402

AGGS = [1, 2, 5, 10, 20, 50]


def _poisson_sequences(rates, n_buckets, seed):
    rng = np.random.default_rng(seed)
    return [rng.poisson(lam, size=n_buckets).astype(float) for lam in rates]


def test_equal_rates_within_matches_pooled():
    seqs = _poisson_sequences([40.0] * 64, 600, 0)
    a = np.concatenate(seqs)
    for m in AGGS:
        w, p = fano_within(seqs, m), fano(a, m)
        assert abs(w - 1.0) < 0.15 and abs(p - 1.0) < 0.15, (m, w, p)


def test_rate_differences_between_sequences_do_not_enter():
    # Poisson inside every sequence, rate 20 or 100: no clustering inside a sequence.
    seqs = _poisson_sequences([20.0, 100.0] * 32, 600, 1)
    a = np.concatenate(seqs)
    for m in AGGS:
        w, p = fano_within(seqs, m), fano(a, m)
        assert abs(w - 1.0) < 0.15, (m, w)
        # pooled: 1 + m * var(rate) / mean(rate) = 1 + m * 1600 / 60
        assert abs(p / (1.0 + m * 1600.0 / 60.0) - 1.0) < 0.1, (m, p)


def test_same_number_as_the_field_trace_column():
    rng = np.random.default_rng(2)
    level = np.exp(rng.normal(0.0, 0.5, size=(48, 1)) + np.cumsum(rng.normal(0.0, 0.1, size=(48, 600)), axis=1))
    cnt = rng.poisson(30.0 * level).astype(float)
    for m in AGGS:
        x = cnt[:, :(600 // m) * m].reshape(48, -1, m).sum(2)
        ref = float(x.var(axis=1, ddof=1).mean() / x.mean())
        assert abs(fano_within(list(cnt), m) - ref) < 1e-9 * max(1.0, ref), (m, ref)


def test_ragged_and_short_sequences():
    seqs = _poisson_sequences([40.0] * 8, 600, 3) + [np.ones(599), np.ones(70), np.ones(3)]
    for m in AGGS:
        assert np.isfinite(fano_within(seqs, m))
    assert np.isnan(fano_within([np.ones(60)], 50))          # one whole window only
    assert np.isnan(fano_within([], 1))
    assert [len(s) for s in split_sequences(np.arange(1450.0), 600)] == [600, 600]


def test_all_facts_switches_f5_only():
    rng = np.random.default_rng(4)
    seqs = _poisson_sequences([20.0, 100.0] * 16, 600, 5)
    a = np.concatenate(seqs)
    r = rng.normal(size=len(a))
    old = all_facts(r, a)
    new = all_facts(r, a, a_seqs=seqs)
    assert old["f5_fano_kind"] == "pooled" and new["f5_fano_kind"] == "within sequence"
    assert old["f5_fano_vs_scale"] == old["f5_fano_pooled_vs_scale"] == new["f5_fano_pooled_vs_scale"]
    assert new["f5_fano_vs_scale"] == [fano_within(seqs, m) for m in AGGS]
    assert new["f5_n_sequences"] == 32 and old["f5_n_sequences"] is None
    for k in old:
        if not k.startswith("f5_"):
            assert np.allclose(np.asarray(old[k], float), np.asarray(new[k], float), equal_nan=True), k


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
