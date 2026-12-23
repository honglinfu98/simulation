#!/usr/bin/env python3
"""Which terms make up the Fano factor of a mimic2 rollout.

Reads a field trace written by stylized_facts.py --field-trace (for every arrival
of the rollout: time, sequence, the field just before it and its jump) and uses
the exact bookkeeping of the model.  With S(t) = kappa s log(1 + |psi(t)|^2) the
arrivals still stored in the field and m_i the amount arrival i adds to it,

    integral of the rate over a window = mu T + sum_i m_i - [S(end) - S(start)],     mu = kappa s d,

so with nu = mean of m_i (the branching ratio) and M = N - integral (counting noise)

    (1 - nu) N = mu T + X - dS + M,      X = sum over the window of (m_i - nu),   dS = S(end) - S(start).

Hence  Fano(T) = Var(N) / E(N) = [ vM + vX + vS + covariances ] / (1 - nu)^2,  every term divided by E(N).
vM is 1 for any point process.  A process in which every arrival adds exactly nu (a linear Hawkes
process) has vX = 0 and reaches 1 / (1 - nu)^2 once the window is longer than its memory.

Printed per trace:
  1  nu, 1 / (1 - nu)^2, the spread of m_i, the share of the stored arrivals released by each memory
  2  Fano by window (0.01 s to 100 s) beside a linear Hawkes process with the same nu and the same
     split over memories
  3  the terms of the identity by window
  4  m_i against what preceded the arrival (gap since the last arrival; arrivals in the last
     10 ms, 1 s, 10 s)

Usage: mimic2_fano_terms.py TRACE.npz [LABEL]
"""
import sys

import numpy as np

f64 = np.float64
trap = getattr(np, "trapezoid", None) or np.trapz


def hawkes_fano(nu, w, gam, Ts):
    """Fano factor of a linear Hawkes process with kernel nu * sum_j w_j gam_j exp(-gam_j u):
    F(T) = 1 + (2 / pi) * integral_0^inf [H(x / T) - 1] (1 - cos x) / x^2 dx,  H = 1 / |1 - phi_hat|^2."""
    w = np.asarray(w, f64); gam = np.asarray(gam, f64)

    def hm1(om):
        ph = np.zeros(om.shape, dtype=np.complex128)
        for wj, gj in zip(w, gam):
            if wj > 0:
                ph += nu * wj / (1.0 + 1j * om / gj)
        return 1.0 / np.abs(1.0 - ph) ** 2 - 1.0

    xa = np.concatenate([np.logspace(-9, 0, 4001)[:-1], np.linspace(1.0, 400 * np.pi, 400001)])
    xb = np.logspace(np.log10(400 * np.pi), 16, 40001)
    out = []
    for T in Ts:
        fa = hm1(xa / T) * 2.0 * np.sin(0.5 * xa) ** 2 / xa ** 2
        fb = hm1(xb / T) / xb ** 2                      # 1 - cos x replaced by its mean
        out.append(1.0 + (2.0 / np.pi) * (trap(fa, xa) + trap(fb, xb)))
    return out


def main(path, label):
    z = np.load(path)
    mem = np.asarray(z["memories"], f64); R = int(z["channel_modes"]); nf = len(mem)
    kappa = float(z["kappa"])
    g = float(z["gain"]) * kappa; dark = float(z["dark"]); mu = g * dark
    T = float(z["duration"]); nT = int(T)
    om = 1.0 / mem; gam = 2.0 * om
    seq0 = np.asarray(z["seq"]).astype(np.int64); t0 = np.asarray(z["t"], f64)
    order = np.lexsort((t0, seq0))
    sel = order[(t0[order] >= 0) & (t0[order] <= T)]
    seq = seq0[sel]; t = t0[sel]
    left = np.asarray(z["left"])[sel]; jump = np.asarray(z["jump"])[sel]
    N = len(t); n_seq = int(seq.max()) + 1
    CH = 400000

    l2 = np.empty(N); r2 = np.empty(N); own_c = np.empty(N); own_b = np.empty(N); crs = np.empty(N)
    lost = np.zeros(nf)
    same = np.zeros(N, dtype=bool); same[1:] = seq[1:] == seq[:-1]
    gap = np.full(N, np.nan); gap[1:] = t[1:] - t[:-1]; gap[~same] = np.nan
    for a in range(0, N, CH):
        b = min(a + CH, N)
        L = left[a:b].astype(f64); J = jump[a:b].astype(f64); Rr = L + J
        l2[a:b] = (L * L).sum(1); r2[a:b] = (Rr * Rr).sum(1)
        own_c[a:b] = (J[:, :R] ** 2).sum(1); own_b[a:b] = (J[:, R:] ** 2).sum(1)
        crs[a:b] = 2.0 * (L * J).sum(1)
        # energy each mode releases in the gap that follows each arrival of the chunk
        nb = min(b, N - 1)
        if nb > a:
            gp = np.where(same[a + 1:nb + 1], gap[a + 1:nb + 1], 0.0)
            Rp = Rr[:nb - a]
            lost += (Rp * Rp * (-np.expm1(-np.outer(np.clip(np.nan_to_num(gp), 0, None), gam)))).sum(0)
    inv = 1.0 / (1.0 + l2)
    m_i = g * (np.log1p(r2) - np.log1p(l2))                  # stored arrivals each arrival adds
    nu = float(m_i.mean())
    share = lost / lost.sum()

    print(f"\n################ {label}")
    print(f"{N} arrivals, {n_seq} sequences of {T:.0f} s, rate {N / (n_seq * T):.2f} ev/s, kappa {kappa:.4g}, "
          f"kappa s {g:.5g}, mu = kappa s d {mu:.4g} ev/s")
    print(f"1  nu = mean m_i {nu:.4f}   1/(1-nu)^2 {1 / (1 - nu) ** 2:.1f}   mu/(1-nu) {mu / (1 - nu):.2f} ev/s   "
          f"mean 1/(1+|psi|^2) at arrivals {inv.mean():.4f}")
    q = np.percentile(m_i, [0.1, 1, 10, 50, 90, 99, 99.9])
    own_part = g * inv * (own_c + own_b); crs_part = g * inv * crs
    print(f"   m_i: variance {m_i.var():.3f}, sd {m_i.std():.3f}, share below zero {(m_i < 0).mean():.3f}, "
          f"quantiles 0.1% {q[0]:.2f}  1% {q[1]:.2f}  10% {q[2]:.2f}  50% {q[3]:.2f}  90% {q[4]:.2f}  99% {q[5]:.2f}  "
          f"99.9% {q[6]:.2f}")
    print(f"   first-order parts of m_i: own energy kappa s |jump|^2/(1+E): mean {own_part.mean():.3f} variance "
          f"{own_part.var():.3f};  interference kappa s 2 psi.jump/(1+E): mean {crs_part.mean():.4f} variance "
          f"{crs_part.var():.3f};  covariance {np.cov(own_part, crs_part)[0, 1]:.3f}")
    print("   share of the released energy by memory (channel + background):")
    um = np.unique(mem)
    print("     memory s  " + " ".join(f"{v:>9.0e}" for v in um))
    print("     share     " + " ".join(f"{share[mem == v].sum():>9.4f}" for v in um))
    slow = float(share[mem >= 1.0].sum())
    print(f"     memories of 1 s and longer release {slow:.4f} of the energy, i.e. nu_slow = {nu * slow:.4f}")

    # ---- counts
    sec = np.minimum(t.astype(np.int64), nT - 1)
    flat = seq * nT + sec
    cnt = np.bincount(flat, minlength=n_seq * nT).reshape(n_seq, nT).astype(f64)
    Ss = np.bincount(flat, weights=m_i, minlength=n_seq * nT).reshape(n_seq, nT)
    fine = 100                                                 # 0.01 s bins
    fb = np.minimum((t * fine).astype(np.int64), nT * fine - 1)
    cfine = np.bincount(seq * nT * fine + fb, minlength=n_seq * nT * fine).reshape(n_seq, nT * fine).astype(f64)

    def within(x):
        return float(x.var(axis=1, ddof=1).mean() / x.mean())

    def pooled(x):
        return float(x.var() / x.mean())

    wins = [0.01, 0.1, 1, 2, 5, 10, 20, 50, 100]
    fh = hawkes_fano(nu, share, gam, wins)
    print("2  Fano factor by window; 'Hawkes' = linear Hawkes process with this nu and this split over memories")
    print(f"   {'window s':>9} {'within':>9} {'pooled':>9} {'Hawkes':>9} {'within/Hawkes':>14}")
    for wv, h in zip(wins, fh):
        if wv < 1:
            k = int(round(wv * fine)); x = cfine[:, :(cfine.shape[1] // k) * k].reshape(n_seq, -1, k).sum(2)
        else:
            k = int(wv); x = cnt[:, :(nT // k) * k].reshape(n_seq, -1, k).sum(2)
        fw = within(x)
        print(f"   {wv:>9g} {fw:>9.1f} {pooled(x):>9.1f} {h:>9.1f} {fw / h:>14.2f}")

    # ---- stored arrivals at the integer-second edges
    b0 = np.searchsorted(seq, np.arange(n_seq + 1))
    edges = np.arange(nT + 1, dtype=f64)
    Sed = np.zeros((n_seq, nT + 1))
    for s in range(n_seq):
        a, b = int(b0[s]), int(b0[s + 1])
        if b <= a:
            continue
        idx = np.searchsorted(t[a:b], edges, side="left") - 1  # last arrival strictly before the edge
        idx[-1] = b - a - 1
        has = idx >= 0
        psi = np.zeros((nT + 1, nf))
        ii = a + idx[has]
        Rr = left[ii].astype(f64) + jump[ii].astype(f64)
        psi[has] = Rr * np.exp(-np.outer(np.clip(edges[has] - t[ii], 0, None), om))
        if (~has).any():                                       # before the first arrival: run its left field back
            back = np.minimum(np.outer(np.clip(t[a] - edges[~has], 0, None), om), 60.0)
            psi[~has] = left[a].astype(f64)[None, :] * np.exp(back)
        Sed[s] = g * np.log1p((psi * psi).sum(1))

    def wvar(x):
        return float(x.var(axis=1, ddof=1).mean())

    def wcov(x, y):
        xc = x - x.mean(1, keepdims=True); yc = y - y.mean(1, keepdims=True)
        return float(((xc * yc).sum(1) / (x.shape[1] - 1)).mean())

    print("3  terms of (1-nu) N = mu T + X - dS + M, each divided by E(N); their sum / (1-nu)^2 is the Fano factor")
    print(f"   white part of vX (variance of m_i, what vX would be if the m_i were uncorrelated): {m_i.var():.3f}")
    print(f"   {'window s':>9} {'Fano':>8} {'vM':>7} {'vX':>8} {'vS':>8} {'2c(M,X)':>8} {'-2c(M,S)':>9} {'-2c(X,S)':>9} "
          f"{'sum':>8} {'sum/(1-nu)^2':>13} {'mean M':>8}")
    for k in (1, 2, 5, 10, 20, 50, 100):
        nw = (nT // k) * k
        Nw = cnt[:, :nw].reshape(n_seq, -1, k).sum(2); Sw = Ss[:, :nw].reshape(n_seq, -1, k).sum(2)
        e = np.arange(0, nw + 1, k)
        dS = Sed[:, e[1:]] - Sed[:, e[:-1]]
        Mw = Nw - (mu * k + Sw - dS)
        X = Sw - nu * Nw
        EN = Nw.mean()
        vM, vX, vS = wvar(Mw) / EN, wvar(X) / EN, wvar(dS) / EN
        cMX, cMS, cXS = 2 * wcov(Mw, X) / EN, -2 * wcov(Mw, dS) / EN, -2 * wcov(X, dS) / EN
        tot = vM + vX + vS + cMX + cMS + cXS
        print(f"   {k:>9d} {within(Nw):>8.1f} {vM:>7.3f} {vX:>8.3f} {vS:>8.3f} {cMX:>8.3f} {cMS:>9.3f} {cXS:>9.3f} "
              f"{tot:>8.3f} {tot / (1 - nu) ** 2:>13.1f} {Mw.mean():>8.3f}")

    # ---- m_i against what preceded the arrival
    print("4  stored arrivals an arrival adds (m_i) against what preceded it")
    hdr = (f"   {'bin':>22} {'arrivals':>9} {'mean m_i':>9} {'sd m_i':>8} {'bg own':>10} {'ch own':>10} "
           f"{'interf':>10} {'1/(1+E)':>8}")

    def rows(v, ok, edges_, fmt):
        print(hdr)
        for lo, hi in zip(edges_[:-1], edges_[1:]):
            mk = ok & (v >= lo) & (v < hi)
            if mk.sum() < 50:
                continue
            print(f"   {fmt(lo, hi):>22} {mk.sum() / ok.sum():>9.4f} {m_i[mk].mean():>9.3f} {m_i[mk].std():>8.2f} "
                  f"{own_b[mk].mean():>10.3e} {own_c[mk].mean():>10.3e} {crs[mk].mean():>10.2e} {inv[mk].mean():>8.4f}")

    print("   by the gap since the previous arrival (s)")
    rows(gap, np.isfinite(gap), [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, np.inf], lambda lo, hi: f"{lo:g} to {hi:g}")
    key = seq.astype(f64) * 1e5 + t
    rate = N / (n_seq * T)
    for wv in (0.01, 1.0, 10.0):
        prev = (np.arange(N) - np.searchsorted(key, key - wv, side="left")).astype(f64)
        rel = prev / (rate * wv)
        print(f"   by the number of arrivals in the preceding {wv:g} s, in units of its mean {rate * wv:.2f}")
        rows(rel, t >= wv, [0, 0.25, 0.5, 1, 2, 4, 8, 16, np.inf], lambda lo, hi: f"{lo:g} to {hi:g} x mean")
    print("FANO_TERMS_DONE")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
