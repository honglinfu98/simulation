"""Offline wash-trading detector on SS2P2 per-event scores (CPU, numpy).

Consumes the ``.npz`` files written by ``wash_score.py`` (and, optionally, the
row metadata of ``wash_meta.py`` for prices and best quotes) and implements
the full query catalogue of the appendix plus the differential-3S online
layer:

  * pooled and per-subset rescaled gaps, first/second-order residuals with
    two EMA memories (differential 3S), windowed 3S statistics;
  * triggered queries: self-match (IS_s -> MO_s at the same price and size),
    ping-pong (MO_s -> MO_~s before MO_s), pre-arranged print (IS_s -> MO_s at
    that price before CO_s/IS_~s/MO_~s), mirror before the book reacts
    (MO_s -> MO_~s within 100 ms before any LO/CO);
  * scheduled runs (survival of the opposite-MO clock over a same-side run,
    then the mirrored run), clocked bot (near-constant wall gaps with constant
    size), marking (MO count / compensator mass in the 60 s before hourly
    boundaries versus random windows).
  * recall evaluation on a planted copy of one reference day
    (``wash_plant.py``), reported next to the false-alarm rates measured on
    the unplanted reference days.

Market-order sides follow the constructor: MO_b hits the bid (a sell).
Thresholds come from the reference days (empirical quantiles); alarms are
raised on the suspect days; everything is summarised per day.

Usage:
  python -m volume_set_mtpp.evaluation.wash_detect --score-dir <dir> --events-dir <dir> \
      --reference "23-25" --suspect "26-29" --out <dir> \
      [--planted-scores <dir> --planted-events <dir> --plant-log <json>]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

GAMMAS = (0.98, 0.998)
CLIP_Q = 0.999
PSI_BLOCK = 64            # consecutive subset gaps per 3S block
MARK_WINDOW_S = 60.0      # seconds before each hourly boundary
N_RANDOM_WINDOWS = 200
RUN_N = 10                # minimum same-side MO run length (scheduled runs)
RUN_MIRROR_S = 120.0      # the mirrored run must start within this many seconds
CLOCK_W = 24              # MO wall gaps per clocked-bot window
CLOCK_CV = 0.25           # coefficient of variation below which gaps count as clocked
CLOCK_SAME = 0.8          # fraction of equal sizes required
CLOCK_MIN_GAP_S = 0.05       # mean wall gap below which a regular window is a burst, not a clock
MIRROR_HORIZON_S = 0.1    # mirror query horizon
ALT_N = 6                 # minimum length of a strict side-alternation run (ping-pong)
ALT_SUM_MIN = 5.0         # summed winner surprise (nats) that flags an alternation run (p < 0.7%)
MATCHED_U = 0.01          # U threshold for matched self-matches / price-matched pre-arranged prints
MATCH_TOL = 0.05          # relative size tolerance for a matched self-match

# Triggered-gap catalogue: name -> (trigger subset, A subset, B subsets or None)
# Sides are instantiated for s in {b, a}; `~` means the opposite side.  A
# market order's side is the side of the book it hits, so a self-match is
# IS_s followed by MO_s.
TRIGGER_QUERIES = {
    "self_match":   ("IS_{s}", "MO_{s}", None),
    "ping_pong":    ("MO_{s}", "MO_{~s}", ["MO_{s}"]),
    "prearranged":  ("IS_{s}", "MO_{s}", ["CO1_{s}", "IS_{~s}", "MO_{~s}"]),
    "mirror":       ("MO_{s}", "MO_{~s}", ["LO_b", "LO_a", "CO_b", "CO_a"]),
}
PRICE_MATCHED = {"self_match", "prearranged"}   # A-first additionally requires the same price


def _inst(name: str, s: str) -> str:
    o = "a" if s == "b" else "b"
    return name.replace("{~s}", o).replace("{s}", s)


def ema(x: np.ndarray, gamma: float) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    d = 0.0
    for i, v in enumerate(x):
        d = gamma * d + (1.0 - gamma) * v
        out[i] = d
    return out


def residuals(du: np.ndarray, clip: float | None) -> Tuple[np.ndarray, np.ndarray]:
    r1 = du - 1.0
    r2 = du * du - 2.0
    if clip is not None:
        r2 = np.minimum(r2, clip)
    return r1, r2


def psi_blocks(du: np.ndarray, m: int) -> np.ndarray:
    n = du.size // m
    if n == 0:
        return np.zeros(0)
    b = du[: n * m].reshape(n, m)
    return (b * b).sum(1) / np.maximum(b.sum(1), 1e-12)


def ks_two_sample(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0:
        return float("nan")
    allv = np.sort(np.concatenate([x, y]))
    fx = np.searchsorted(np.sort(x), allv, side="right") / x.size
    fy = np.searchsorted(np.sort(y), allv, side="right") / y.size
    return float(np.abs(fx - fy).max())


def _nanmean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.mean()) if x.size else float("nan")


class Day:
    def __init__(self, path: Path, meta: Dict[str, np.ndarray] | None = None):
        z = np.load(path, allow_pickle=False)
        self.path = path
        self.t = z["t"].astype(np.float64)
        self.t = self.t - self.t[0] if self.t.size else self.t     # seconds since the first arrival
        self.t0_ns = int(z["t0_ns"])
        self.genuine = z["genuine"].astype(bool)
        self.etype = z["etype"].astype(np.int64)
        self.lam_left = z["lam_left"].astype(np.float64)
        self.p_type = z["p_type"].astype(np.float64)
        self.p_sub_left = z["p_sub_left"].astype(np.float64)
        self.Lam_tot = np.nan_to_num(z["Lam_tot"].astype(np.float64), nan=0.0, posinf=0.0)
        self.Lam_sub = np.nan_to_num(z["Lam_sub"].astype(np.float64), nan=0.0, posinf=0.0)
        self.subsets = [str(s) for s in z["subsets"]]
        self.event_names = [str(s) for s in z["event_names"]]
        self.vol = z["vol"].astype(np.float64)
        self.sub_idx = {s: i for i, s in enumerate(self.subsets)}
        name_of = np.array(self.event_names + ["<none>"])
        et = np.where(self.etype >= 0, self.etype, len(self.event_names))
        names = name_of[et]
        self.member = {}
        from volume_set_mtpp.evaluation.wash_score import SUBSETS
        preds = dict(SUBSETS)
        for s in self.subsets:
            self.member[s] = np.array([preds[s](n) if n != "<none>" else False for n in names])
        self.cum_tot = np.cumsum(self.Lam_tot)
        self.cum_sub = np.cumsum(self.Lam_sub, axis=0)
        m = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
        self.date = m.group(1) if m else path.stem
        self.day = int(self.date[-2:])
        self.meta = None
        if meta is not None:
            self.attach_meta(meta)

    def attach_meta(self, meta: Dict[str, np.ndarray]):
        if meta["ts_ns"].size != self.t.size:
            raise ValueError(f"meta rows {meta['ts_ns'].size} != scored rows {self.t.size} for {self.path.name}")
        self.meta = meta

    @property
    def abs_ns(self) -> np.ndarray:
        if self.meta is not None:
            return self.meta["ts_ns"]
        return self.t0_ns + np.round(self.t * 1e9).astype(np.int64)

    # ---- rescaled gaps -------------------------------------------------
    def pooled_gaps(self) -> np.ndarray:
        idx = np.flatnonzero(self.genuine)
        if idx.size < 2:
            return np.zeros(0)
        return np.diff(self.cum_tot[idx])

    def subset_gaps(self, s: str) -> Tuple[np.ndarray, np.ndarray]:
        """(gaps, row index of the arrival closing each gap) for subset s."""
        idx = np.flatnonzero(self.member[s])
        if idx.size < 2:
            return np.zeros(0), idx[1:]
        return np.diff(self.cum_sub[idx, self.sub_idx[s]]), idx[1:]

    def union_cum(self, names: List[str]) -> np.ndarray:
        return self.cum_sub[:, [self.sub_idx[n] for n in names]].sum(axis=1)

    def union_member(self, names: List[str]) -> np.ndarray:
        m = np.zeros(self.t.shape[0], dtype=bool)
        for n in names:
            m |= self.member[n]
        return m

    def union_p_left(self, names: List[str]) -> np.ndarray:
        return self.p_sub_left[:, [self.sub_idx[n] for n in names]].sum(axis=1)

    # ---- triggered gaps -------------------------------------------------
    def triggered(self, trig: str, A: str, B: List[str] | None, price_match: bool = False) -> Dict:
        """For each trigger row: rescaled gap on the A (or A∪B) clock to the next
        arrival in A∪B, who won, the winner surprise -log(p_win/p_{A∪B}), the
        hit row, the wall-clock gap, and size/price match flags."""
        empty = dict(g=np.zeros(0), a_first=np.zeros(0, bool), surprise=np.zeros(0), rows=np.zeros(0, int),
                     hit=np.zeros(0, int), wall=np.zeros(0), size_ok=np.zeros(0, bool), price_ok=np.zeros(0, bool))
        tr = np.flatnonzero(self.member[trig])
        if tr.size == 0:
            return empty
        targets = [A] + (B or [])
        target_rows = np.flatnonzero(self.union_member(targets))
        if target_rows.size == 0:
            return empty
        cum = self.union_cum(targets)
        nxt = np.searchsorted(target_rows, tr, side="right")
        ok = nxt < target_rows.size
        tr = tr[ok]; hit = target_rows[nxt[ok]]
        g = cum[hit] - cum[tr]
        a_first = self.member[A][hit].copy()
        size_ok = np.abs(self.vol[hit] - self.vol[tr]) <= MATCH_TOL * np.maximum(self.vol[tr], 1e-12)
        if self.meta is not None:
            price_ok = self.meta["price"][hit] == self.meta["price"][tr]
        else:
            price_ok = np.ones(tr.size, dtype=bool)
        if price_match and self.meta is not None:
            a_first &= price_ok
        if B:
            pA = self.p_sub_left[hit, self.sub_idx[A]]
            pU = self.union_p_left(targets)[hit]
            p_win = np.where(a_first, pA, pU - pA)
            surprise = -np.log(np.clip(p_win / np.maximum(pU, 1e-12), 1e-12, 1.0))
        else:
            surprise = np.zeros(g.shape[0])
        return dict(g=g, a_first=a_first, surprise=surprise, rows=tr, hit=hit, wall=self.t[hit] - self.t[tr],
                    size_ok=size_ok, price_ok=price_ok)

    # ---- scheduled runs ---------------------------------------------------
    def runs(self, n_min: int = RUN_N, mirror_s: float = RUN_MIRROR_S) -> Dict[str, np.ndarray]:
        """Maximal same-side market-order runs of length >= n_min with the
        survival probability exp(-Lambda_opp) of the opposite-MO clock over the
        run, and whether a mirrored run (>= n_min/2 opposite MOs) starts within
        mirror_s seconds."""
        idx = np.flatnonzero(self.union_member(["MO_b", "MO_a"]))
        out = dict(r0=np.zeros(0, int), r1=np.zeros(0, int), length=np.zeros(0, int), ask=np.zeros(0, bool),
                   p=np.zeros(0), mirrored=np.zeros(0, bool))
        if idx.size < n_min:
            return out
        side = self.member["MO_a"][idx]
        change = np.flatnonzero(np.diff(side.astype(np.int8)) != 0) + 1
        starts = np.concatenate([[0], change]); ends = np.concatenate([change, [idx.size]])
        lengths = ends - starts
        keep = np.flatnonzero(lengths >= n_min)
        if keep.size == 0:
            return out
        r0 = idx[starts[keep]]; r1 = idx[ends[keep] - 1]; ask = side[starts[keep]]
        opp_col = np.where(ask, self.sub_idx["MO_b"], self.sub_idx["MO_a"])
        lam_opp = self.cum_sub[r1, opp_col] - self.cum_sub[r0, opp_col]
        p = np.exp(-lam_opp)
        mirrored = np.zeros(keep.size, dtype=bool)
        for j, k in enumerate(keep):
            if k + 1 < starts.size and lengths[k + 1] >= n_min // 2:
                t_next = self.t[idx[starts[k + 1]]]
                mirrored[j] = (t_next - self.t[r1[j]]) <= mirror_s
        return dict(r0=r0, r1=r1, length=lengths[keep], ask=ask, p=p, mirrored=mirrored)

    # ---- clocked bot ------------------------------------------------------
    def clocked_windows(self, w: int = CLOCK_W) -> Dict[str, np.ndarray]:
        """A clocked volume bot repeats one size at one period, interleaved with
        organic flow.  So: split market orders into same-size sub-streams
        (size rounded to 3 significant digits) and slide a window of w
        consecutive wall gaps over each sub-stream (stride 1).  A window is
        clocked when the coefficient of variation of its gaps is below
        CLOCK_CV and the mean gap is above CLOCK_MIN_GAP_S.  Overlapping
        clocked windows are merged into one episode (r0 = first row, r1 =
        last row, cv / mean_gap of the most regular window, n_mo = market
        orders covered); unflagged windows are logged at stride w/2 so that
        n_windows stays a per-day count of independent windows.  `same` is 1
        by construction and kept for the log."""
        idx_all = np.flatnonzero(self.union_member(["MO_b", "MO_a"]))
        out = dict(r0=np.zeros(0, int), r1=np.zeros(0, int), cv=np.zeros(0), same=np.zeros(0),
                   mean_gap=np.zeros(0), flag=np.zeros(0, bool), size=np.zeros(0), n_mo=np.zeros(0, int))
        if idx_all.size < w + 1:
            return out
        vol = self.vol[idx_all]
        with np.errstate(divide="ignore", invalid="ignore"):
            key = np.where(vol > 0, np.round(vol / 10 ** np.floor(np.log10(np.maximum(vol, 1e-300)) - 2)) *
                           10 ** np.floor(np.log10(np.maximum(vol, 1e-300)) - 2), 0.0)
        R0, R1, CV, MG, SZ, FL, NM = [], [], [], [], [], [], []
        stride = max(w // 2, 1)
        for k in np.unique(key):
            sub = idx_all[key == k]
            if sub.size < w + 1:
                continue
            dt = np.diff(self.t[sub]).astype(np.float64)
            n = dt.size - w + 1
            c1 = np.concatenate([[0.0], np.cumsum(dt)])
            c2 = np.concatenate([[0.0], np.cumsum(dt * dt)])
            s = np.arange(n)
            m = (c1[s + w] - c1[s]) / w
            var = np.maximum((c2[s + w] - c2[s]) / w - m * m, 0.0)
            cv = np.sqrt(var) / np.maximum(m, 1e-12)
            fl = (cv < CLOCK_CV) & (m >= CLOCK_MIN_GAP_S)
            starts = np.flatnonzero(fl & ~np.concatenate([[False], fl[:-1]]))
            for s0 in starts:
                s1 = s0
                while s1 + 1 < n and fl[s1 + 1]:
                    s1 += 1
                j = s0 + int(np.argmin(cv[s0:s1 + 1]))
                R0.append(sub[s0]); R1.append(sub[s1 + w]); CV.append(cv[j]); MG.append(m[j]); SZ.append(k)
                FL.append(True); NM.append(s1 - s0 + w + 1)
            for s0 in np.flatnonzero(~fl)[::stride]:
                R0.append(sub[s0]); R1.append(sub[s0 + w]); CV.append(cv[s0]); MG.append(m[s0]); SZ.append(k)
                FL.append(False); NM.append(w + 1)
        if not R0:
            return out
        r0 = np.asarray(R0); r1 = np.asarray(R1); cv = np.asarray(CV); mg = np.asarray(MG); sz = np.asarray(SZ)
        fl = np.asarray(FL, bool); nm = np.asarray(NM, int)
        order = np.argsort(r0)
        r0, r1, cv, mg, sz, fl, nm = r0[order], r1[order], cv[order], mg[order], sz[order], fl[order], nm[order]
        return dict(r0=r0, r1=r1, cv=cv, same=np.ones(r0.size), mean_gap=mg, flag=fl, size=sz, n_mo=nm)

    # ---- ping-pong alternation runs ------------------------------------------
    def alternations(self, n_min: int = ALT_N) -> Dict[str, np.ndarray]:
        """Maximal runs of consecutive market orders whose side flips at every
        step (length >= n_min), with the sum over the run's transitions of the
        winner surprise -log p(opposite side | history) from the ping-pong query.
        Organic taker flow has positive sign autocorrelation, so long strict
        alternations with large summed surprise are the ping-pong signature."""
        idx = np.flatnonzero(self.union_member(["MO_b", "MO_a"]))
        out = dict(r0=np.zeros(0, int), r1=np.zeros(0, int), length=np.zeros(0, int), surprise_sum=np.zeros(0),
                   surprise_mean=np.zeros(0))
        if idx.size < n_min:
            return out
        side = self.member["MO_a"][idx]
        flip = np.diff(side.astype(np.int8)) != 0            # transition i -> i+1 alternates
        # runs of consecutive True in flip
        f = np.concatenate([[False], flip, [False]]).astype(np.int8)
        d = np.diff(f)
        starts = np.flatnonzero(d == 1); ends = np.flatnonzero(d == -1)   # flip[starts:ends] True
        lengths = ends - starts + 1                                        # MOs in the run
        keep = np.flatnonzero(lengths >= n_min)
        if keep.size == 0:
            return out
        # per-transition surprise: -log p(opposite | at the hit), from the mark head
        pa = self.p_sub_left[idx, self.sub_idx["MO_a"]]; pb = self.p_sub_left[idx, self.sub_idx["MO_b"]]
        pU = pa + pb
        p_hit_side = np.where(side, pa, pb)                                # prob of the realized side at each MO
        sup = -np.log(np.clip(p_hit_side[1:] / np.maximum(pU[1:], 1e-12), 1e-12, 1.0))   # for transition i -> i+1
        ss = np.array([sup[starts[k]:ends[k]].sum() for k in keep])
        return dict(r0=idx[starts[keep]], r1=idx[ends[keep]], length=lengths[keep], surprise_sum=ss,
                    surprise_mean=ss / np.maximum(lengths[keep] - 1, 1))

    # ---- marking test -------------------------------------------------------
    def hourly_windows(self, width: float, n_random: int, rng) -> Dict[str, np.ndarray]:
        """Market-order count / compensator mass and 3S psi inside the `width` s
        before every hour boundary, and inside n_random random windows."""
        t_abs = self.t + (self.t0_ns % (24 * 3600 * 10**9)) / 1e9      # seconds since UTC midnight
        idx = np.flatnonzero(self.union_member(["MO_b", "MO_a"]))
        empty = dict(b_ratio=np.zeros(0), r_ratio=np.zeros(0), b_psi=np.zeros(0), r_psi=np.zeros(0),
                     b_hour=np.zeros(0))
        if idx.size < 4:
            return empty
        cum = self.union_cum(["MO_b", "MO_a"])
        c = cum[idx]; ta = t_abs[idx]
        def stats(lo, hi):
            m = (ta > lo) & (ta <= hi)
            n = int(m.sum())
            # compensator mass over the window on the MO clock, from the last
            # MO before the window to the last MO inside it
            j_lo = np.searchsorted(ta, lo, side="right") - 1
            j_hi = np.searchsorted(ta, hi, side="right") - 1
            lam = (c[j_hi] - c[j_lo]) if (j_hi > j_lo >= 0) else 0.0
            ratio = n / lam if lam > 1e-9 else np.nan
            du = np.diff(c[m]) if n >= 3 else np.zeros(0)
            psi = (du * du).sum() / max(du.sum(), 1e-12) if du.size else np.nan
            return ratio, psi
        bounds = np.arange(3600.0, 24 * 3600.0 + 1, 3600.0)
        bounds = bounds[(bounds > ta.min() + width) & (bounds <= ta.max())]
        b = np.array([stats(h - width, h) for h in bounds]).reshape(-1, 2)
        tmax = float(ta.max())
        r = np.array([stats(x - width, x) for x in rng.uniform(ta.min() + width, tmax, n_random)]).reshape(-1, 2)
        return dict(b_ratio=b[:, 0], b_psi=b[:, 1], b_hour=bounds / 3600.0, r_ratio=r[:, 0], r_psi=r[:, 1])


def day_statistics(d: Day, clip2: Dict[str, float] | None, alpha: float = 0.005) -> Dict:
    """All per-day series the detector thresholds on."""
    out = {"date": d.date, "n_rows": int(d.t.shape[0]), "n_genuine": int(d.genuine.sum()),
           "series": {}, "psi": {}, "trig": {}, "summary": {}}
    clip2 = clip2 or {}
    series = {}
    du = d.pooled_gaps()
    r1, r2 = residuals(du, clip2.get("pooled"))
    series["pooled"] = {"du": du, "r1": r1, "r2": r2}
    for s in d.subsets:
        g, _ = d.subset_gaps(s)
        a, b = residuals(g, clip2.get(s))
        series[s] = {"du": g, "r1": a, "r2": b}
    for name, ser in series.items():
        for gm in GAMMAS:
            ser[f"d1_{gm}"] = ema(ser["r1"], gm) if ser["r1"].size else np.zeros(0)
            ser[f"d2_{gm}"] = ema(ser["r2"], gm) if ser["r2"].size else np.zeros(0)
        out["psi"][name] = psi_blocks(ser["du"], PSI_BLOCK)
        out["summary"][name] = {
            "n_gaps": int(ser["du"].size),
            "mean_du": _nanmean(ser["du"]),
            "mean_du2": _nanmean(ser["du"] ** 2),
            "frac_du_lt_0.01": _nanmean(ser["du"] < 0.01),
            "psi_median": float(np.median(out["psi"][name])) if out["psi"][name].size else float("nan"),
            "psi_min": float(out["psi"][name].min()) if out["psi"][name].size else float("nan"),
        }
    out["series"] = series
    # triggered queries
    for qname, (trig, A, B) in TRIGGER_QUERIES.items():
        for s in ("b", "a"):
            key = f"{qname}_{s}"
            tq = d.triggered(_inst(trig, s), _inst(A, s), [_inst(x, s) for x in B] if B else None,
                             price_match=qname in PRICE_MATCHED)
            out["trig"][key] = tq
            U = 1 - np.exp(-tq["g"])
            summ = {
                "n": int(tq["g"].size),
                "U_lt_0.01": _nanmean(U < 0.01),
                "U_lt_0.001": _nanmean(U < 0.001),
                "a_first_frac": _nanmean(tq["a_first"]),
                "mean_surprise": _nanmean(tq["surprise"]),
            }
            if qname == "self_match":
                matched = tq["a_first"] & tq["size_ok"] & tq["price_ok"]
                summ["matched_frac"] = _nanmean(matched)
                summ["matched_U_lt_0.01"] = _nanmean(matched & (U < MATCHED_U))
                summ["n_matched_U_lt_0.01"] = int((matched & (U < MATCHED_U)).sum())
            if qname == "mirror":
                within = tq["a_first"] & (tq["wall"] <= MIRROR_HORIZON_S)
                summ["within_100ms_frac"] = _nanmean(within)
                summ["within_100ms_U_lt_0.01"] = _nanmean(within & (U < 0.01))
            if qname == "prearranged":
                matched = tq["a_first"] & tq["size_ok"] & tq["price_ok"]
                summ["a_first_U_lt_0.01"] = _nanmean(tq["a_first"] & (U < 0.01))
                summ["n_matched_U_lt_0.01"] = int((matched & (U < MATCHED_U)).sum())
            out["summary"][key] = summ
    # scheduled runs
    rn = d.runs()
    out["runs"] = rn
    out["summary"]["runs"] = {"n": int(rn["p"].size), "n_p_lt_0.01": int((rn["p"] < 0.01).sum()),
                              "n_p_lt_0.01_mirrored": int(((rn["p"] < 0.01) & rn["mirrored"]).sum()),
                              "max_length": int(rn["length"].max()) if rn["length"].size else 0}
    # ping-pong alternation runs
    al = d.alternations()
    out["alt"] = al
    out["summary"]["alt"] = {"n": int(al["length"].size),
                             "max_length": int(al["length"].max()) if al["length"].size else 0,
                             "mean_surprise": _nanmean(al["surprise_mean"])}
    # clocked bot
    cw = d.clocked_windows()
    out["clocked"] = cw
    out["summary"]["clocked"] = {"n_windows": int(cw["flag"].size), "n_flagged": int(cw["flag"].sum()),
                                 "frac_flagged": _nanmean(cw["flag"]),
                                 "min_cv": float(cw["cv"].min()) if cw["cv"].size else float("nan")}
    # marking
    rng = np.random.default_rng(0)
    hw = d.hourly_windows(MARK_WINDOW_S, N_RANDOM_WINDOWS, rng)
    out["marking"] = hw
    br, rr = hw["b_ratio"], hw["r_ratio"]
    br_f, rr_f = br[np.isfinite(br)], rr[np.isfinite(rr)]
    hi = float(np.quantile(rr_f, 1 - alpha)) if rr_f.size else float("nan")
    out["summary"]["marking"] = {"n_boundary": int(br_f.size), "n_random": int(rr_f.size),
                                 "ks_ratio": ks_two_sample(br_f, rr_f),
                                 "ks_psi": ks_two_sample(hw["b_psi"][np.isfinite(hw["b_psi"])],
                                                         hw["r_psi"][np.isfinite(hw["r_psi"])]),
                                 "ratio_boundary_median": float(np.median(br_f)) if br_f.size else float("nan"),
                                 "ratio_random_median": float(np.median(rr_f)) if rr_f.size else float("nan"),
                                 "n_boundary_flagged": int((br_f > hi).sum()) if np.isfinite(hi) else 0,
                                 "random_hi": hi}
    return out


def parse_days(spec: str) -> List[int]:
    days = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-"); days.extend(range(int(a), int(b) + 1))
        else:
            days.append(int(tok))
    return days


def _events_for(score_path: Path, events_dir: Path | None) -> Path | None:
    if events_dir is None:
        return None
    p = events_dir / (score_path.stem + ".jsonl.gz")
    return p if p.exists() else None


def load_meta_for(events_path: Path, meta_cache: Path | None):
    from volume_set_mtpp.evaluation.wash_meta import load_meta
    return load_meta(events_path, meta_cache)


def load_day(score_path: Path, events_dir: Path | None, meta_cache: Path | None) -> Day:
    ev = _events_for(score_path, events_dir)
    meta = None
    if ev is not None:
        from volume_set_mtpp.evaluation.wash_meta import load_meta
        meta = load_meta(ev, meta_cache)
    return Day(score_path, meta)


# ---------------------------------------------------------------------------
# recall on the planted day
# ---------------------------------------------------------------------------
def evaluate_planted(dp: Day, plant_log: Dict, thr_trig: Dict, alpha: float, thr_alt: float | None = None) -> Dict:
    abs_ns = dp.abs_ns
    def row_of(t_ns: int) -> int:
        j = int(np.searchsorted(abs_ns, t_ns))
        cands = [k for k in (j - 1, j, j + 1) if 0 <= k < abs_ns.size]
        k = min(cands, key=lambda k: abs(int(abs_ns[k]) - t_ns))
        return k if abs(int(abs_ns[k]) - t_ns) <= 2000 else -1
    # per-query lookups: trigger row -> index
    tq_cache: Dict[str, Dict] = {}
    def tq_for(qname, s):
        key = f"{qname}_{s}"
        if key not in tq_cache:
            trig, A, B = TRIGGER_QUERIES[qname]
            tq = dp.triggered(_inst(trig, s), _inst(A, s), [_inst(x, s) for x in B] if B else None,
                              price_match=qname in PRICE_MATCHED)
            tq["lookup"] = {int(r): i for i, r in enumerate(tq["rows"])}
            tq_cache[key] = tq
        return tq_cache[key]
    def trig_flag(qname, s, row, need_a=True, horizon=None, matched=False):
        tq = tq_for(qname, s); i = tq["lookup"].get(row)
        if i is None:
            return False, {}
        tt = thr_trig.get(f"{qname}_{s}", {})
        U = 1 - np.exp(-tq["g"][i])
        low = tt.get("U_lo") is not None and U < tt["U_lo"]
        high = tt.get("surprise_hi") is not None and tq["surprise"][i] > tt["surprise_hi"]
        ok = (tq["a_first"][i] or not need_a) and (low or high)
        if matched:
            # the rare combination is the match itself; condition on it and use a fixed tail
            ok = bool(tq["a_first"][i] and tq["size_ok"][i] and tq["price_ok"][i] and U < MATCHED_U)
        if horizon is not None:
            ok = ok and tq["wall"][i] <= horizon
        return bool(ok), {"U": float(U), "surprise": float(tq["surprise"][i]), "a_first": bool(tq["a_first"][i]),
                          "wall": float(tq["wall"][i]), "size_ok": bool(tq["size_ok"][i]), "price_ok": bool(tq["price_ok"][i])}
    runs = dp.runs(); cw = dp.clocked_windows(); al = dp.alternations()
    hw = dp.hourly_windows(MARK_WINDOW_S, N_RANDOM_WINDOWS, np.random.default_rng(0))
    rr = hw["r_ratio"][np.isfinite(hw["r_ratio"])]
    mark_hi = float(np.quantile(rr, 1 - alpha)) if rr.size else float("inf")
    per_pattern: Dict[str, Dict] = {}
    details = []
    for inst in plant_log["log"]:
        pat = inst["pattern"]; rows = [row_of(int(t)) for t in inst["t_ns"]]
        side = inst.get("side", "a")
        mapped = all(r >= 0 for r in rows)
        det, info = False, {}
        if not mapped:
            info = {"unmapped": True}
        elif pat == "self_match":
            det, info = trig_flag("self_match", side, rows[0], need_a=False, matched=True)
        elif pat == "prearranged":
            det, info = trig_flag("prearranged", side, rows[0], matched=True)
        elif pat == "mirror":
            det, info = trig_flag("mirror", side, rows[0], horizon=MIRROR_HORIZON_S)
        elif pat == "ping_pong":
            flags = []
            for k, r in enumerate(rows[:-1]):
                s = "a" if k % 2 == 0 else "b"   # planted MO sides alternate a, b, a, ...
                f, _ = trig_flag("ping_pong", s, r); flags.append(f)
            lo, hi = min(rows), max(rows)
            ov = (al["r1"] >= lo) & (al["r0"] <= hi) if al["length"].size else np.zeros(0, bool)
            alt_thr = max(thr_alt or 0.0, ALT_SUM_MIN)
            alt_hit = bool(ov.any() and (al["surprise_sum"][ov] > alt_thr).any())
            det = sum(flags) >= 2 or alt_hit
            info = {"n_flagged": int(sum(flags)), "n_triggers": len(flags), "alt_runs_overlap": int(ov.sum()),
                    "alt_max_surprise_sum": float(al["surprise_sum"][ov].max()) if ov.any() else float("nan"),
                    "alt_threshold": alt_thr}
        elif pat == "scheduled":
            lo, hi = min(rows), max(rows)
            ov = (runs["r1"] >= lo) & (runs["r0"] <= hi) if runs["p"].size else np.zeros(0, bool)
            det = bool(((runs["p"] < 0.01) & ov).any())
            info = {"n_runs_overlap": int(ov.sum()),
                    "min_p": float(runs["p"][ov].min()) if ov.any() else float("nan"),
                    "mirrored": bool((ov & runs["mirrored"]).any())}
        elif pat == "clocked":
            lo, hi = min(rows), max(rows)
            ov = (cw["r1"] >= lo) & (cw["r0"] <= hi) if cw["flag"].size else np.zeros(0, bool)
            det = bool((cw["flag"] & ov).any())
            info = {"n_windows_overlap": int(ov.sum()), "min_cv": float(cw["cv"][ov].min()) if ov.any() else float("nan")}
        elif pat == "marking":
            h_ns = int(inst["t_ns"][0]) + 10 * 10**9
            hour = round((h_ns % (24 * 3600 * 10**9)) / 3.6e12)
            j = np.flatnonzero(np.abs(hw["b_hour"] - hour) < 1e-6)
            ratio = float(hw["b_ratio"][j[0]]) if j.size else float("nan")
            det = np.isfinite(ratio) and ratio > mark_hi
            info = {"hour": hour, "ratio": ratio, "random_hi": mark_hi}
        pp = per_pattern.setdefault(pat, {"n": 0, "detected": 0, "unmapped": 0})
        pp["n"] += 1; pp["detected"] += int(det); pp["unmapped"] += int(not mapped)
        details.append({"pattern": pat, "rows": rows[:3], "detected": bool(det), **info})
    for pp in per_pattern.values():
        pp["recall"] = pp["detected"] / pp["n"] if pp["n"] else float("nan")
    return {"per_pattern": per_pattern, "instances": details}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score-dir", required=True)
    ap.add_argument("--events-dir", default=None, help="events jsonl.gz dir (prices, best quotes); optional")
    ap.add_argument("--reference", required=True, help="reference days, e.g. '23-25'")
    ap.add_argument("--suspect", required=True, help="suspect days, e.g. '26-29'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.005, help="two-sided tail per state")
    ap.add_argument("--label", default="")
    ap.add_argument("--planted-scores", default=None, help="scores dir of the planted day")
    ap.add_argument("--planted-events", default=None, help="events dir of the planted day")
    ap.add_argument("--plant-log", default=None)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    events_dir = Path(args.events_dir) if args.events_dir else None
    meta_cache = out / "meta"
    files = sorted(Path(args.score_dir).glob("*.npz"))
    ref_days, sus_days = parse_days(args.reference), parse_days(args.suspect)
    days = [load_day(f, events_dir, meta_cache) for f in files if int(re.search(r"-(\d{2})\.npz$", f.name).group(1)) in ref_days + sus_days]
    ref = [d for d in days if d.day in ref_days]
    sus = [d for d in days if d.day in sus_days]
    if not ref or not sus:
        raise SystemExit(f"need reference and suspect days; found days {[d.day for d in days]}")
    print(f"days: reference {[d.date for d in ref]} suspect {[d.date for d in sus]} meta={'yes' if ref[0].meta is not None else 'no'}", flush=True)

    # clip level for r2 from the reference pooled/subset gaps
    clip2 = {}
    names = ["pooled"] + ref[0].subsets
    for n in names:
        g = np.concatenate([(d.pooled_gaps() if n == "pooled" else d.subset_gaps(n)[0]) for d in ref])
        clip2[n] = float(np.quantile(g * g - 2.0, CLIP_Q)) if g.size else None

    ref_stats = [day_statistics(d, clip2, args.alpha) for d in ref]
    sus_stats = [day_statistics(d, clip2, args.alpha) for d in sus]

    # thresholds: per series, per state, two-sided empirical quantiles on reference
    thr = {}
    for n in names:
        thr[n] = {}
        for gm in GAMMAS:
            for k in ("d1", "d2"):
                key = f"{k}_{gm}"
                v = np.concatenate([st["series"][n][key] for st in ref_stats if st["series"][n][key].size])
                if v.size:
                    thr[n][key] = (float(np.quantile(v, args.alpha)), float(np.quantile(v, 1 - args.alpha)))
    thr_trig = {}
    for key in sus_stats[0]["trig"].keys():
        g = np.concatenate([st["trig"][key]["g"] for st in ref_stats])
        sp = np.concatenate([st["trig"][key]["surprise"] for st in ref_stats])
        thr_trig[key] = {"U_lo": float(np.quantile(1 - np.exp(-g), args.alpha)) if g.size else None,
                         "surprise_hi": float(np.quantile(sp, 1 - args.alpha)) if sp.size and sp.max() > 0 else None}

    # alternation-run threshold: upper alpha quantile of the summed surprise on reference days
    alt_ref = np.concatenate([st["alt"]["surprise_sum"] for st in ref_stats])
    thr_alt = float(np.quantile(alt_ref, 1 - args.alpha)) if alt_ref.size >= 20 else None
    alt_thr_eff = max(thr_alt or 0.0, ALT_SUM_MIN)

    rows = []
    alarms = []
    for st, d in list(zip(ref_stats, ref)) + list(zip(sus_stats, sus)):
        role = "reference" if d in ref else "suspect"
        row = {"label": args.label, "date": st["date"], "role": role,
               "n_rows": st["n_rows"], "n_genuine": st["n_genuine"]}
        for n in names:
            ser = st["series"][n]
            for gm in GAMMAS:
                for k in ("d1", "d2"):
                    key = f"{k}_{gm}"
                    v = ser[key]
                    if v.size and key in thr[n]:
                        lo, hi = thr[n][key]
                        exc = (v < lo) | (v > hi)
                        row[f"{n}.{key}.exceed"] = float(exc.mean())
                        row[f"{n}.{key}.mean"] = float(v.mean())
                        if role == "suspect" and exc.any():
                            starts = np.flatnonzero(exc & ~np.concatenate([[False], exc[:-1]]))
                            _, rows_idx = (d.pooled_gaps(), np.flatnonzero(d.genuine)[1:]) if n == "pooled" else d.subset_gaps(n)
                            for s0 in starts:
                                ridx = int(rows_idx[s0]) if s0 < rows_idx.size else -1
                                alarms.append({"date": st["date"], "series": n, "state": key,
                                               "row": ridx, "t_s": float(d.t[ridx]) if ridx >= 0 else float("nan"),
                                               "value": float(v[s0]),
                                               "side": "low" if v[s0] < lo else "high"})
            for kk, vv in st["summary"][n].items():
                row[f"{n}.{kk}"] = vv
        for key, tq in st["trig"].items():
            for kk, vv in st["summary"][key].items():
                row[f"{key}.{kk}"] = vv
            tt = thr_trig[key]
            if tq["g"].size and tt["U_lo"] is not None:
                U = 1 - np.exp(-tq["g"])
                row[f"{key}.U_below_ref"] = float((U < tt["U_lo"]).mean())
                row[f"{key}.a_first_U_below_ref"] = float((tq["a_first"] & (U < tt["U_lo"])).mean())
            if tq["surprise"].size and tt["surprise_hi"] is not None:
                row[f"{key}.surprise_above_ref"] = float((tq["surprise"] > tt["surprise_hi"]).mean())
        for blk in ("runs", "alt", "clocked", "marking"):
            for kk, vv in st["summary"][blk].items():
                row[f"{blk}.{kk}"] = vv
        al = st["alt"]
        row["alt.n_above_ref"] = int((al["surprise_sum"] > alt_thr_eff).sum()) if al["length"].size else 0
        rows.append(row)

    keys = sorted({k for r in rows for k in r.keys()}, key=lambda k: (k not in ("label", "date", "role"), k))
    with (out / "per_day.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with (out / "alarms.csv").open("w", newline="") as f:
        if alarms:
            w = csv.DictWriter(f, fieldnames=list(alarms[0].keys())); w.writeheader(); w.writerows(alarms)

    # recall on the planted day
    recall = None
    if args.planted_scores and args.plant_log:
        pfiles = sorted(Path(args.planted_scores).glob("*.npz"))
        if pfiles:
            dp = load_day(pfiles[0], Path(args.planted_events) if args.planted_events else None, out / "meta_planted")
            plant_log = json.loads(Path(args.plant_log).read_text())
            recall = evaluate_planted(dp, plant_log, thr_trig, args.alpha, thr_alt)
            # false-alarm counterparts on the unplanted reference days
            fa = {"self_match": {"matched_U_lt_0.01_per_reference_day": _nanmean(
                      [st["summary"]["self_match_b"]["n_matched_U_lt_0.01"] + st["summary"]["self_match_a"]["n_matched_U_lt_0.01"]
                       for st in ref_stats])},
                  "prearranged": {"matched_U_lt_0.01_per_reference_day": _nanmean(
                      [st["summary"]["prearranged_b"].get("n_matched_U_lt_0.01", 0) + st["summary"]["prearranged_a"].get("n_matched_U_lt_0.01", 0)
                       for st in ref_stats])}}
            for pat, (qn, nd) in {"mirror": ("mirror", True), "ping_pong": ("ping_pong", True)}.items():
                vals = []
                for st in ref_stats:
                    for s in ("b", "a"):
                        k = f"{qn}_{s}"; tq = st["trig"][k]; tt = thr_trig[k]
                        if not tq["g"].size or tt["U_lo"] is None:
                            continue
                        U = 1 - np.exp(-tq["g"])
                        f_ = (U < tt["U_lo"]) | ((tq["surprise"] > tt["surprise_hi"]) if tt["surprise_hi"] is not None else False)
                        if nd:
                            f_ &= tq["a_first"]
                        if pat == "mirror":
                            f_ &= tq["wall"] <= MIRROR_HORIZON_S
                        vals.append(float(f_.mean()))
                fa.setdefault(pat, {})["per_trigger_rate_reference"] = _nanmean(vals)
            fa["ping_pong"]["alt_runs_above_ref_per_reference_day"] = _nanmean(
                [int((st["alt"]["surprise_sum"] > alt_thr_eff).sum()) for st in ref_stats])
            fa["scheduled"] = {"runs_p_lt_0.01_per_reference_day": _nanmean([st["summary"]["runs"]["n_p_lt_0.01"] for st in ref_stats])}
            fa["clocked"] = {"windows_flagged_per_reference_day": _nanmean([st["summary"]["clocked"]["n_flagged"] for st in ref_stats])}
            fa["marking"] = {"boundaries_flagged_per_reference_day": _nanmean([st["summary"]["marking"]["n_boundary_flagged"] for st in ref_stats])}
            recall["false_alarms"] = fa
            (out / "recall.json").write_text(json.dumps(recall, indent=1, default=float))

    summary = {"label": args.label, "alpha": args.alpha, "gammas": GAMMAS, "psi_block": PSI_BLOCK,
               "reference_days": [d.date for d in ref], "suspect_days": [d.date for d in sus],
               "thresholds": thr, "trigger_thresholds": thr_trig, "clip_r2": clip2, "alt_threshold": alt_thr_eff,
               "n_alarm_episodes": len(alarms),
               "recall": {k: v for k, v in recall["per_pattern"].items()} if recall else None,
               "false_alarms": recall.get("false_alarms") if recall else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # compact console table
    hdr = (f"{'date':11s} {'role':9s} {'genuine':>8s} {'pool.du':>7s} {'pool.psi':>8s} {'MOb.psi':>7s} {'MOa.psi':>7s} "
           f"{'self.mtch':>9s} {'ping.b<ref':>10s} {'alt>ref':>7s} {'mirr100ms':>9s} {'runs<.01':>8s} {'clocked':>7s} {'mark.ks':>7s} {'mark.fl':>7s}")
    print(hdr)
    def g(r, k, fmt="{:7.3f}", na="    nan"):
        v = r.get(k)
        return fmt.format(v) if isinstance(v, (int, float)) and np.isfinite(v) else na
    for r in rows:
        print(f"{r['date']:11s} {r['role']:9s} {r['n_genuine']:8d} {g(r,'pooled.mean_du')} {g(r,'pooled.psi_median','{:8.3f}')} "
              f"{g(r,'MO_b.psi_median')} {g(r,'MO_a.psi_median')} "
              f"{g(r,'self_match_b.n_matched_U_lt_0.01','{:4d}','  na')}/{g(r,'self_match_a.n_matched_U_lt_0.01','{:<4d}','na  ')} "
              f"{g(r,'ping_pong_b.a_first_U_below_ref','{:10.3f}')} {g(r,'alt.n_above_ref','{:7d}')} {g(r,'mirror_b.within_100ms_U_lt_0.01','{:9.3f}')} "
              f"{g(r,'runs.n_p_lt_0.01','{:8d}')} {g(r,'clocked.n_flagged','{:7d}')} {g(r,'marking.ks_ratio')} {g(r,'marking.n_boundary_flagged','{:7d}')}")
    print(f"alarm episodes on suspect days: {len(alarms)}  -> {out}")
    if recall:
        print("recall on planted day: " + ", ".join(f"{k} {v['detected']}/{v['n']}" for k, v in recall["per_pattern"].items()))
        print("reference false-alarm rates: " + json.dumps(recall["false_alarms"], default=float))


if __name__ == "__main__":
    main()
