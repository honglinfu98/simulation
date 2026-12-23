#!/usr/bin/env python3
"""Tables and figures of the photon-counting model (Methods and Evaluation,
Sections 4 and 6 since the Notation section became Section 2 on 2026-12-02).

Reads the local copies of the cluster results of the centred mimic2 run
(experiments/mimic2_centred_7d, jobs 7879836-48, finished 2026-11-30):

  iclr_review/mimic2_centred_results/centred/tasks/<coin>/mimic2-s<seed>/
      genuine_mimic2-s<seed>.json              prediction on the test day
      sf_r<1..3>/stylized_facts_mimic2-s<seed>.json   calibrated roll-outs
      field_trace.json                         field diagnostics, real and simulated
      train/config.json                        configuration and starting scales
  iclr_review/mimic2_centred_results/centred/train_logs_summary.txt   per-epoch losses
  iclr_review/mimic2_centred_results/calibration_logs.txt             calibration probes

Prints every number used in the tables of Sections 4 and 6 and of Appendix A,
and writes

  figs/fig_pc_method.pdf   the rate law, a gap with its thinning proposals, and
                           energy growth of centred against uncentred jumps
                           (computed from the definitions, no data)
  figs/fig_pc_cal.pdf      calibration probes of the nine checkpoints
  figs/fig_pc_fano.pdf     Fano factor against the window
  figs/fig_pc_modes.pdf    share of the released arrivals by memory

Run from the paper/ directory:  python3 scripts/pc_results.py
"""
import json
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
RES = os.path.join(ROOT, "iclr_review", "mimic2_centred_results")
TASKS = os.path.join(RES, "centred", "tasks")
FIGS = os.path.join(PAPER, "figs")
COINS = ["btc", "eth", "sol"]
SEEDS = [1, 2, 3]
WINDOWS = [1, 2, 5, 10, 20, 50]
T975_2 = 4.302652729911275          # t quantile, 2 degrees of freedom

# Series colours: the first three categorical slots of the chart palette
# (checked with validate_palette.js: CVD and normal-vision separation pass;
# seeds also differ by marker, and every plotted value is in a table).
C_SEED = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
M_SEED = {1: "o", 2: "s", 3: "^"}
INK = "#222222"
MUTED = "#8a8a8a"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def load(coin, seed, name):
    with open(os.path.join(TASKS, coin, f"mimic2-s{seed}", name)) as fh:
        return json.load(fh)


def ci(vals):
    v = np.asarray(vals, dtype=float)
    return float(v.mean()), float(T975_2 * v.std(ddof=1) / math.sqrt(len(v)))


def pm(vals, nd=3):
    m, h = ci(vals)
    return f"${m:.{nd}f}\\pm{h:.{nd}f}$"


def hawkes_fano(nu, w, gam, Ts):
    """Fano factor of a linear Hawkes process with kernel nu * sum_j w_j gam_j exp(-gam_j u)
    (as in centred/analysis/mimic2_fano_terms.py):
    F(T) = 1 + (2 / pi) int_0^inf [H(x / T) - 1] (1 - cos x) / x^2 dx,  H = 1 / |1 - phi_hat|^2."""
    w = np.asarray(w, dtype=np.float64)
    gam = np.asarray(gam, dtype=np.float64)

    def hm1(om):
        ph = np.zeros(om.shape, dtype=np.complex128)
        for wj, gj in zip(w, gam):
            if wj > 0:
                ph += nu * wj / (1.0 + 1j * om / gj)
        return 1.0 / np.abs(1.0 - ph) ** 2 - 1.0

    xa = np.concatenate([np.logspace(-9, 0, 4001)[:-1], np.linspace(1.0, 400 * np.pi, 400001)])
    xb = np.logspace(np.log10(400 * np.pi), 16, 40001)
    trap = getattr(np, "trapezoid", None) or np.trapz
    out = []
    for T in Ts:
        fa = hm1(xa / T) * 2.0 * np.sin(0.5 * xa) ** 2 / xa ** 2
        fb = hm1(xb / T) / xb ** 2
        out.append(1.0 + (2.0 / np.pi) * (trap(fa, xa) + trap(fb, xb)))
    return out


# --------------------------------------------------------------------------- data
def calibration_log():
    """{(coin, seed): {"target": r, "probes": [(k, rate)], "kappa": k, "verify": r}} of the centred run."""
    out, key = {}, None
    with open(os.path.join(RES, "calibration_logs.txt")) as fh:
        for line in fh:
            m = re.match(r"@@ (\S+) (\S+) s(\d)", line)
            if m:
                key = (m.group(2), int(m.group(3))) if m.group(1) == "mimic2_centred_7d" else None
                if key:
                    out[key] = {"probes": []}
                continue
            if key is None:
                continue
            m = re.search(r"CALIBRATE_RATE target ([\d.]+)", line)
            if m:
                out[key]["target"] = float(m.group(1))
            m = re.search(r"CAL probe k=([\d.]+) -> rate ([\d.]+)", line)
            if m:
                out[key]["probes"].append((float(m.group(1)), float(m.group(2))))
            m = re.search(r"CALIBRATED sim-time rate scale k=([\d.]+)", line)
            if m:
                out[key]["kappa"] = float(m.group(1))
            m = re.search(r"CAL_VERIFY_OK val-side full-scale rate ([\d.]+) within ([\d.]+)%", line)
            if m:
                out[key]["verify"] = float(m.group(1))
                out[key]["miss"] = float(m.group(2))
    return out


def training_log():
    """{(coin, seed): {"train": [...], "val": [...], "train_s": [...], "val_s": [...], ...}}."""
    out, key = {}, None
    with open(os.path.join(RES, "centred", "train_logs_summary.txt")) as fh:
        for line in fh:
            m = re.match(r"@@ (\S+) s(\d)", line)
            if m:
                key = (m.group(1), int(m.group(2)))
                out[key] = {"train": [], "val": [], "train_s": [], "val_s": []}
                continue
            m = re.search(r"Average train loss: (-?[\d.]+)\s+\((\d+)s", line)
            if m:
                out[key]["train"].append(float(m.group(1)))
                out[key]["train_s"].append(float(m.group(2)))
            m = re.search(r"Stateful validation took (\d+)s", line)
            if m:
                out[key]["val_s"].append(float(m.group(1)))
            m = re.search(r"Average validation loss: (-?[\d.]+)", line)
            if m:
                out[key]["val"].append(float(m.group(1)))
            m = re.search(r"Target rate measured from TRAIN split: ([\d.]+)", line)
            if m:
                out[key]["rate"] = float(m.group(1))
            m = re.search(r"Created (\d+) (train|val|test) sequences \[day split: \d+ zones, (\d+) events", line)
            if m:
                out[key][m.group(2) + "_windows"] = int(m.group(1))
                out[key][m.group(2) + "_events"] = int(m.group(3))
    return out


def collect():
    D = {}
    for c in COINS:
        for s in SEEDS:
            g = load(c, s, f"genuine_mimic2-s{s}.json")
            sf = [load(c, s, f"sf_r{r}/stylized_facts_mimic2-s{s}.json") for r in (1, 2, 3)]
            D[(c, s)] = {"gen": g, "sf": sf, "trace": load(c, s, "field_trace.json"),
                         "cfg": load(c, s, "train/config.json")}
    return D


# --------------------------------------------------------------------------- report
def report(D, CAL, TR):
    print("=" * 30, "DATA")
    for c in COINS:
        t = TR[(c, 1)]
        day = 86400.0
        print(f"{c}: train {t['train_events']:,} ({t['train_windows']} windows, rate {t['rate']:.2f}/s), "
              f"val {t['val_events']:,} ({t['val_windows']} w, {t['val_events'] / day:.2f}/s), "
              f"test {t['test_events']:,} ({t['test_windows']} w, {t['test_events'] / day:.2f}/s); "
              f"window span train {1024 / t['rate']:.1f}s; signed fraction {D[(c, 1)]['cfg']['intf_signed_fraction']:.4f}; "
              f"init {D[(c, 1)]['cfg']['mimic2_init_scales']}")

    print("=" * 30, "TRAINING (validation loss per window by epoch; best epoch)")
    for c in COINS:
        for s in SEEDS:
            t = TR[(c, s)]
            v = t["val"][:12]
            best = int(np.argmin(v)) + 1
            print(f"{c} s{s}: best epoch {best} val {min(v):.1f} ({min(v) / 1024:.4f}/arrival); first {v[0]:.1f} last {v[-1]:.1f}; "
                  f"train s/epoch {np.mean(t['train_s']):.0f}, val s/epoch {np.mean(t['val_s']):.0f}, "
                  f"total h {(sum(t['train_s']) + sum(t['val_s'])) / 3600:.2f}; val by epoch {[round(x) for x in v]}")

    print("=" * 30, "PREDICTION per checkpoint and mean +- CI")
    keys = [("overall_nll_per_event", 3), ("time_nll_per_event", 3), ("mark_nll_per_event", 3),
            ("time_rescaling_ks", 3), ("compensator_mean_u", 3), ("compensator_var_u", 2),
            ("genuine_mark_accuracy", 3), ("genuine_mark_perplexity", 1), ("time_mae_seconds", 4)]
    for c in COINS:
        for s in SEEDS:
            g = D[(c, s)]["gen"]
            print(f"{c} s{s}: n={g['n_genuine_events']:,} " + "  ".join(f"{k.split('_per_')[0]}={g[k]:.{nd}f}" for k, nd in keys))
        print(f"{c} mean: " + "  ".join(f"{k.split('_per_')[0]}={pm([D[(c, s)]['gen'][k] for s in SEEDS], nd)}" for k, nd in keys))
        row = " & ".join(pm([D[(c, s)]["gen"][k] for s in SEEDS], nd) for k, nd in keys[:3])
        print("  latex:", row)

    print("=" * 30, "CALIBRATION")
    for c in COINS:
        for s in SEEDS:
            k = CAL[(c, s)]
            p = sorted(k["probes"])
            r1 = [r for kk, r in k["probes"] if abs(kk - 1.0) < 1e-9][0]
            sim = np.mean([x["headline"]["F0 mean event rate (ev/s)"]["model"] for x in D[(c, s)]["sf"]])
            print(f"{c} s{s}: target {k['target']:.2f} rate@1 {r1:.1f} ({r1 / k['target']:.2f}) probes {len(p)} kappa {k['kappa']:.4f} "
                  f"verify {k['verify']:.1f} ({k['miss']:.1f}%) test rollouts {sim:.1f}")

    print("=" * 30, "ROLL-OUTS: thinning, branching ratio, mean-rate law")
    for c in COINS:
        for s in SEEDS:
            d = D[(c, s)]
            th = [x["thinning_stats"] for x in d["sf"]]
            tr = d["trace"]
            kap = d["sf"][0]["rate_scale_k"]
            acc = np.mean([t["accept_rate"] for t in th])
            ppa = np.mean([t["proposals_per_arrival"] for t in th])
            rate = np.mean([t["rate"] for t in th])
            nb = np.mean([t["sim_n_branch"] for t in th])
            law = np.mean([t["sim_stationary_rate"] for t in th])
            mx = max(t["max_rate"] for t in th)
            print(f"{c} s{s}: kappa {kap:.4f} accept {acc:.3f} proposals/arrival {ppa:.2f} rounds/step "
                  f"{np.mean([t['thinning_rounds_per_step'] for t in th]):.2f} rate {rate:.2f} nu_sim {nb:.4f} "
                  f"law {law:.2f} (rel {abs(law - rate) / rate * 100:.2f}%) dark {th[0]['dark_rate']:.2f} "
                  f"max_rate {mx:.3g} ceiling {th[0]['lam_star']:.3g} first/second half "
                  f"{np.mean([t['first_half_over_second_half'] for t in th]):.3f} arrivals {sum(t['arrivals'] for t in th):,} | "
                  f"nu_real {tr['real']['n_branch']:.4f} nu_trace_sim {tr['simulated']['n_branch']:.4f} "
                  f"inv_norm real {tr['real']['mean_inv_norm']:.3f} sim {tr['simulated']['mean_inv_norm']:.3f}")

    print("=" * 30, "FANO (pooled F5 from stylized facts; within from the trace)")
    for c in COINS:
        real_p = np.mean([[x["headline"]["F5 Fano at scales"]["real"] for x in D[(c, s)]["sf"]] for s in SEEDS], axis=(0, 1))
        tr0 = D[(c, 1)]["trace"]["real"]["fano"]
        real_w = [tr0[str(w)]["within"] for w in WINDOWS]
        real_tp = [tr0[str(w)]["pooled"] for w in WINDOWS]
        print(f"{c} real pooled (sf, events) " + " ".join(f"{v:.1f}" for v in real_p))
        print(f"{c} real pooled (trace, arrivals) " + " ".join(f"{v:.1f}" for v in real_tp))
        print(f"{c} real within " + " ".join(f"{v:.1f}" for v in real_w))
        for s in SEEDS:
            mp = np.mean([x["headline"]["F5 Fano at scales"]["model"] for x in D[(c, s)]["sf"]], axis=0)
            rp = np.mean([x["headline"]["F5 Fano at scales"]["real"] for x in D[(c, s)]["sf"]], axis=0)
            f = D[(c, s)]["trace"]["simulated"]["fano"]
            mw = [f[str(w)]["within"] for w in WINDOWS]
            sim = D[(c, s)]["trace"]["simulated"]
            hk = hawkes_fano(sim["n_branch"], sim["energy_out_share"], 2.0 / np.asarray(sim["memories"]), WINDOWS)
            print(f"{c} s{s} pooled " + " ".join(f"{v:.1f}" for v in mp) + " | ratio " + " ".join(f"{a / b:.3f}" for a, b in zip(mp, rp)))
            print(f"{c} s{s} within " + " ".join(f"{v:.1f}" for v in mw) + " | ratio " + " ".join(f"{a / b:.3f}" for a, b in zip(mw, real_w)))
            print(f"{c} s{s} hawkes " + " ".join(f"{v:.1f}" for v in hk) + f" | 1/(1-nu)^2 {1 / (1 - sim['n_branch']) ** 2:.1f}")

    print("=" * 30, "STYLIZED FACTS (mean over checkpoints of the mean over roll-out seeds)")
    heads = ["F0 mean event rate (ev/s)", "F1 |ACF r| lags1-10 (≈0)", "F2 excess kurtosis (>0)", "F2 Hill index",
             "F3 skewness", "F6 ACF|r| lags1-10 (>0)", "F7 rescaled kurtosis", "F8 ACF|r| decay exponent",
             "F9 leverage lags1-10", "F10 corr(activity,|r|)", "F11 timescale asym (>0)"]
    for c in COINS:
        for h in heads:
            per = [np.mean([x["headline"][h]["model"] for x in D[(c, s)]["sf"]]) for s in SEEDS]
            real = np.mean([[x["headline"][h]["real"] for x in D[(c, s)]["sf"]] for s in SEEDS])
            print(f"{c} {h:32s} real {real:9.4f}  model {np.mean(per):9.4f}  [{min(per):.4f}, {max(per):.4f}]  seeds {' '.join(f'{v:.4f}' for v in per)}")
        a1 = np.mean([[x["facts_real"]["f1_acf_returns"][0] for x in D[(c, s)]["sf"]] for s in SEEDS])
        m1 = [np.mean([x["facts_model"]["f1_acf_returns"][0] for x in D[(c, s)]["sf"]]) for s in SEEDS]
        print(f"{c} lag-1 ACF of r: real {a1:.4f} model {' '.join(f'{v:.4f}' for v in m1)}")

    print("=" * 30, "FIELD: centring and counts per second")
    for c in COINS:
        for s in SEEDS:
            tr = D[(c, s)]["trace"]
            for side in ("real", "simulated"):
                x = tr[side]
                q = x["count_quantiles"]
                ce = x["centring"]
                print(f"{c} s{s} {side:9s}: ch cross/self {ce['channel_cross_over_self']:+.4f} mean/rms {ce['channel_mean_over_rms']:.4f} | "
                      f"bg {ce['background_cross_over_self']:+.4f} {ce['background_mean_over_rms']:.4f} | rate {x['rate']:.2f} "
                      f"q5 {q['5']:.0f} q50 {q['50']:.0f} q95 {q['95']:.0f} q99 {q['99']:.0f} max {q['100']:.0f} "
                      f"quiet {x['quiet_share']:.4f} burst {x['burst_second_share']:.4f} top1% {x['arrivals_in_top1pct_seconds']:.3f} "
                      f"top5% {x['arrivals_in_top5pct_seconds']:.3f} channel in-share {x['channel_energy_in_share']:.3f}")

    print("=" * 30, "FIELD: share of released arrivals by memory (channel + background) and cross/self")
    for c in COINS:
        for s in SEEDS:
            tr = D[(c, s)]["trace"]
            for side in ("real", "simulated"):
                o = np.asarray(tr[side]["energy_out_share"])
                tot = o[:9] + o[9:]
                cs = np.asarray(tr[side]["cross_over_self"])
                print(f"{c} s{s} {side:9s} out " + " ".join(f"{v:.4f}" for v in tot) + f" | channel total {o[:9].sum():.3f} | >=1s {tot[6:].sum():.4f} "
                      f"<=0.1s {tot[:6].sum():.4f} | cross/self ch 1,10,100s " + " ".join(f"{v:.2f}" for v in cs[6:9]) +
                      " bg " + " ".join(f"{v:.2f}" for v in cs[15:18]))

    print("=" * 30, "PARAMETERS at the best checkpoint (from the simulated trace header)")
    for c in COINS:
        for s in SEEDS:
            th = D[(c, s)]["sf"][0]["thinning_stats"]
            kap = D[(c, s)]["sf"][0]["rate_scale_k"]
            print(f"{c} s{s}: kappa*gain {th['lam_star'] / 2e6:.1f} -> gain {th['lam_star'] / 2e6 / kap:.1f}; dark rate (kappa-scaled) {th['dark_rate']:.2f} -> {th['dark_rate'] / kap:.2f}")


# --------------------------------------------------------------------------- LaTeX rows
def latex_rows(D, CAL, TR):
    import csv
    A = {"btc": "BTC", "eth": "ETH", "sol": "SOL"}
    print("=" * 30, "LATEX: data (tab:pc-data)")
    rows = list(csv.DictReader(open(os.path.join(RES, "event_build_days.tsv")), delimiter="\t"))
    for c in COINS:
        R = [r for r in rows if r["pair"] == c + "usdt"]
        f = lambda k: sum(int(r[k]) for r in R)
        t = TR[(c, 1)]
        ev = f("events")
        co, lo, is_, mo = f("CO_top") + f("CO_out"), f("LO_top") + f("LO_out"), f("IS_top") + f("IS_out"), f("MO")
        outk = f("CO_out") + f("LO_out") + f("IS_out")
        print(f"{A[c]} & ${t['train_events']:,}$ & ${t['val_events']:,}$ & ${t['test_events']:,}$ & "
              f"${t['rate']:.1f}$ & ${t['val_events'] / 86400:.1f}$ & ${t['test_events'] / 86400:.1f}$ & ${ev / f('arrivals'):.2f}$ & "
              f"${100 * lo / ev:.1f}$ & ${100 * co / ev:.1f}$ & ${100 * is_ / ev:.1f}$ & ${100 * mo / ev:.2f}$ & ${100 * outk / ev:.1f}$\\\\".replace(",", "{,}"))
        print(f"   emptying share of top-K CO {f('CO_emptying_top') / f('CO_top'):.3f}; windows {t['train_windows']}/{t['val_windows']}/{t['test_windows']}; steps/epoch {t['train_windows'] / 64:.0f}")

    print("=" * 30, "LATEX: training (tab:pc-train)")
    for c in COINS:
        for s in SEEDS:
            t = TR[(c, s)]
            v = t["val"][:12]
            best = int(np.argmin(v)) + 1
            hrs = (sum(t["train_s"]) + sum(t["val_s"])) / 3600
            print(f"{A[c] if s == 1 else ''} & {s} & ${t['train'][0] / 1024:.3f}$ & ${t['train'][-1] / 1024:.3f}$ & ${v[0] / 1024:.3f}$ & ${min(v) / 1024:.3f}$ & {best} & "
                  f"${v[-1] / 1024:.3f}$ & ${np.mean(t['train_s']) / 60:.1f}$ & ${np.mean(t['val_s']) / 60:.1f}$ & ${hrs:.1f}$\\\\")

    print("=" * 30, "LATEX: prediction (tab:pc-pred)")
    keys = [("overall_nll_per_event", 3), ("time_nll_per_event", 3), ("mark_nll_per_event", 3), ("time_rescaling_ks", 3),
            ("compensator_mean_u", 3), ("compensator_var_u", 2), ("genuine_mark_accuracy", 3),
            ("genuine_mark_perplexity", 1), ("time_mae_seconds", 4)]
    for c in COINS:
        for s in SEEDS:
            g = D[(c, s)]["gen"]
            print(f"{A[c] if s == 1 else ''} & {s} & " + " & ".join(f"${g[k]:.{nd}f}$" for k, nd in keys) + "\\\\")
        print(" & mean & " + " & ".join(pm([D[(c, s)]["gen"][k] for s in SEEDS], nd) for k, nd in keys) + "\\\\")

    print("=" * 30, "LATEX: calibration and sampler (tab:pc-cal)")
    for c in COINS:
        for s in SEEDS:
            k = CAL[(c, s)]
            th = [x["thinning_stats"] for x in D[(c, s)]["sf"]]
            r1 = [r for kk, r in k["probes"] if abs(kk - 1.0) < 1e-9][0]
            rate = np.mean([t["rate"] for t in th]); law = np.mean([t["sim_stationary_rate"] for t in th])
            print(f"{A[c] if s == 1 else ''} & {s} & ${r1:.1f}$ & {len(k['probes'])} & ${k['kappa']:.3f}$ & ${k['verify']:.1f}$ & ${k['miss']:.1f}$ & "
                  f"${rate:.1f}$ & ${np.mean([t['sim_n_branch'] for t in th]):.3f}$ & ${law:.1f}$ & ${100 * np.mean([t['accept_rate'] for t in th]):.0f}$ & "
                  f"${np.mean([t['proposals_per_arrival'] for t in th]):.2f}$ & ${max(t['max_rate'] for t in th):.1e}$ & ${np.mean([t['first_half_over_second_half'] for t in th]):.2f}$\\\\")
        print(f"   target {CAL[(c, 1)]['target']:.2f}")

    print("=" * 30, "LATEX: Fano within sequence (tab:pc-fano)")
    for c in COINS:
        tr0 = D[(c, 1)]["trace"]["real"]["fano"]
        rw = [tr0[str(w)]["within"] for w in WINDOWS]
        real_p = np.mean([[x["headline"]["F5 Fano at scales"]["real"] for x in D[(c, s)]["sf"]] for s in SEEDS], axis=(0, 1))
        print(f"{A[c]} & real, within & " + " & ".join(f"${v:.0f}$" for v in rw) + " & -- & -- \\\\")
        print(f" & real, pooled & " + " & ".join(f"${v:.0f}$" for v in real_p) + " & -- & -- \\\\")
        for s in SEEDS:
            sim = D[(c, s)]["trace"]["simulated"]
            mw = [sim["fano"][str(w)]["within"] for w in WINDOWS]
            mp = np.mean([x["headline"]["F5 Fano at scales"]["model"] for x in D[(c, s)]["sf"]], axis=0)
            rp = np.mean([x["headline"]["F5 Fano at scales"]["real"] for x in D[(c, s)]["sf"]], axis=0)
            hk = hawkes_fano(sim["n_branch"], sim["energy_out_share"], 2.0 / np.asarray(sim["memories"]), [50])[0]
            print(f" & model, seed {s} & " + " & ".join(f"${v:.0f}$ (${v / r:.2f}$)" for v, r in zip(mw, rw)) +
                  f" & ${mp[0] / rp[0]:.2f}$, ${mp[-1] / rp[-1]:.2f}$ & ${hk:.0f}$ \\\\")

    print("=" * 30, "LATEX: counts per second (tab:pc-counts)")
    for c in COINS:
        x = D[(c, 1)]["trace"]["real"]
        q = x["count_quantiles"]; m = x["rate"]
        print(f"{A[c]} & real & ${m:.1f}$ & " + " & ".join(f"${q[k] / m:.2f}$" for k in ("5", "50", "95", "99", "100")) +
              f" & ${100 * x['quiet_share']:.1f}$ & ${100 * x['arrivals_in_top1pct_seconds']:.1f}$ & ${100 * x['arrivals_in_top5pct_seconds']:.1f}$\\\\")
        for s in SEEDS:
            x = D[(c, s)]["trace"]["simulated"]
            q = x["count_quantiles"]; m = x["rate"]
            print(f" & seed {s} & ${m:.1f}$ & " + " & ".join(f"${q[k] / m:.2f}$" for k in ("5", "50", "95", "99", "100")) +
                  f" & ${100 * x['quiet_share']:.2f}$ & ${100 * x['arrivals_in_top1pct_seconds']:.1f}$ & ${100 * x['arrivals_in_top5pct_seconds']:.1f}$\\\\")

    print("=" * 30, "LATEX: stylized facts (tab:pc-sf)")
    heads = [("F1 |ACF r| lags1-10 (≈0)", 3), ("F6 ACF|r| lags1-10 (>0)", 3), ("F8 ACF|r| decay exponent", 2),
             ("F9 leverage lags1-10", 3), ("F10 corr(activity,|r|)", 2), ("F2 excess kurtosis (>0)", 0),
             ("F7 rescaled kurtosis", 0), ("F2 Hill index", 2), ("F3 skewness", 2), ("F11 timescale asym (>0)", 3)]
    for h, nd in heads:
        cells = []
        for c in COINS:
            per = [np.mean([x["headline"][h]["model"] for x in D[(c, s)]["sf"]]) for s in SEEDS]
            real = np.mean([[x["headline"][h]["real"] for x in D[(c, s)]["sf"]] for s in SEEDS])
            cells.append(f"${real:.{nd}f}$ & ${np.mean(per):.{nd}f}$ & $[{min(per):.{nd}f},\\,{max(per):.{nd}f}]$")
        print(f"{h} & " + " & ".join(cells) + "\\\\")
    cells = []
    for c in COINS:
        a1 = np.mean([[x["facts_real"]["f1_acf_returns"][0] for x in D[(c, s)]["sf"]] for s in SEEDS])
        m1 = [np.mean([x["facts_model"]["f1_acf_returns"][0] for x in D[(c, s)]["sf"]]) for s in SEEDS]
        cells.append(f"${a1:.3f}$ & ${np.mean(m1):.3f}$ & $[{min(m1):.3f},\\,{max(m1):.3f}]$")
    print("lag-1 ACF of r & " + " & ".join(cells) + "\\\\")

    print("=" * 30, "LATEX: field diagnostics (tab:pc-field)")
    for c in COINS:
        for s in SEEDS:
            tr = D[(c, s)]["trace"]
            cells = []
            for side in ("real", "simulated"):
                x = tr[side]; ce = x["centring"]
                o = np.asarray(x["energy_out_share"]); tot = o[:9] + o[9:]
                cells.append(f"${x['n_branch']:.3f}$ & ${x['mean_inv_norm']:.3f}$ & ${ce['channel_mean_over_rms']:.3f}$ & ${ce['channel_cross_over_self']:+.3f}$ & "
                             f"${ce['background_mean_over_rms']:.3f}$ & ${ce['background_cross_over_self']:+.3f}$ & ${100 * tot[4]:.0f}$ & ${100 * tot[6:].sum():.1f}$")
            print(f"{A[c] if s == 1 else ''} & {s} & " + " & ".join(cells) + "\\\\")
    print("   slow-mode cross/self on the real stream (10 s and 100 s modes, channel and background): ",
          min(min(np.asarray(D[k]['trace']['real']['cross_over_self'])[[7, 8, 16, 17]]) for k in D),
          max(max(np.asarray(D[k]['trace']['real']['cross_over_self'])[[7, 8, 16, 17]]) for k in D))
    print("   same in the roll-outs: ",
          min(min(np.asarray(D[k]['trace']['simulated']['cross_over_self'])[[7, 8, 16, 17]]) for k in D),
          max(max(np.asarray(D[k]['trace']['simulated']['cross_over_self'])[[7, 8, 16, 17]]) for k in D))
    print("   all modes, roll-outs, |cross/self| max: ", max(np.abs(np.asarray(D[k]['trace']['simulated']['cross_over_self'])).max() for k in D))
    for side in ("real", "simulated"):
        v10 = [100 * (np.asarray(D[k]['trace'][side]['energy_out_share'])[4] + np.asarray(D[k]['trace'][side]['energy_out_share'])[13]) for k in D]
        vs = [100 * (np.asarray(D[k]['trace'][side]['energy_out_share'])[6:9].sum() + np.asarray(D[k]['trace'][side]['energy_out_share'])[15:18].sum()) for k in D]
        vf = [100 * (np.asarray(D[k]['trace'][side]['energy_out_share'])[:6].sum() + np.asarray(D[k]['trace'][side]['energy_out_share'])[9:15].sum()) for k in D]
        ch = [100 * D[k]['trace'][side]['channel_energy_in_share'] for k in D]
        print(f"   {side}: 10ms share {min(v10):.0f}-{max(v10):.0f}%; >=1s share {min(vs):.1f}-{max(vs):.1f}%; <=0.1s {min(vf):.1f}-{max(vf):.1f}%; channel in-share {min(ch):.0f}-{max(ch):.0f}%")


# --------------------------------------------------------------------------- figures
def fig_method():
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.75))

    # (a) rate of one mode against its energy
    E = np.logspace(-3, 3, 400)
    ax[0].plot(E, E / (1 + E), color=INK)
    ax[0].plot(E, E, color=MUTED, ls="--", lw=0.8)
    ax[0].axhline(1.0, color=MUTED, ls=":", lw=0.8)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_ylim(1e-3, 3); ax[0].set_xlim(1e-3, 1e3)
    ax[0].set_xlabel(r"energy $\phi_j^2$ of one mode")
    ax[0].set_ylabel(r"rate / $(2\kappa\varsigma\,\omega_j)$")
    ax[0].set_title("(a) rate of one mode", loc="left")
    ax[0].text(0.012, 2.2e-3, "linear in the energy", color=MUTED, fontsize=6.2)
    ax[0].text(18, 0.36, "ceiling", color=MUTED, fontsize=6.2)

    # (b) a gap: the rate only falls; thinning under the local bound
    # (one proposal per bound here; the implementation draws blocks of eight)
    mem = np.array([0.002, 0.02, 0.2]); om = 1.0 / mem
    phi0 = np.array([0.9, 0.5, 0.35]); gain = 2.0; dark = 15.0

    def lam(u):
        e = phi0 ** 2 * np.exp(-2 * np.outer(np.atleast_1d(u), om))
        return gain * ((2 * om * e).sum(1) / (1 + e.sum(1)) + dark)

    def draw(seed):
        r = np.random.default_rng(seed)
        t, bt, bv, rej = 0.0, [0.0], [float(lam(0.0)[0])], []
        for _ in range(400):
            b = float(lam(t)[0])
            t_new = t + r.exponential(1.0 / b)
            bt.append(t_new); bv.append(b)
            if r.random() <= float(lam(t_new)[0]) / b:
                return bt, bv, rej, (t_new, float(lam(t_new)[0]))
            rej.append((t_new, float(lam(t_new)[0])))
            t = t_new
            bt.append(t_new); bv.append(float(lam(t_new)[0]))
        return bt, bv, rej, None

    for seed in range(1000):          # first seed whose gap shows three rejections before the arrival
        bt, bv, rej, acc = draw(seed)
        if acc is not None and len(rej) == 3 and 8e-3 < acc[0] < 16e-3:
            break
    u = np.linspace(0, acc[0] * 1.35, 600)
    ax[1].plot(u * 1e3, lam(u), color=INK, label=r"rate $\lambda$")
    ax[1].plot(np.array(bt) * 1e3, bv, color=C_SEED[1], lw=0.9, label="local bound")
    ax[1].plot([r[0] * 1e3 for r in rej], [r[1] for r in rej], ls="none", marker="x", ms=4, color=C_SEED[2], label="rejected")
    ax[1].plot([acc[0] * 1e3], [acc[1]], ls="none", marker="o", ms=3.8, color=C_SEED[3], label="accepted")
    ax[1].set_xlim(0, acc[0] * 1.35e3); ax[1].set_ylim(0, None)
    ax[1].set_xlabel("time since the last arrival (ms)")
    ax[1].set_ylabel(r"rate (events/s)")
    ax[1].set_title("(b) a gap and its proposals", loc="left")
    ax[1].legend(frameon=False, loc="upper right", handlelength=1.6)

    # (c) energy after k arrivals inside one memory
    k = np.arange(1, 201)
    n_rep = 4000
    signs = rng.choice([-1.0, 1.0], size=(n_rep, k.size))
    cen = (np.cumsum(signs, axis=1) ** 2).mean(0)
    c0 = 0.73 / math.sqrt(1 - 0.73 ** 2)       # common part over centred rms when mean/rms = 0.73
    unc = ((np.cumsum(signs + c0, axis=1)) ** 2).mean(0)
    ax[2].plot(k, cen, color=C_SEED[1], label="centered")
    ax[2].plot(k, unc, color=C_SEED[2], label="with a common part")
    ax[2].plot(k, k, color=MUTED, ls=":", lw=0.8)
    ax[2].plot(k, (c0 * k) ** 2, color=MUTED, ls="--", lw=0.8)
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlabel(r"arrivals $k$ inside one memory")
    ax[2].set_ylabel(r"mean energy / $\mathbb{E}J^2$")
    ax[2].set_title("(c) energy that jumps build", loc="left")
    ax[2].text(60, 18, r"$\propto k$", color=MUTED, fontsize=6.5)
    ax[2].text(11, 700, r"$\propto k^2$", color=MUTED, fontsize=6.5)
    ax[2].set_ylim(0.6, 3e5)
    ax[2].legend(frameon=False, loc="upper left", handlelength=1.6)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIGS, "fig_pc_method.pdf"))
    plt.close(fig)


def fig_cal(CAL):
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.7), sharey=True)
    for a, c in zip(ax, COINS):
        for s in SEEDS:
            k = CAL[(c, s)]
            p = {}
            for kk, r in k["probes"]:
                p.setdefault(round(kk, 4), []).append(r)
            ks = sorted(p)
            a.plot(ks, [np.mean(p[x]) / k["target"] for x in ks], color=C_SEED[s], marker=M_SEED[s], ms=3,
                   label=f"seed {s}")
        a.axhline(1.0, color=MUTED, ls=":", lw=0.8)
        a.set_yscale("log")
        a.set_xlabel(r"multiplier $\kappa$")
        a.set_title(c.upper(), loc="left")
        a.set_yticks([0.25, 0.5, 1, 2, 4]); a.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
        a.minorticks_off()
    ax[0].set_ylabel("probe rate / target")
    ax[0].legend(frameon=False, loc="upper left", handlelength=1.6)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(FIGS, "fig_pc_cal.pdf"))
    plt.close(fig)


def fig_fano(D):
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.95), sharey=True)
    for a, c in zip(ax, COINS):
        real_p = np.mean([[x["headline"]["F5 Fano at scales"]["real"] for x in D[(c, s)]["sf"]] for s in SEEDS], axis=(0, 1))
        tr0 = D[(c, 1)]["trace"]["real"]["fano"]
        a.plot(WINDOWS, real_p, color=INK, ls="--", marker="D", ms=2.6, label="real, pooled")
        a.plot(WINDOWS, [tr0[str(w)]["within"] for w in WINDOWS], color=INK, marker="D", ms=2.6, label="real, within sequence")
        hk_all = []
        for s in SEEDS:
            sim = D[(c, s)]["trace"]["simulated"]
            a.plot(WINDOWS, [sim["fano"][str(w)]["within"] for w in WINDOWS], color=C_SEED[s], marker=M_SEED[s], ms=3,
                   label=f"model, seed {s}")
            hk_all.append(hawkes_fano(sim["n_branch"], sim["energy_out_share"], 2.0 / np.asarray(sim["memories"]), WINDOWS))
        a.plot(WINDOWS, np.mean(hk_all, axis=0), color=MUTED, ls=":", lw=1.0, label="linear Hawkes, same memory")
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xticks(WINDOWS); a.set_xticklabels([str(w) for w in WINDOWS])
        a.minorticks_off()
        a.set_xlabel(r"window $\Delta$ (s)")
        a.set_title(c.upper(), loc="left")
    ax[0].set_ylabel(r"Fano factor $F(\Delta)$")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.02), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIGS, "fig_pc_fano.pdf"))
    plt.close(fig)


def fig_modes(D):
    mem_lab = [r"1$\mu$s", r"10$\mu$s", r"0.1ms", "1ms", "10ms", "0.1s", "1s", "10s", "100s"]
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.8), sharey=True)
    x = np.arange(9); w = 0.38
    for a, c in zip(ax, COINS):
        real = np.mean([np.asarray(D[(c, s)]["trace"]["real"]["energy_out_share"]) for s in SEEDS], axis=0)
        sim = np.mean([np.asarray(D[(c, s)]["trace"]["simulated"]["energy_out_share"]) for s in SEEDS], axis=0)
        a.bar(x - w / 2 - 0.01, real[:9] + real[9:], w, color=MUTED, label="real history (teacher forcing)")
        a.bar(x + w / 2 + 0.01, sim[:9] + sim[9:], w, color=C_SEED[1], label="model's own roll-outs")
        a.set_yscale("log"); a.set_ylim(3e-6, 1.5)
        a.set_xticks(x); a.set_xticklabels(mem_lab, rotation=45, ha="right")
        a.set_xlabel("memory of the mode")
        a.set_title(c.upper(), loc="left")
        a.minorticks_off()
    ax[0].set_ylabel("share of released arrivals")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), handlelength=1.2)
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIGS, "fig_pc_modes.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    D = collect()
    CAL = calibration_log()
    TR = training_log()
    report(D, CAL, TR)
    latex_rows(D, CAL, TR)
    fig_method()
    fig_cal(CAL)
    fig_fano(D)
    fig_modes(D)
    print("figures written to", FIGS)
