"""Tables of section 6 of physics_spec/mimic3_mimic4_table.md (prediction and stylized facts).

Reads the copies in physics_spec/mimic3_mimic4_results/ of the cluster files
    experiments/mimic4_7d/ALL_REPORTS.txt                         (written 2026-12-05 10:27 GMT)
    experiments/{mimic3_7d,mimic4_7d}/<coin>/<model>-s<seed>/sf_r<k>/stylized_facts_*.json
copied from the cluster on 2026-12-07, and prints the tables as markdown.

    python3 physics_spec/mimic3_mimic4_results_tables.py

Prediction: the rows of the report for the test day.  The mean is the
report's own "mean over checkpoints", the range is over the per-checkpoint
rows (three training seeds).  Stylized facts: every checkpoint is first
averaged over its rollout seeds, then mean and range over checkpoints.

Order book tables (added 2026-12-10): the test day by class of event, the
fitted mimic4 by class of event (channel_lines_mimic4_7d.txt, the diagnostics
line of every mimic4 training log on the test day), and the fitted mimic3 by
memory (the diagnostics block of the report).
"""
from __future__ import annotations

import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "mimic3_mimic4_results")
REPORT = os.path.join(ROOT, "ALL_REPORTS_mimic4_7d.txt")
COINS = ["btc", "eth", "sol"]
MODELS = [("mimic3", "mimic3_7d"), ("mimic4", "mimic4_7d")]
SCALES = [1, 2, 5, 10, 20, 50]
PCOLS = ["NLL", "timeNLL", "markNLL", "KS", "mean_u", "ACC", "tMAE"]


def fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def g(x):
    """Three significant digits."""
    if not fin(x):
        return "nan"
    a = abs(x)
    if a >= 999.5:
        return f"{x:,.0f}"
    if a >= 9.995:
        return f"{x:.1f}"
    if a >= 0.9995:
        return f"{x:.2f}"
    if a >= 0.00995:
        return f"{x:.3f}"
    return f"{x:.4f}"


def cell(vals, fmt=g, mean=None):
    vals = [v for v in vals if fin(v)]
    if not vals:
        return "nan"
    m = sum(vals) / len(vals) if mean is None else mean
    if len(vals) == 1:
        return fmt(m)
    return f"{fmt(m)} ({fmt(min(vals))} to {fmt(max(vals))})"


# ----------------------------------------------------------------------------- prediction
def prediction():
    """rows[coin][model] = list of per-seed dicts; means[coin][model] = the report's mean row;
    diag[coin][model] = list of (checkpoint, text of the first diagnostics line on the test day)."""
    rows, means, diag = {}, {}, {}
    coin, block, last_ck = None, None, None
    for line in open(REPORT):
        m = re.match(r"#+ (btc|eth|sol)\s*$", line)
        if m:
            coin, block = m.group(1), None
            rows.setdefault(coin, {}); means.setdefault(coin, {}); diag.setdefault(coin, {})
            continue
        if coin is None:
            continue
        if line.startswith("prediction on the test split"):
            block = "rows"; continue
        if line.startswith("mean over checkpoints"):
            block = "means"; continue
        if line.startswith("Fano factor of the event count"):
            block = None
        m = re.match(r"\s+(mimic[34])\s+(mimic[34]-s\d|n=\d)\s+(.*)$", line)
        if m and block in ("rows", "means"):
            nums = list(map(float, re.findall(r"-?\d+\.\d+", m.group(3))[-7:]))
            if block == "rows":
                rows[coin].setdefault(m.group(1), []).append(dict(zip(PCOLS, nums), ck=m.group(2)))
            else:
                means[coin][m.group(1)] = dict(zip(PCOLS, nums))
        m = re.match(r"\s+(mimic[34]) (mimic[34]-s\d)\s+\[Test epoch 0\]", line)
        if m:
            last_ck = (m.group(1), m.group(2)); continue
        if last_ck and "data rate" in line:
            diag[coin].setdefault(last_ck[0], []).append((last_ck[1], line.strip()))
            last_ck = None
    return rows, means, diag


def prediction_table(rows, means, diag):
    spec = [("NLL", "NLL per arrival", lambda x: f"{x:.3f}"),
            ("timeNLL", "time part", lambda x: f"{x:.3f}"),
            ("markNLL", "type part", lambda x: f"{x:.3f}"),
            ("ACC", "type accuracy", lambda x: f"{x:.3f}"),
            ("KS", "KS distance of the rescaled gaps", lambda x: f"{x:.3f}"),
            ("mean_u", "mean rescaled gap", lambda x: f"{x:.3f}"),
            ("tMAE", "error of the expected gap (s)", lambda x: f"{x:.4f}")]
    print("| metric | model | BTC | ETH | SOL |")
    print("|---|---|---|---|---|")
    for key, name, fmt in spec:
        for i, (model, _) in enumerate(MODELS):
            cells = [cell([r[key] for r in rows[c][model]], fmt, mean=means[c][model][key]) for c in COINS]
            print(f"| {name if i == 0 else ''} | {model} | " + " | ".join(cells) + " |")
    print()
    print("| mimic4 minus mimic3 | BTC | ETH | SOL |")
    print("|---|---|---|---|")
    for key, name in (("NLL", "NLL per arrival"), ("timeNLL", "time part"), ("markNLL", "type part")):
        print(f"| {name} | " + " | ".join(f"{means[c]['mimic4'][key] - means[c]['mimic3'][key]:+.3f}" for c in COINS) + " |")
    print()
    rate = {}
    for c in COINS:
        rs = {float(re.search(r"data rate ([\d.]+)/s", t).group(1)) for m in diag[c] for _, t in diag[c][m]}
        assert len(rs) == 1, rs
        rate[c] = rs.pop()
    print("| reference: Poisson process at the rate of the test day | BTC | ETH | SOL |")
    print("|---|---|---|---|")
    print("| arrivals per second on the test day | " + " | ".join(f"{rate[c]:.2f}" for c in COINS) + " |")
    print("| time part of its NLL, 1 - log(rate) | " + " | ".join(f"{1 - math.log(rate[c]):.3f}" for c in COINS) + " |")
    for model, _ in MODELS:
        print(f"| {model} time part below it by | "
              + " | ".join(f"{(1 - math.log(rate[c])) - means[c][model]['timeNLL']:.3f}" for c in COINS) + " |")
    print()
    for c in COINS:
        gains = [float(re.search(r"gain s ([\d.]+)", t).group(1)) for _, t in diag[c]["mimic3"]]
        ceil4 = [float(re.search(r"ceiling ([\d.e+]+)/s", t).group(1)) for _, t in diag[c]["mimic4"]]
        ref4 = [float(re.search(r"reference rate ([\d.]+)/s", t).group(1)) for _, t in diag[c]["mimic4"]]
        dark3 = [float(re.search(r"dark rate ([\d.]+)/s", t).group(1)) for _, t in diag[c]["mimic3"]]
        print(f"  {c}: mimic3 fitted gain {gains}, reference rate {dark3}; mimic4 reference rate {ref4}, sum of upper band ends {ceil4}")


# ----------------------------------------------------------------------------- stylized facts
def rows_of(d):
    fm, fr = d["facts_model"], d["facts_real"]
    out = {}
    put = lambda name, m, r: out.__setitem__(name, (m, r))
    h = d["headline"]["F0 mean event rate (ev/s)"]
    put("F0 arrival rate (per s)", h["model"], h["real"])
    put("F1 ACF of r, lag 1", fm["f1_acf_returns"][0], fr["f1_acf_returns"][0])
    put("F1 mean abs ACF of r, lags 1 to 10", fm["f1_mean_abs_acf_1_10"], fr["f1_mean_abs_acf_1_10"])
    put("F2 Hill index", fm["f2_hill_index"], fr["f2_hill_index"])
    put("F3 skewness", fm["f3_skewness"], fr["f3_skewness"])
    for i, s in enumerate(SCALES):
        put(f"F4 excess kurtosis, {s} s", fm["f4_kurtosis_vs_scale"][i], fr["f4_kurtosis_vs_scale"][i])
    for i, s in enumerate(SCALES):
        put(f"F5 Fano factor, {s} s", fm["f5_fano_vs_scale"][i], fr["f5_fano_vs_scale"][i])
    put("F6 ACF of abs r, lag 1", fm["f6_acf_abs_returns"][0], fr["f6_acf_abs_returns"][0])
    put("F6 mean ACF of abs r, lags 1 to 10", fm["f6_mean_acf_abs_1_10"], fr["f6_mean_acf_abs_1_10"])
    put("F7 excess kurtosis of rescaled r", fm["f7_rescaled_kurtosis"], fr["f7_rescaled_kurtosis"])
    put("F8 decay exponent of ACF of abs r", fm["f8_powerlaw_exponent"], fr["f8_powerlaw_exponent"])
    put("F9 leverage, lag 1", fm["f9_leverage"][0], fr["f9_leverage"][0])
    put("F9 mean leverage, lags 1 to 10", fm["f9_mean_leverage_1_10"], fr["f9_mean_leverage_1_10"])
    put("F10 corr(activity, abs r)", fm["f10_volume_volatility_corr"], fr["f10_volume_volatility_corr"])
    put("F11 time-scale asymmetry", fm["f11_timescale_asymmetry"], fr["f11_timescale_asymmetry"])
    re_ = lambda m, r: abs(m - r) / (abs(r) + 1e-9)
    es = [re_(a, b) for a, b in zip(fm["f5_fano_vs_scale"], fr["f5_fano_vs_scale"])]
    t = d.get("thinning_stats", {})
    out["@relative error of the rate (F0)"] = (re_(h["model"], h["real"]), None)
    out["@relative error of the Fano factor, mean over the six windows"] = (sum(es) / len(es), None)
    out["@relative error of F6, lags 1 to 10"] = (re_(fm["f6_mean_acf_abs_1_10"], fr["f6_mean_acf_abs_1_10"]), None)
    out["@relative error of F1, lags 1 to 10"] = (re_(fm["f1_mean_abs_acf_1_10"], fr["f1_mean_abs_acf_1_10"]), None)
    out["@calibrated kappa"] = (d.get("rate_scale_k"), None)
    out["@simulated rate over the validation-day target"] = (h["model"] / d["calibrate_rate_target"], None)
    out["@arrivals triggered per arrival (branching ratio)"] = (t.get("sim_n_branch"), None)
    out["@highest activity reached (per s)"] = (t.get("max_rate"), None)
    out["@arrivals in the first half over the second half"] = (t.get("first_half_over_second_half"), None)
    out["#noise floor of F1"] = (fm["f1_mean_abs_acf_noise_floor"], None)
    out["#validation-day target (per s)"] = (d["calibrate_rate_target"], None)
    out["#real sequences"] = (d["real_sequences"], None)
    out["#Hill index of Gaussian data"] = (fm["f2_hill_gaussian_reference"], None)
    return out


def load_facts():
    """res[coin][model][checkpoint][row] = list over rollout seeds; real[coin][row]."""
    res, real, meta = {}, {}, {}
    for coin in COINS:
        res[coin], real[coin] = {}, {}
        for model, exp in MODELS:
            res[coin][model] = {}
            for ck in sorted(glob.glob(os.path.join(ROOT, exp, coin, model + "-s*"))):
                files = sorted(glob.glob(os.path.join(ck, "sf_r[0-9]", "*.json")))
                if not files:
                    continue
                acc = {}
                for f in files:
                    d = json.load(open(f))
                    assert d["statistics"] == "within sequence" and d["facts_model"]["f5_fano_kind"] == "within sequence", f
                    assert d["rollout_duration"] == 600.0 and d["burn_in"] == 900.0 and d["thinning_stats"]["n_seq"] == 32, f
                    assert d["bucket_seconds"] == 1.0 and d["calibrate_split"] == "val", f
                    for k, (m, r) in rows_of(d).items():
                        acc.setdefault(k, []).append(m)
                        if r is not None:
                            real[coin].setdefault(k, set()).add(round(r, 10) if fin(r) else "nan")
                res[coin][model][os.path.basename(ck)] = acc
                meta[(coin, model, os.path.basename(ck))] = len(files)
        for k, v in real[coin].items():
            assert len(v) == 1, (coin, k, v)                 # the real side is the same in every file
    return res, real, meta


def ck_means(res, coin, model, k):
    """Checkpoint means (finite rollouts only), number of finite rollouts, number of rollouts."""
    means, n_fin, n_all = [], 0, 0
    for ck, acc in res[coin][model].items():
        vals = [v for v in acc[k] if fin(v)]
        n_all += len(acc[k]); n_fin += len(vals)
        if vals:
            means.append(sum(vals) / len(vals))
    return means, n_fin, n_all


def facts_tables(res, real, meta):
    for coin in COINS:
        n = {m: len(res[coin][m]) for m, _ in MODELS}
        print(f"\n**{coin.upper()}** (checkpoints with rollouts: mimic3 {n['mimic3']}, mimic4 {n['mimic4']})\n")
        print("| fact | real | mimic3 | mimic4 |")
        print("|---|---|---|---|")
        keys = [k for k in next(iter(res[coin]["mimic4"].values())) if k[0] not in "@#"]
        closer = {"mimic3": [], "mimic4": []}
        apart = {"mimic3": [], "mimic4": []}
        for k in keys:
            r = list(real[coin][k])[0]
            cells, dist, rng = [], {}, {}
            for model, _ in MODELS:
                means, n_fin, n_all = ck_means(res, coin, model, k)
                c = cell(means)
                if 0 < n_fin < n_all:
                    c = f"{g(sum(means) / len(means))} (defined in {n_fin} of {n_all} rollouts)"
                elif n_fin == 0:
                    c = "not defined"
                cells.append(c)
                if means and r != "nan" and n_fin == n_all:
                    dist[model] = abs(sum(means) / len(means) - r)
                    rng[model] = (min(means), max(means))
            if len(dist) == 2:
                best = min(dist, key=dist.get)
                closer[best].append(k)
                (a0, a1), (b0, b1) = rng["mimic3"], rng["mimic4"]
                if a1 < b0 or b1 < a0:                        # the ranges over checkpoints do not overlap
                    apart[best].append(k)
            print(f"| {k} | {g(r) if r != 'nan' else 'not defined'} | " + " | ".join(cells) + " |")
        short = lambda ks: ", ".join(x.split(" ")[0] + ("@" + x.split(", ")[-1] if x.startswith(("F4", "F5")) else
                                                        (" lag1" if "lag 1" in x else (" 1-10" if "1 to 10" in x else "")))
                                     for x in ks)
        print(f"\n  closer to real (both defined): mimic3 {len(closer['mimic3'])}, mimic4 {len(closer['mimic4'])} "
              f"of {len(closer['mimic3']) + len(closer['mimic4'])}")
        print(f"  of these, ranges over checkpoints apart: mimic3 {len(apart['mimic3'])}: {short(apart['mimic3'])}")
        print(f"                                           mimic4 {len(apart['mimic4'])}: {short(apart['mimic4'])}")
        print(f"  mimic4 closer, ranges overlapping: {short([k for k in closer['mimic4'] if k not in apart['mimic4']])}")
    print("\n\n| quantity | model | BTC | ETH | SOL |")
    print("|---|---|---|---|---|")
    first = next(iter(res["btc"]["mimic4"].values()))
    for k in [k for k in first if k.startswith("@")]:
        for i, (model, _) in enumerate(MODELS):
            cells = [cell(ck_means(res, c, model, k)[0]) for c in COINS]
            print(f"| {k[1:] if i == 0 else ''} | {model} | " + " | ".join(cells) + " |")
    print()
    for k in [k for k in first if k.startswith("#")]:
        print(f"  {k[1:]}: " + ", ".join(
            f"{c} {sorted({round(v, 4) for m, _ in MODELS for acc in res[c][m].values() for v in acc[k]})}" for c in COINS))
    for coin in COINS:
        print(f"  {coin}: rollout seeds per checkpoint " + ", ".join(f"{c}: {v}" for (cc, m, c), v in meta.items() if cc == coin))
    print("\n| Fano factor, model over real | model | BTC | ETH | SOL |")
    print("|---|---|---|---|---|")
    for s in (1, 50):
        k = f"F5 Fano factor, {s} s"
        for i, (model, _) in enumerate(MODELS):
            cells = [cell([m / list(real[c][k])[0] for m in ck_means(res, c, model, k)[0]]) for c in COINS]
            print(f"| {'window of ' + str(s) + ' s' if i == 0 else ''} | {model} | " + " | ".join(cells) + " |")


# ----------------------------------------------------------------------------- order book: classes of events and horizons
CHANNEL = os.path.join(ROOT, "channel_lines_mimic4_7d.txt")


def type_names():
    """The 68 types in vocabulary order (training/data_loader.py, _fixed_bfnx_event_names)."""
    names = [f"{c}_{s}_L{l}" for c in ("LO", "CO") for s in "ba" for l in range(1, 11)]
    names += [f"MO_{s}_L1" for s in "ba"]
    names += [f"IS_{s}_L{l}" for s in "ba" for l in range(1, 11)]
    names += [f"{c}_{s}_OUT" for c in ("LO", "CO", "IS") for s in "ba"]
    assert len(names) == 68
    return names


CLASSES = ["limit orders, levels 1 to 10", "cancellations, levels 1 to 10", "market orders",
           "inside-spread orders, 1 tick", "inside-spread orders, 2 to 10 ticks",
           "limit orders beyond level 10", "cancellations beyond level 10",
           "inside-spread orders, more than 10 ticks"]


def class_of(name):
    c, _, l = name.split("_")
    if c == "MO":
        return CLASSES[2]
    if c == "IS":
        return CLASSES[7] if l == "OUT" else (CLASSES[3] if l == "L1" else CLASSES[4])
    if l == "OUT":
        return CLASSES[5] if c == "LO" else CLASSES[6]
    return CLASSES[0] if c == "LO" else CLASSES[1]


def price_sign(name):
    """+1 up, -1 down, 0 none (evaluation/stylized_facts.py, build_sign_vectors)."""
    c, s, _ = name.split("_")
    if c == "MO":
        return 1 if s == "a" else -1
    if c == "IS":
        return 1 if s == "b" else -1
    return 0


def channel_lines():
    """recs[(coin, seed)] = the diagnostics of the mimic4 checkpoint on the test day."""
    recs, cur = {}, None
    for line in open(CHANNEL):
        m = re.match(r"@@ mimic4_7d/(btc|eth|sol) s(\d)", line)
        if line.startswith("@@"):
            cur = (m.group(1), int(m.group(2))) if m else None
            continue
        m = re.match(r"CHANNEL\[Test epoch 0\] (\{.*\})", line)
        if m and cur:
            recs[cur] = json.loads(m.group(1))
    assert len(recs) == 9, sorted(recs)
    return recs


def mimic3_diag():
    """out[(coin, checkpoint)] = numbers of the mimic3 diagnostics block of the report (test day)."""
    out, coin, cur = {}, None, None
    labels = (("released", "released energy by mode"), ("signed", "signed amplitudes / alpha"))
    for line in open(REPORT):
        m = re.match(r"#+ (btc|eth|sol)\s*$", line)
        if m:
            coin, cur = m.group(1), None
            continue
        m = re.match(r"\s+(\S+) (\S+)\s+\[Test epoch 0\]", line)
        if m:
            cur = (coin, m.group(2)) if m.group(1) == "mimic3" else None
            if cur:
                out[cur] = {}
            continue
        if not cur:
            continue
        for key, lab in labels:
            if lab in line:
                out[cur][key] = json.loads(line.split(lab)[1].strip())
        m = re.search(r"gain s ([\d.]+)\s+dark rate ([\d.]+)/s\s+data rate ([\d.]+)/s", line)
        if m:
            out[cur]["gain"], out[cur]["baseline"], out[cur]["data"] = map(float, m.groups())
        m = re.search(r"field share of the compensator ([\d.]+)", line)
        if m:
            out[cur]["flow_share"] = float(m.group(1))
    assert len(out) == 9, sorted(out)
    return out


def orderbook_tables():
    names = type_names()
    recs, d3 = channel_lines(), mimic3_diag()
    idx = {c: [i for i, n in enumerate(names) if class_of(n) == c] for c in CLASSES}
    signed = [i for i, n in enumerate(names) if price_sign(n) != 0]
    pc = lambda x: f"{100 * x:.2f}%"
    # ---- the test day by class of event
    counts = {}
    for c in COINS:
        tc = [tuple(recs[(c, s)]["type_counts"]) for s in (1, 2, 3)]
        assert tc[0] == tc[1] == tc[2], c                      # the test day is the same for every seed
        counts[c] = tc[0]
    print("| class of event | types | BTC | ETH | SOL |")
    print("|---|---|---|---|---|")
    for cl in CLASSES:
        print(f"| {cl} | {len(idx[cl])} | " + " | ".join(pc(sum(counts[c][i] for i in idx[cl]) / sum(counts[c])) for c in COINS) + " |")
    print(f"| price-moving types together | {len(signed)} | "
          + " | ".join(pc(sum(counts[c][i] for i in signed) / sum(counts[c])) for c in COINS) + " |")
    print("| arrivals with a scored type on the test day | | " + " | ".join(f"{sum(counts[c]):,.0f}" for c in COINS) + " |")
    print("| arrivals per second | | " + " | ".join(f"{recs[(c, 1)]['data_rate']:.2f}" for c in COINS) + " |")
    up = {c: sum(counts[c][i] for i in signed if price_sign(names[i]) > 0) for c in COINS}
    dn = {c: sum(counts[c][i] for i in signed if price_sign(names[i]) < 0) for c in COINS}
    print("\n  price-moving arrivals up / down: " + ", ".join(f"{c} {up[c]:,.0f} / {dn[c]:,.0f}" for c in COINS))
    print("  rarest and most frequent type: " + ", ".join(
        f"{c} {names[min(range(68), key=lambda i: counts[c][i])]} {pc(min(counts[c]) / sum(counts[c]))}, "
        f"{names[max(range(68), key=lambda i: counts[c][i])]} {pc(max(counts[c]) / sum(counts[c]))}" for c in COINS))
    # ---- mimic4 by class of event
    for c in COINS:
        print(f"\n**{c.upper()}**, fitted mimic4 by class of event (three checkpoints, kappa = 1)\n")
        print("| class of event | memory (s), lowest to highest | types at the 100 s bound | background rate (per s) "
              "| ceiling (per s) | ceiling over the test-day rate |")
        print("|---|---|---|---|---|---|")
        rate = recs[(c, 1)]["data_rate"]
        for cl in CLASSES:
            mem = [recs[(c, s)]["memories"][i] for s in (1, 2, 3) for i in idx[cl]]
            at = [sum(recs[(c, s)]["memories"][i] >= 99.99 for i in idx[cl]) for s in (1, 2, 3)]
            base = [sum(recs[(c, s)]["reference_rates"][i] for i in idx[cl]) for s in (1, 2, 3)]
            top = [sum(recs[(c, s)]["rate_band_high"][i] for i in idx[cl]) for s in (1, 2, 3)]
            obs = rate * sum(counts[c][i] for i in idx[cl]) / sum(counts[c])
            print(f"| {cl} | {g(min(mem))} to {g(max(mem))} | {', '.join(map(str, at))} of {len(idx[cl])} | {cell(base)} "
                  f"| {cell(top)} | {cell([t / obs for t in top])} |")
        base = [recs[(c, s)]["dark_rate"] for s in (1, 2, 3)]
        top = [recs[(c, s)]["ceiling"] for s in (1, 2, 3)]
        at = [sum(m >= 99.99 for m in recs[(c, s)]["memories"]) for s in (1, 2, 3)]
        mem = [m for s in (1, 2, 3) for m in recs[(c, s)]["memories"]]
        print(f"| all 68 types | {g(min(mem))} to {g(max(mem))} | {', '.join(map(str, at))} of 68 | {cell(base)} | {cell(top)} "
              f"| {cell([t / rate for t in top])} |")
        for s in (1, 2, 3):
            r = recs[(c, s)]
            assert abs(sum(r["reference_rates"]) / r["dark_rate"] - 1) < 2e-3 and abs(sum(r["rate_band_high"]) / r["ceiling"] - 1) < 2e-3
            short = sorted(range(68), key=lambda i: r["memories"][i])[:5]
            print(f"  seed {s}: five shortest memories " + ", ".join(
                f"{names[i]} {g(r['memories'][i])} s (ceiling {g(r['rate_band_high'][i])})" for i in short)
                + f"; types with a memory under 0.1 s: {sum(m < 0.1 for m in r['memories'])}")
    # ---- share of the expected arrivals of the test day that comes from earlier flow
    print("\n| test day, per checkpoint | model | BTC | ETH | SOL |")
    print("|---|---|---|---|---|")
    ck3 = lambda c, k: [v[k] for (cc, _), v in sorted(d3.items()) if cc == c]
    ck4 = lambda c, k: [recs[(c, s)][k] for s in (1, 2, 3)]
    print("| background rate (per s) | mimic3 | " + " | ".join(cell(ck3(c, "baseline")) for c in COINS) + " |")
    print("|  | mimic4 | " + " | ".join(cell(ck4(c, "dark_rate")) for c in COINS) + " |")
    print("| share of reaction flow in the expected arrivals | mimic3 | " + " | ".join(cell(ck3(c, "flow_share")) for c in COINS) + " |")
    print("|  | mimic4 | " + " | ".join(cell(ck4(c, "field_share")) for c in COINS) + " |")
    # ---- mimic3 by horizon
    hor = ["1 µs", "10 µs", "100 µs", "1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s"]
    print("\n| memory | " + " | ".join(hor) + " |")
    print("|---|" + "---|" * 9)
    for c in COINS:
        print(f"| direction written by A over its start, {c.upper()} | "
              + " | ".join(cell([v[j] for v in ck3(c, "signed")]) for j in range(9)) + " |")
    print("\n| memory | " + " | ".join(hor) + " |")
    print("|---|" + "---|" * 9)
    for c in COINS:
        print(f"| share of the released squared state, {c.upper()} | "
              + " | ".join(cell([v[j] + v[j + 9] for v in ck3(c, "released")]) for j in range(9)) + " |")
    print("  largest share of a memory of 100 µs or less, any checkpoint: "
          + f"{max(v['released'][j] + v['released'][j + 9] for v in d3.values() for j in range(3)):.2e}")
    print("  share released by the nine channel modes, per checkpoint: " + ", ".join(
        f"{c} {[round(sum(v[:9]), 4) for v in ck3(c, 'released')]}" for c in COINS))


if __name__ == "__main__":
    print("## prediction (test day)\n")
    prediction_table(*prediction())
    print("\n## stylized facts of the rollouts\n")
    facts_tables(*load_facts())
    print("\n## order book: classes of events and horizons\n")
    orderbook_tables()
