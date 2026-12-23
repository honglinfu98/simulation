#!/usr/bin/env python3
"""Generate every figure in the paper from paper/data/*.json.

    python3 paper/scripts/make_plots.py

Inputs:  paper/data/results.json          (collect_results.py)
         paper/data/hazard_profiles.json  (probe_hazard.py)
Outputs: paper/figs/fig_hazard_profile.pdf
         paper/figs/fig_fano_scale.pdf
         paper/figs/fig_sf_assets.pdf
         paper/figs/fig_cal_ladder.pdf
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
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figs")
T975 = {2: 12.706, 3: 4.303}
SCALES = [1, 2, 5, 10, 20, 50]  # bucket aggregation scales (s), stylized_facts.py

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.4, "figure.dpi": 200,
    # venue compliance: embed TrueType (Type 42), never Type 3
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

STYLE = {
    "nhp": dict(color="#1f77b4", marker="o", label="NHP"),
    "pct-lstm": dict(color="#2ca02c", marker="s", label="PCT-LSTM"),
    "s2p2": dict(color="#d62728", marker="^", label="S2P2"),
    "ss2p2-full": dict(color="#9467bd", marker="D", label="SS2P2 (ours)"),
    "lstm": dict(color="#8c564b", marker="v", label="LSTM"),
    "sahp": dict(color="#e377c2", marker="P", label="SAHP"),
}


def rel(m, r):
    try:
        return abs(float(m) - float(r)) / (abs(float(r)) + 1e-9)
    except Exception:
        return float("nan")


def mean_ci(xs):
    xs = [x for x in xs if x == x]
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n == 1:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, T975.get(n, 1.96) * sd / math.sqrt(n)


def fig_hazard(hz_by_coin):
    """hz_by_coin: {"BTC": hz_dict, ...} -- one panel per asset when multiple."""
    coins = list(hz_by_coin.items())
    n = len(coins)
    fig, axes = plt.subplots(1, n, figsize=(7.0 if n > 1 else 3.4, 2.5),
                             sharey=False, squeeze=False)
    for ax, (ttl, hz) in zip(axes[0], coins):
        g = np.array(hz["grid"])
        emp = np.array([x if x is not None else np.nan
                        for x in hz["empirical_hazard"]], dtype=float)
        mid = np.sqrt(g[:-1] * g[1:])
        ax.plot(mid, emp[:-1], color="k", ls="--", marker="x", ms=4,
                label="empirical hazard")
        for tag in hz["models"]:
            st = STYLE["-".join(tag.split("-")[:-1])]
            prof = np.array(hz["models"][tag]["profile"])
            ax.plot(g[:-1], prof[:-1], ms=3.5, **st)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("gap age $\\delta$ (s)")
        ax.grid(alpha=0.25, which="both", lw=0.4)
        ax.tick_params(labelsize=8)
    axes[0][0].set_ylabel("intensity / hazard (ev/s)")
    axes[0][0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_hazard_profile.pdf"))
    plt.close(fig)
    print("wrote fig_hazard_profile.pdf")


def fig_fano(D):
    coins = [("btc", "BTC"), ("eth", "ETH"), ("sol", "SOL")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (coin, ttl) in zip(axes, coins):
        ds = D[coin]
        reals, per_model = [], {}
        for mdl in ["nhp", "pct-lstm", "ss2p2-full"]:
            curves = []
            for s_ in [1, 2, 3]:
                for v in ds.get(f"{mdl}-s{s_}", {}).get("sf", {}).values():
                    curves.append(v["fano_model"])
                    reals.append(v["fano_real"])
            if curves:
                per_model[mdl] = np.mean(np.array(curves), axis=0)
        ax.plot(SCALES, np.mean(np.array(reals), axis=0), color="k", ls="--",
                marker="x", ms=5, lw=1.6, label="real")
        for mdl, curve in per_model.items():
            ax.plot(SCALES, curve, ms=4.5, **STYLE[mdl])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(ttl, fontsize=9, pad=2)
        ax.set_xlabel("bucket scale (s)")
        ax.grid(alpha=0.25, which="both", lw=0.4)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Fano factor of event counts")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_fano_scale.pdf"))
    plt.close(fig)
    print("wrote fig_fano_scale.pdf")


def sf_checkpoint_vals(ds, mdl, key):
    vals = []
    for s in [1, 2, 3]:
        sf = ds.get(f"{mdl}-s{s}", {}).get("sf", {})
        if not sf:
            continue
        per = []
        for v in sf.values():
            if key == "rate_re":
                per.append(rel(v["rate_model"], v["rate_real"]))
            elif key == "fano":
                es = [rel(a, b) for a, b in zip(v["fano_model"],
                                                v["fano_real"])]
                es = [x for x in es if x == x]
                per.append(sum(es) / len(es) if es else float("nan"))
            elif key == "clus":
                per.append(rel(v["f6_model"], v["f6_real"]))
        vals.append(sum(per) / len(per))
    return vals


SF_COINS = [("btc", "BTC"), ("eth", "ETH"), ("sol", "SOL")]
SF_MODELS = ["nhp", "lstm", "pct-lstm", "ss2p2-full"]
# (key, code, short header); F0/F2 come from results.json, the rest from
# data/sf_facts_<coin>.json. Full names are in the figure caption.
SF_FACTS = [
    ("__rate__", "F0", "rate"),
    ("f1_mean_abs_acf_1_10", "F1", "|ACF r|"),
    ("__fano__", "F2", "Fano"),
    ("f2_excess_kurtosis", "F3", "kurt."),
    ("f2_hill_index", "F4", "Hill"),
    ("f3_skewness", "F5", "skew"),
    ("f6_mean_acf_abs_1_10", "F6", "clust."),
    ("f7_rescaled_kurtosis", "F7", "agg.\nkurt."),
    ("f8_powerlaw_exponent", "F8", "decay"),
    ("f9_mean_leverage_1_10", "F9", "lever."),
    ("f10_volume_volatility_corr", "F10", "act.–\nvol."),
    ("f11_timescale_asymmetry", "F11", "asym."),
]


def load_sf_facts():
    return {c: json.load(open(os.path.join(DATA, f"sf_facts_{c}.json")))
            for c, _ in SF_COINS}


def sf_rel_errs(D, F, coin, mdl, key):
    """One relative error |sim - real| / |real| per calibrated checkpoint
    (roll-outs averaged within checkpoint, each against its matched
    bootstrap real sample; F2 averaged over the six bucket scales)."""
    out = []
    for sd in [1, 2, 3]:
        if key in ("__rate__", "__fano__"):
            sf = (D[coin].get(f"{mdl}-s{sd}", {}) or {}).get("sf") or {}
            vals = []
            for r in sf.values():
                if key == "__rate__":
                    vals.append(abs(r["rate_model"] - r["rate_real"])
                                / max(abs(r["rate_real"]), 1e-9))
                else:
                    fm = np.array(r["fano_model"], float)
                    fr = np.array(r["fano_real"], float)
                    vals.append(float(np.mean(np.abs(fm - fr)
                                              / np.maximum(np.abs(fr), 1e-9))))
            if vals:
                out.append(sum(vals) / len(vals))
            continue
        arm = F[coin].get(f"{mdl}-s{sd}", {})
        vals = []
        for r in arm.values():
            mv, rv = r["model"].get(key), r["real"].get(key)
            if mv is None or rv is None or mv != mv or rv != rv:
                continue
            vals.append(abs(mv - rv) / max(abs(rv), 1e-9))
        if vals:
            out.append(sum(vals) / len(vals))
    return out


def fmt_re(v):
    """Cell label; also the precision at which ties for 'best' are judged."""
    return f"{v:.2f}" if v < 1 else (f"{v:.1f}" if v < 10 else f"{v:.0f}")


def sf_grid(D, F):
    """{(coin, mdl, key): (mean, ci)} over checkpoints, plus the set of
    (coin, mdl, key) cells that are best (lowest at display precision)
    among SF_MODELS for their asset and fact."""
    stats, best = {}, set()
    for coin, _ in SF_COINS:
        for key, _, _ in SF_FACTS:
            for mdl in SF_MODELS:
                stats[coin, mdl, key] = mean_ci(sf_rel_errs(D, F, coin, mdl, key))
            shown = {m: float(fmt_re(stats[coin, m, key][0])) for m in SF_MODELS}
            lo = min(shown.values())
            best |= {(coin, m, key) for m in SF_MODELS if shown[m] == lo}
    return stats, best


def fig_sf_assets(D):
    """Stylized-fact battery per asset: heatmap of relative error vs real,
    rows = asset x model, columns = F0-F11. Cell = mean over calibrated
    checkpoints; boxed bold = lowest per (asset, fact)."""
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FixedLocator, NullLocator

    stats, best = sf_grid(D, load_sf_facts())
    cmap = plt.get_cmap("Oranges")
    lo, hi = 0.08, 10.0
    norm = LogNorm(lo, hi)
    gap = 0.4                                     # blank rows between assets
    rows = [(ci, coin, mi, mdl) for ci, (coin, _) in enumerate(SF_COINS)
            for mi, mdl in enumerate(SF_MODELS)]
    ypos = {(coin, mdl): ci * (len(SF_MODELS) + gap) + mi
            for ci, coin, mi, mdl in rows}

    fig, ax = plt.subplots(figsize=(5.5, 2.9))
    for ci, coin, mi, mdl in rows:
        y = ypos[coin, mdl]
        for fi, (key, _, _) in enumerate(SF_FACTS):
            v = stats[coin, mdl, key][0]
            ax.add_patch(plt.Rectangle((fi, y), 0.95, 0.9, lw=0,
                                       color=cmap(norm(np.clip(v, lo, hi)))))
            is_best = (coin, mdl, key) in best
            if is_best:
                ax.add_patch(plt.Rectangle((fi + 0.02, y + 0.02), 0.91, 0.86,
                                           fill=False, ec="#111", lw=0.9))
            ax.text(fi + 0.475, y + 0.45, fmt_re(v), ha="center", va="center",
                    fontsize=6.3, fontweight="bold" if is_best else "normal",
                    color="white" if norm(v) > 0.62 else "#222")
    n_rows = len(SF_COINS) * (len(SF_MODELS) + gap) - gap
    head = 1.9                                    # header band, in row units
    ax.set_xlim(0, len(SF_FACTS))
    ax.set_ylim(n_rows, -head)                    # inverted: BTC on top
    ax.set_xticks([])
    for fi, (_, code, name) in enumerate(SF_FACTS):
        ax.text(fi + 0.475, -head, f"{code}\n{name}", ha="center", va="top",
                fontsize=6.5, linespacing=1.1)
    ax.tick_params(length=0, pad=2)
    ax.set_yticks([ypos[coin, mdl] + 0.45 for _, coin, _, mdl in rows])
    ax.set_yticklabels([STYLE[mdl]["label"].replace(" (ours)", "")
                        for _, _, _, mdl in rows], fontsize=7)
    for t, (_, _, _, mdl) in zip(ax.get_yticklabels(), rows):
        if mdl == "ss2p2-full":
            t.set_fontweight("bold")
    from matplotlib.transforms import blended_transform_factory
    xa_yd = blended_transform_factory(ax.transAxes, ax.transData)
    for ci, (_, lbl) in enumerate(SF_COINS):
        y0 = ci * (len(SF_MODELS) + gap)
        ax.text(-0.19, y0 + len(SF_MODELS) / 2 - 0.05, lbl, transform=xa_yd,
                rotation=90, ha="center", va="center", fontsize=8,
                fontweight="bold")
        ax.plot([-0.172] * 2, [y0 + 0.1, y0 + len(SF_MODELS) - 0.2],
                transform=xa_yd, color="#555", lw=0.6, clip_on=False)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.015, aspect=30)
    cb.ax.yaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10]))
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.ax.set_yticklabels(["0.1", "0.3", "1", "3", "10"])
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.4)
    cb.set_label("relative error $|\\mathrm{sim}-\\mathrm{real}|\\,/\\,|\\mathrm{real}|$",
                 fontsize=6.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIGS, "fig_sf_assets.pdf"))
    plt.close(fig)
    print("wrote fig_sf_assets.pdf")


def parse_ladder(cal_lines, rollout="r1"):
    """[(k, rate)] from 'r1: CAL probe k=... -> rate ... (target ...)'."""
    pts, target = [], None
    for ln in cal_lines:
        if not ln.startswith(rollout + ":"):
            continue
        m = re.search(r"CAL probe k=([0-9.]+) -> rate ([0-9.]+)", ln)
        if m:
            pts.append((float(m.group(1)), float(m.group(2))))
        m = re.search(r"target ([0-9.]+)", ln)
        if m and target is None:
            target = float(m.group(1))
    return pts, target


def fig_ladder(D):
    """Calibration probe ladders, one panel per decoder (seed-1 checkpoints).

    y = probe rate / validation target, so all assets share one axis and the
    target is the dotted line at 1 (the +-5% tolerance is too thin to draw on
    a log axis). Colors follow the asset
    (validated 3-slot categorical palette; marker shape is the secondary
    encoding). Every probe is a marker; the line joins per-kappa means.
    """
    coins = [("btc", "BTC", "#2a78d6", "o"),
             ("eth", "ETH", "#eb6834", "s"),
             ("sol", "SOL", "#1baf7a", "^")]
    panels = [("ss2p2-full-s1", "SS2P2 (verifies)"),
              ("s2p2-s1", "S2P2 (fails)")]
    fig, axes = plt.subplots(2, 1, figsize=(2.35, 2.75), sharex=True,
                             sharey=True)
    for ax, (tag, ttl) in zip(axes, panels):
        ax.axhline(1.0, color="#52514e", lw=0.8, ls=":", zorder=0)
        for dsn, lbl, col, mk in coins:
            pts, target = parse_ladder(D[dsn].get(tag, {}).get("cal") or [])
            if not pts or not target:
                continue
            by_k = {}
            for k, r in pts:
                by_k.setdefault(k, []).append(r / target)
            ks = sorted(by_k)
            ax.plot(ks, [sum(by_k[k]) / len(by_k[k]) for k in ks], color=col,
                    lw=1.1, zorder=2)
            ax.plot([k for k, _ in pts], [r / target for _, r in pts], ls="none",
                    marker=mk, ms=3.2, mfc=col, mec="white", mew=0.4,
                    color=col, label=lbl, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(ttl, fontsize=8, pad=2, loc="left")
        ax.grid(alpha=0.25, which="major", lw=0.4)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xticks([0.25, 0.5, 1, 2, 4])
    axes[-1].set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    axes[-1].set_xlabel("intensity multiplier $\\kappa$", fontsize=8)
    fig.supylabel("probe rate / target", fontsize=8, x=0.02)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7,
               handletextpad=0.2, columnspacing=0.8, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0.03, 0, 1, 0.93), h_pad=0.6)
    fig.savefig(os.path.join(FIGS, "fig_cal_ladder.pdf"))
    plt.close(fig)
    print("wrote fig_cal_ladder.pdf")


def main():
    os.makedirs(FIGS, exist_ok=True)
    D = json.load(open(os.path.join(DATA, "results.json")))
    fig_fano(D)
    fig_sf_assets(D)
    fig_ladder(D)
    hz_multi = {}
    for c, ttl in [("btc", "BTC"), ("eth", "ETH"), ("sol", "SOL")]:
        pth = os.path.join(DATA, f"hazard_{c}.json")
        if os.path.exists(pth):
            hz_multi[ttl] = json.load(open(pth))
    hz_path = os.path.join(DATA, "hazard_profiles.json")
    if hz_multi:
        fig_hazard(hz_multi)
    elif os.path.exists(hz_path):
        fig_hazard({"BTC": json.load(open(hz_path))})
    else:
        print("SKIP fig_hazard_profile (no hazard_profiles.json yet)")


if __name__ == "__main__":
    main()
