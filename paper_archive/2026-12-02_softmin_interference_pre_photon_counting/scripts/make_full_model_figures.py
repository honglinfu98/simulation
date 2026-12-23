#!/usr/bin/env python3
"""Figures for the main text of the interference-channel ("full") SS2P2 paper.

  figs/fig_method.pdf     (a) the softmin-bounded rate head; (b, c) the
                          interference term for one-sided and balanced flow.
                          Computed from the definitions in Section 3.2, no data.
  figs/fig_eth_full.pdf   (a) Fano factor against bucket length on ETH;
                          (b) size of the channel on real histories and in the
                          model's own samples.

Sources for fig_eth_full:
  new arms      iclr_review/ss2p2i_results/CHANNEL_SUMMARY.txt (values typed
                in below at the three significant figures printed there)
  earlier runs  paper/data/results.json (eth: ss2p2-full, nhp, pct-lstm)

Run from the paper/ directory:  python3 scripts/make_full_model_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
FIGS = os.path.join(PAPER, "figs")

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
    "pdf.fonttype": 42,
})

C_REAL = "#222222"
C_FULL = "#c0392b"
C_BASE = "#2471a3"
C_OLD = "#7d8a8c"
C_NHP = "#b9a13c"
C_PCT = "#6c9a5b"


def softplus(x):
    return np.logaddexp(0.0, x)


# ---------------------------------------------------------------- fig_method
def channel_paths(times, signs, omega, t):
    """Z_t, q_t = Z_t^2 and the self term D_t for unit jumps (left limits)."""
    Z = np.zeros_like(t)
    D = np.zeros_like(t)
    for ti, si in zip(times, signs):
        on = t > ti
        Z[on] += si * np.exp(-omega * (t[on] - ti))
        D[on] += np.exp(-2.0 * omega * (t[on] - ti))
    return Z, Z * Z, D


def fig_method():
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.55),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]})

    # (a) rate head
    ax = axes[0]
    z = np.linspace(-6, 22, 600)
    for zmax, col, ls in ((6.0, C_OLD, "--"), (14.0, C_FULL, "-")):
        lam = softplus(zmax - softplus(zmax - z))
        ax.plot(z, lam, color=col, ls=ls, label=r"$z_{\max}=%d$" % zmax)
        ax.axhline(softplus(zmax), color=col, lw=0.5, ls=":")
    ax.axhline(np.log(2.0), color=C_REAL, lw=0.5, ls=":")
    ax.text(21.5, np.log(2.0) * 1.12, "neutral rate", ha="right", va="bottom", fontsize=6)
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 40)
    ax.set_xlim(-6, 22)
    ax.set_xlabel(r"pre-activation $z_{\mathrm{raw}}$")
    ax.set_ylabel(r"$\lambda/\varsigma$")
    ax.legend(loc="lower right", frameon=False, handlelength=1.6)
    ax.set_title("(a) bounded rate head", loc="left")

    # (b, c) interference term
    omega = 0.5
    times = np.arange(8) * 0.5 + 0.5
    t = np.linspace(0.0, 9.0, 1800)
    cases = (("(b) one-sided flow", np.ones(8)),
             ("(c) balanced flow", np.array([1, -1, 1, -1, 1, -1, 1, -1], float)))
    ymax = None
    for ax, (title, signs) in zip(axes[1:], cases):
        _, q, D = channel_paths(times, signs, omega, t)
        ax.plot(t, q, color=C_FULL, label=r"$q_t=Z_t^2$")
        ax.plot(t, D, color=C_REAL, ls="--", lw=0.9, label=r"self term $D_t$")
        if ymax is None:
            ymax = 1.08 * q.max()
        for ti, si in zip(times, signs):
            ax.annotate("", xy=(ti, -0.06 * ymax + 0.05 * ymax * si), xytext=(ti, -0.06 * ymax),
                        arrowprops=dict(arrowstyle="-|>", lw=0.6, color=C_BASE,
                                        shrinkA=0, shrinkB=0, mutation_scale=4),
                        annotation_clip=False)
        ax.set_ylim(-0.13 * ymax, ymax)
        ax.set_xlim(0, 9)
        ax.set_xlabel("time (s)")
        ax.set_title(title, loc="left")
    axes[1].set_ylabel("channel term")
    axes[2].legend(loc="upper right", frameon=False, handlelength=1.6)
    axes[2].set_yticklabels([])

    fig.subplots_adjust(left=0.1, right=0.995, bottom=0.25, top=0.88, wspace=0.3)
    fig.savefig(os.path.join(FIGS, "fig_method.pdf"))
    plt.close(fig)


# -------------------------------------------------------------- fig_eth_full
SCALES = np.array([1, 2, 5, 10, 20, 50], float)

# iclr_review/ss2p2i_results/CHANNEL_SUMMARY.txt, roll-out seeds r1..r3
REAL = np.array([[60.5, 94.1, 180, 308, 545, 1170],
                 [76.1, 122, 240, 413, 749, 1600],
                 [73.3, 116, 226, 378, 665, 1430]], float)
FULL_S1 = np.array([[128, 219, 467, 830, 1460, 2970],
                    [113, 185, 352, 574, 936, 1540],
                    [103, 164, 310, 501, 757, 1250]], float)
BASE_S3 = np.array([[114, 197, 438, 832, 1590, 3490],
                    [144, 259, 588, 1130, 2170, 4810],
                    [138, 248, 563, 1070, 2060, 4650]], float)

# intf-full-s1: time averages of Z_r^2 and D_r (memories 2, 20, 200 s)
VAL_Z2 = np.array([0.00247, 0.0116, 0.075])
VAL_D = np.array([0.00149, 0.00205, 0.00299])
SIM_Z2 = np.array([[0.00307, 0.00304, 0.00351],
                   [0.00172, 0.00183, 0.00187],
                   [0.0013, 0.00146, 0.00161]])
SIM_D = np.array([[0.00292, 0.00247, 0.0031],
                  [0.0017, 0.00186, 0.00235],
                  [0.00136, 0.00161, 0.00216]])


def earlier_fano(model):
    """Mean Fano curve over checkpoints (roll-out seeds averaged first)."""
    with open(os.path.join(PAPER, "data", "results.json")) as f:
        eth = json.load(f)["eth"]
    per_ckpt = []
    for seed in (1, 2, 3):
        sf = eth.get("%s-s%d" % (model, seed), {}).get("sf") or {}
        curves = [v["fano_model"] for v in sf.values() if v and v.get("fano_model")]
        if curves:
            per_ckpt.append(np.mean(np.array(curves, float), axis=0))
    return np.mean(per_ckpt, axis=0)


def fig_eth_full():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.85),
                             gridspec_kw={"width_ratios": [1.25, 1.0]})

    ax = axes[0]
    ax.fill_between(SCALES, REAL.min(0), REAL.max(0), color=C_REAL, alpha=0.18, lw=0)
    ax.plot(SCALES, REAL.mean(0), color=C_REAL, marker="o", ms=2.5, label="real")
    for row in FULL_S1:
        ax.plot(SCALES, row, color=C_FULL, lw=0.5, alpha=0.55)
    ax.plot(SCALES, FULL_S1.mean(0), color=C_FULL, marker="s", ms=2.5,
            label="SS2P2 (seed 1)")
    ax.plot(SCALES, BASE_S3.mean(0), color=C_BASE, marker="^", ms=2.5, ls="-.",
            label="no channel (seed 3)")
    ax.plot(SCALES, earlier_fano("ss2p2-full"), color=C_OLD, marker="v", ms=2.5, ls="--",
            label=r"SS2P2$_6$")
    ax.plot(SCALES, earlier_fano("pct-lstm"), color=C_PCT, marker="D", ms=2.0, ls=":",
            label="PCT-LSTM")
    ax.plot(SCALES, earlier_fano("nhp"), color=C_NHP, marker="x", ms=2.5, ls=":",
            label="NHP")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(SCALES)
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel(r"bucket length $\Delta$ (s)")
    ax.set_ylabel(r"Fano factor $F(\Delta)$")
    ax.legend(loc="upper left", frameon=False, ncol=2, handlelength=2.0,
              columnspacing=0.9, borderaxespad=0.2)
    ax.set_ylim(6, 4.0e4)
    ax.set_title("(a) count dispersion in closed loop", loc="left")

    ax = axes[1]
    x = np.arange(3)
    w = 0.2
    ax.bar(x - 1.5 * w, VAL_Z2, w, color=C_FULL, label=r"$Z_r^2$, real history")
    ax.bar(x - 0.5 * w, VAL_D, w, color=C_FULL, alpha=0.4, label=r"$D_r$, real history")
    ax.bar(x + 0.5 * w, SIM_Z2.mean(0), w, color=C_BASE, label=r"$Z_r^2$, own samples")
    ax.bar(x + 1.5 * w, SIM_D.mean(0), w, color=C_BASE, alpha=0.4, label=r"$D_r$, own samples")
    ax.set_yscale("log")
    ax.set_ylim(8e-4, 0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["2 s", "20 s", "200 s"])
    ax.set_xlabel(r"channel memory $1/\omega_r$")
    ax.set_ylabel("time average")
    ax.legend(loc="upper left", frameon=False, ncol=1, handlelength=1.2, borderaxespad=0.2)
    ax.set_title("(b) size of the channel", loc="left")

    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.2, top=0.9, wspace=0.27)
    fig.savefig(os.path.join(FIGS, "fig_eth_full.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_method()
    fig_eth_full()
    print("wrote", os.path.join(FIGS, "fig_method.pdf"), os.path.join(FIGS, "fig_eth_full.pdf"))
