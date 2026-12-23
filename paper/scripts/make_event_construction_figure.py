#!/usr/bin/env python3
"""Event-construction schematic for the 68-type vocabulary.

  figs/fig_event_construction.pdf   (and .png, for previews and slides)

Redraws figs/event_construction.png, the three-question tree that sorts a
price-level change between two consecutive book records into a class (MO, CO,
IS, LO), and adds the step that the 68-type vocabulary introduces: the change
gets a level delta, and delta > K selects the out-of-K type of its class and
side.  One example update per leaf, all from the same book at t0, drawn with
K = 2 so that the level beyond K fits in a panel.

The seven examples are run through the constructor itself
(volume_set_mtpp/process/event_construction_chunked.py with k_levels = 2), and
the script stops if an example does not produce the event its panel shows.
--no-check skips this when the package or pandas cannot be imported.

Run from the paper/ directory:  python3 scripts/make_event_construction_figure.py
"""
import argparse
import contextlib
import io
import json
import logging
import os
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)   # timestamp notes while a font is embedded
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
REPO = os.path.dirname(PAPER)
FIGS = os.path.join(PAPER, "figs")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],   # the old figure is set in Helvetica
    "mathtext.fontset": "cm",                                   # math as in the paper's text
    "pdf.fonttype": 42,
})

# ---------------------------------------------------------------- the example
K = 2                        # levels per side drawn as "top K"; the paper uses K = 10
TICK = 0.1
PRICES = [round(9.6 + TICK * i, 1) for i in range(9)]           # 9.6 .. 10.4
BOOK_T0 = {"b": {9.8: 2, 9.7: 4, 9.6: 3},                       # price -> volume, in unit boxes
           "a": {10.2: 3, 10.3: 4, 10.4: 3}}
# One update per leaf: side, price, change in volume, and the event it must
# produce as (class, side, delta).  delta > K is the out-of-K type.
EXAMPLES = {
    "MO":     dict(side="a", price=10.2, dv=-2, trade=True, event=("MO", "a", 1)),
    "CO_in":  dict(side="b", price=9.7, dv=-2, event=("CO", "b", 2)),
    "CO_out": dict(side="b", price=9.6, dv=-1, event=("CO", "b", 3)),
    "IS_in":  dict(side="a", price=10.1, dv=+1, event=("IS", "a", 1)),
    "IS_out": dict(side="a", price=9.9, dv=+1, event=("IS", "a", 3)),
    "LO_in":  dict(side="b", price=9.8, dv=+1, event=("LO", "b", 1)),
    "LO_out": dict(side="b", price=9.6, dv=+1, event=("LO", "b", 3)),
}


def book_after(change):
    t1 = {s: dict(levels) for s, levels in BOOK_T0.items()}
    if change is not None:
        v = t1[change["side"]].get(change["price"], 0) + change["dv"]
        if v > 0:
            t1[change["side"]][change["price"]] = v
        else:
            t1[change["side"]].pop(change["price"], None)
    return t1


def ranks(book, side):
    """price -> rank on its side (1 = best quote)."""
    return {p: i + 1 for i, p in enumerate(sorted(book[side], reverse=(side == "b")))}


def check_with_constructor():
    """Each example, as two raw book records and its trades, through the
    constructor with k_levels = K: it must return exactly the panel's event."""
    sys.path.insert(0, REPO)
    from volume_set_mtpp.process.event_construction_chunked import process_data_files_chunked

    def levels(d):
        return json.dumps([[f"{p:.1f}", str(v)] for p, v in sorted(d.items())])

    t0_ns = 1_700_000_000_000_000_000
    t1_ns = t0_ns + 100_000_000
    for name, ex in EXAMPLES.items():
        t1 = book_after(ex)
        update = {"a": {}, "b": {}}
        update[ex["side"]][ex["price"]] = t1[ex["side"]].get(ex["price"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            ob, tr, out = (os.path.join(tmp, n) for n in ("book.csv", "trades.csv", "events.jsonl"))
            with open(ob, "w") as f:
                f.write("timestamp;type;asks;bids\n")
                f.write(f"{t0_ns};s;{levels(BOOK_T0['a'])};{levels(BOOK_T0['b'])}\n")
                f.write(f"{t1_ns};u;{levels(update['a'])};{levels(update['b'])}\n")
            with open(tr, "w") as f:
                f.write("date,price,amount,sell\n")
                if ex.get("trade"):                      # a buy consumes ask volume
                    f.write(f"{t0_ns // 1_000_000 + 50},{ex['price']},{-ex['dv']},{ex['side'] == 'b'}\n")
            with contextlib.redirect_stdout(io.StringIO()):
                process_data_files_chunked(orderbook_file=ob, trades_file=tr, k_levels=K, chunksize=100,
                                           tick_size=TICK, output_file=out, jsonl_format=True)
            with open(out) as f:
                rows = [json.loads(line) for line in f]
        got = [(e["event_type"], e["side"], e["level"], e["volume"]) for r in rows for e in r["events"]]
        want = [ex["event"] + (float(abs(ex["dv"])),)]
        if got != want:
            raise SystemExit(f"example {name}: the constructor returns {got}, the panel shows {want}")
    print(f"constructor check: the {len(EXAMPLES)} examples produce the events shown (k_levels = {K})")


# ---------------------------------------------------------------- drawing
W = 5.5                      # inches: the text width
GAP = 0.03                   # white gutter between boxes
COL = (W - 3 * GAP) / 4
XC = [i * (COL + GAP) for i in range(4)]

INK = "#111111"
MUTED = "#555555"
BAR = "#e2e2e2"              # question and answer boxes (the old figure's gray)
CELL = "#f3f3f3"             # example panels
TABLE = "#cdcdcd"
BEYOND = "#d6d6d6"           # band beyond level K
BID, BID_FILL = "#82b366", "#d5e8d4"     # the old figure's green and red;
ASK, ASK_FILL = "#b85450", "#f8cecc"     # sides also differ by position and label

UH = 0.094                   # height of one unit box
PAD_L, PAD_R, ARROW = 0.165, 0.045, 0.07
PITCH = (COL - PAD_L - PAD_R - ARROW) / len(PRICES)
BW = 0.72 * PITCH
BASE = 0.19                  # baseline above the bottom of a panel


def box(ax, x, y, w, h, color, **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=kw.pop("edgecolor", "none"),
                           linewidth=kw.pop("linewidth", 0), zorder=kw.pop("zorder", 0), **kw))


FITS = []                    # (text artist, width it must fit in), checked after layout


def text(ax, x, y, s, size, *, fit=None, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("color", INK)
    kw.setdefault("zorder", 6)
    t = ax.text(x, y, s, fontsize=size, **kw)
    if fit is not None:
        FITS.append((t, fit, s))
    return t


def label_box(ax, x, y, w, h, s, size=7.0, color=BAR, **kw):
    box(ax, x, y, w, h, color)
    return text(ax, x + w / 2, y + h / 2, s, size, fit=w - 0.06, **kw)


def unit(ax, x, y, side, kind):
    edge, fill = (BID, BID_FILL) if side == "b" else (ASK, ASK_FILL)
    style = dict(kept=dict(facecolor=fill, linestyle="-"),
                 added=dict(facecolor=edge, linestyle="-"),
                 removed=dict(facecolor="white", linestyle=(0, (2.0, 1.3))))[kind]
    ax.add_patch(Rectangle((x, y), BW, UH, edgecolor=edge, linewidth=0.6, zorder=3, **style))


def xpos(cx, price):
    return cx + PAD_L + (round((price - PRICES[0]) / TICK) + 0.5) * PITCH


def sketch(ax, cx, cy, change=None, *, when=r"$t_1$", key=False):   # key: the labelled book at t0
    """The book after `change` (None: the book at t0), in the panel whose
    bottom-left corner is (cx, cy).  Volume removed since t0 is drawn dashed,
    volume added since t0 dark, and the levels beyond K stand on a gray band."""
    t0, t1 = BOOK_T0, book_after(change)
    yb = cy + BASE
    x_lo, x_hi = cx + PAD_L, cx + PAD_L + len(PRICES) * PITCH
    top = yb + 4.25 * UH

    for side in "ba":                                   # band beyond level K, from the ranks at t1
        beyond = [p for p, r in ranks(t1, side).items() if r > K]
        if beyond:
            if side == "b":
                a, b = x_lo, xpos(cx, max(beyond)) + PITCH / 2
            else:
                a, b = xpos(cx, min(beyond)) - PITCH / 2, x_hi
            box(ax, a, yb, b - a, top - yb, BEYOND, zorder=1)

    ax.annotate("", xy=(x_hi + ARROW, yb), xytext=(x_lo - 0.012, yb), zorder=4,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=0, shrinkB=0, mutation_scale=4.5))
    for i, p in enumerate(PRICES):
        x = xpos(cx, p)
        ax.plot([x, x], [yb, yb - 0.014], lw=0.45, color=INK, zorder=4, solid_capstyle="butt")
        if i % 2 == 0:
            text(ax, x, yb - 0.022, f"{p:.1f}", 5.5, va="top")
    if not key:
        text(ax, cx + 0.075, yb + 0.085, when, 7.2)

    for side in "ba":
        for p in set(t0[side]) | set(t1[side]):
            v0, v1 = t0[side].get(p, 0), t1[side].get(p, 0)
            for k in range(max(v0, v1)):
                kind = "kept" if k < min(v0, v1) else ("added" if v1 > v0 else "removed")
                unit(ax, xpos(cx, p) - BW / 2, yb + k * UH, side, kind)

    if key:
        for side in "ba":
            for p, r in ranks(t0, side).items():
                text(ax, xpos(cx, p), top + 0.045, f"L{r}", 5.5, color=MUTED)
            xs = [xpos(cx, p) for p in t0[side]]
            text(ax, sum(xs) / len(xs), top + 0.15, "bids" if side == "b" else "asks", 6.2)
        a, b = xpos(cx, max(t0["b"])) + BW / 2 + 0.012, xpos(cx, min(t0["a"])) - BW / 2 - 0.012
        y = yb + 1.05 * UH
        ax.plot([a, b], [y, y], lw=0.5, color=INK, zorder=4)
        for x in (a, b):
            ax.plot([x, x], [y - 0.022, y + 0.022], lw=0.5, color=INK, zorder=4)
        text(ax, (a + b) / 2, y + 0.058, "spread", 5.8)
        ax.annotate("", xy=(x_lo - 0.012, top + 0.03), xytext=(x_lo - 0.012, yb), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=0, shrinkB=0, mutation_scale=4.5))
        text(ax, x_lo - 0.075, (yb + top) / 2, "volume", 6.0, rotation=90)
        text(ax, (x_lo + x_hi) / 2, yb - 0.118, "price", 6.0, va="top")
        return

    cls, side, delta = change["event"]
    note = rf"$\delta={delta}$" if delta <= K else rf"$\delta={delta}>K$"
    x = xpos(cx, change["price"])
    if cls == "IS":                                     # ticks from the best quote at t0 to the new price
        best = min(t0["a"]) if side == "a" else max(t0["b"])
        xb = xpos(cx, best)
        y = yb + (t0[side][best] + 0.55) * UH
        ax.plot([x, xb], [y, y], lw=0.55, color=INK, zorder=5)
        for xe in (x, xb):
            ax.plot([xe, xe], [y - 0.022, y + 0.022], lw=0.55, color=INK, zorder=5)
        ax.plot([x, x], [yb + t1[side][change["price"]] * UH + 0.012, y - 0.022],
                lw=0.45, color=INK, zorder=5, linestyle=(0, (1.2, 1.4)))
        text(ax, (x + xb) / 2, y + 0.062, note, 6.2)
    else:                                               # rank of the changed price at t1
        bar_top = yb + max(t0[side].get(change["price"], 0), t1[side].get(change["price"], 0)) * UH
        y = top + 0.055
        if y - 0.05 - bar_top > 0.03:
            ax.plot([x, x], [bar_top + 0.012, y - 0.05], lw=0.45, color=INK, zorder=5)
        shift = max(0.0, (cx + 0.21) - x) if delta > K else 0.0     # keep a long note inside the panel
        text(ax, x + shift, y, note, 6.2)


def type_label(event):
    cls, side, delta = event
    return rf"({cls}, ${side}$, {delta})" if delta <= K else rf"({cls}, ${side}$, >$K$)"


def build():
    q, yn, cls_h, bar4, row, leg = 0.21, 0.18, 0.33, 0.17, 0.92, 0.21
    block = 2 * q + 2 * yn + 3 * GAP                    # questions 2 and 3 with their answers
    H = q + yn + block + cls_h + q + 2 * bar4 + 2 * row + leg + 9 * GAP
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---- questions 1-3: the class, as in the old figure
    y = H - q
    label_box(ax, 0, y, W, q, r"1. Was the volume taken by a trade in $(t_0,\,t_1]$?")
    y -= GAP + yn
    label_box(ax, XC[0], y, COL, yn, "Yes")
    label_box(ax, XC[1], y, W - XC[1], yn, "No")
    y_block = y - GAP - block                           # bottom of the block
    # column 1: the trade behind the market order
    box(ax, XC[0], y_block, COL, block, BAR)
    text(ax, XC[0] + COL / 2, y_block + block - 0.13, r"Trade in $(t_0,\,t_1]$", 6.6)
    tw, th, tx, ty = COL - 0.24, 0.19, XC[0] + 0.12, y_block + 0.16
    box(ax, tx, ty, tw, 2 * th, TABLE)
    ax.plot([tx, tx + tw], [ty + th, ty + th], lw=0.4, color="white", zorder=2)
    for i, (head, val) in enumerate((("Price", "10.2"), ("Amount", "2"), ("Sell", "False"))):
        xm = tx + (i + 0.5) * tw / 3
        if i:
            ax.plot([tx + i * tw / 3] * 2, [ty, ty + 2 * th], lw=0.4, color="white", zorder=2)
        text(ax, xm, ty + 1.5 * th, head, 6.2)
        text(ax, xm, ty + 0.5 * th, val, 6.2)
    # columns 2-4
    y -= GAP + q
    label_box(ax, XC[1], y, W - XC[1], q, "2. Did the volume at the price decrease?")
    y -= GAP + yn
    label_box(ax, XC[1], y_block, COL, y + yn - y_block, "Yes")
    label_box(ax, XC[2], y, W - XC[2], yn, "No")
    y -= GAP + q
    label_box(ax, XC[2], y, W - XC[2], q, r"3. Is the price inside the spread at $t_0$?")
    y -= GAP + yn
    label_box(ax, XC[2], y, COL, yn, "Yes")
    label_box(ax, XC[3], y, COL, yn, "No")
    assert abs(y - y_block) < 1e-9

    # ---- the four classes and their level
    y -= GAP + cls_h
    rank = r"$\delta$ = rank of the price at $t_1$"
    for x, name, level in zip(XC, ("Market order (MO)", "Cancel order (CO)", "Inside-spread order (IS)",
                                   "Limit order (LO)"),
                              (r"$\delta=1$", rank, r"$\delta$ = ticks of improvement", rank)):
        box(ax, x, y, COL, cls_h, BAR)
        text(ax, x + COL / 2, y + cls_h - 0.105, name, 6.9, fontweight="bold", fit=COL - 0.06)
        text(ax, x + COL / 2, y + 0.095, level, 6.3, fit=COL - 0.06)

    # ---- question 4: the level
    y -= GAP + q
    label_box(ax, 0, y, W, q, r"4. Is the level $\delta$ at most $K$?")
    y -= GAP + bar4
    # Wording as the author asked for it (2026-11-23).  It is a fixed string: the
    # panels and the legend below are still drawn with the K set at the top.
    label_box(ax, 0, y, W, bar4, r"Yes: type $(c,\,s,\,\delta)$ with $\delta\leq K$.  62 types for $K=10$", 6.6)
    y -= GAP + row
    for x, name in zip(XC, ("MO", "CO_in", "IS_in", "LO_in")):
        box(ax, x, y, COL, row, CELL)
        sketch(ax, x, y, EXAMPLES[name])
        text(ax, x + COL / 2, y + row - 0.085, type_label(EXAMPLES[name]["event"]), 6.8)
    y_no = y - GAP - bar4
    label_box(ax, XC[1], y_no, W - XC[1], bar4, r"No: out-of-$K$ type $(c,\,s,$ >$K)$.  6 types", 6.6)
    y = y_no - GAP - row
    for x, name in zip(XC[1:], ("CO_out", "IS_out", "LO_out")):
        box(ax, x, y, COL, row, CELL)
        sketch(ax, x, y, EXAMPLES[name])
        text(ax, x + COL / 2, y + row - 0.085, type_label(EXAMPLES[name]["event"]), 6.8)
    # column 1 has no out-of-K type (a market order has level 1): the key goes here
    kh = row + GAP + bar4
    box(ax, XC[0] + 0.004, y + 0.004, COL - 0.008, kh - 0.008, "white", edgecolor="#9a9a9a", linewidth=0.5)
    sketch(ax, XC[0], y + 0.105, None, key=True)
    text(ax, XC[0] + COL / 2, y + kh - 0.095, r"Book at $t_0$, in every panel", 6.6, fit=COL - 0.08)

    y -= GAP + leg
    return fig, ax, y + leg / 2 - 0.005                 # the legend goes on this line, see finish()


def finish(fig, ax, y_legend):
    """Lay the legend out from measured text widths, then verify that every
    fitted label is inside its box."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()

    def width(t):
        return t.get_window_extent(r).width / fig.dpi

    entries = [("kept", "bid, ask volume"), ("removed", "removed since $t_0$"), ("added", "added since $t_0$"),
               ("beyond", rf"beyond level $K$ (drawn with $K={K}$)")]
    texts = [text(ax, 0, y_legend, lab, 6.3, ha="left") for _, lab in entries]
    fig.canvas.draw()
    swatch = [0.2 if kind == "beyond" else 2 * BW + 0.03 for kind, _ in entries]
    sep, pad = 0.24, 0.05
    total = sum(s + pad + width(t) for s, t in zip(swatch, texts)) + sep * (len(entries) - 1)
    if total > W - 0.08:
        raise SystemExit(f"legend is {total:.2f} in wide, the figure {W} in")
    x = (W - total) / 2
    for (kind, _), s, t in zip(entries, swatch, texts):
        if kind == "beyond":
            box(ax, x, y_legend - 0.055, s, 0.11, BEYOND, zorder=1)
        else:
            unit(ax, x, y_legend - UH / 2, "b", kind)
            unit(ax, x + BW + 0.03, y_legend - UH / 2, "a", kind)
        t.set_x(x + s + pad)
        x += s + pad + width(t) + sep
    fig.canvas.draw()
    for t, max_w, s in FITS:
        if width(t) > max_w:
            raise SystemExit(f"label does not fit its box ({width(t):.2f} in > {max_w:.2f} in): {s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-check", action="store_true", help="skip the run of the examples through the constructor")
    ap.add_argument("--name", default="fig_event_construction")
    args = ap.parse_args()
    if not args.no_check:
        check_with_constructor()
    fig, ax, y_legend = build()
    finish(fig, ax, y_legend)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 400})):
        out = os.path.join(FIGS, f"{args.name}.{ext}")
        fig.savefig(out, **kw)
        print("wrote", os.path.relpath(out, PAPER))
    w, h = fig.get_size_inches()
    print(f"size {w:.2f} x {h:.2f} in")


if __name__ == "__main__":
    main()
