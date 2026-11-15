#!/usr/bin/env python3
"""Aggregate the wash-arm detector outputs across pairs into LaTeX tables.

    python3 scripts/wash/collect_results.py --root experiments/wash/krkn_oct \
        --out paper/tables/tab_wash_krkn.tex

Reads <root>/<pair>/detect/per_day.csv and summary.json. For each pair the
table reports, averaged over reference days and over suspect days:
  * pooled mean rescaled gap (model fit check; 1 under the model),
  * 3S psi median for the MO_b / MO_a subprocesses (2 under the model),
  * exceedance rate of the MO_a second-order state (gamma 0.98) on suspect
    days (reference rate is 2*alpha by construction),
  * ping-pong and self-match triggered gaps with U < 0.01 (1% under the model),
  * number of alarm episodes on the suspect days.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

SUSPECTS = ["funusd", "fluxusd", "zamausd", "sxtusd", "deepusd", "prousd", "spaceusd", "cfgusd", "plumeusd", "zrxusd"]
CONTROLS = ["btcusd", "ethusd", "xrpusd"]
PATTERNS = ["self_match", "ping_pong", "prearranged", "scheduled", "clocked", "marking", "mirror"]


def load(root: Path, pair: str):
    p = root / pair / "detect" / "per_day.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(p.open()))
    summ = json.loads((root / pair / "detect" / "summary.json").read_text())
    return rows, summ


def avg(rows, key, role):
    v = []
    for r in rows:
        if r["role"] == role and r.get(key) not in (None, "", "nan"):
            try:
                v.append(float(r[key]))
            except ValueError:
                pass
    return mean(v) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    lines = [r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
             r"Pair & Role & $\bar{\Delta u}$ & $\psi_{\mathrm{MO}_b}$ & $\psi_{\mathrm{MO}_a}$ & "
             r"$d^{(2)}_{\mathrm{MO}}$ exc. & self (n/day) & ping & mirror & runs & clocked & mark KS \\",
             r"\midrule"]
    recs = []
    recall_lines = [r"\begin{tabular}{l" + "r" * len(PATTERNS) + "}", r"\toprule",
                    "Pair & " + " & ".join(p.replace("_", " ") for p in PATTERNS) + r" \\", r"\midrule"]
    for role_name, pairs in (("suspect", SUSPECTS), ("control", CONTROLS)):
        for pair in pairs:
            got = load(root, pair)
            if got is None:
                lines.append(f"{pair[:-3].upper()} & {role_name} & \\multicolumn{{8}}{{l}}{{(not run)}} \\\\")
                continue
            rows, summ = got
            rec = {"pair": pair, "role": role_name}
            for ref_or_sus in ("reference", "suspect"):
                k = ref_or_sus
                rec[f"du_{k}"] = avg(rows, "pooled.mean_du", k)
                rec[f"psi_mob_{k}"] = avg(rows, "MO_b.psi_median", k)
                rec[f"psi_moa_{k}"] = avg(rows, "MO_a.psi_median", k)
                rec[f"d2x_{k}"] = mean([avg(rows, "MO_a.d2_0.98.exceed", k), avg(rows, "MO_b.d2_0.98.exceed", k)])
                rec[f"self_{k}"] = avg(rows, "self_match_b.n_matched_U_lt_0.01", k) + avg(rows, "self_match_a.n_matched_U_lt_0.01", k)
                rec[f"ping_{k}"] = mean([avg(rows, "ping_pong_b.a_first_U_below_ref", k),
                                         avg(rows, "ping_pong_a.a_first_U_below_ref", k)])
                rec[f"mirror_{k}"] = mean([avg(rows, "mirror_b.within_100ms_U_lt_0.01", k),
                                           avg(rows, "mirror_a.within_100ms_U_lt_0.01", k)])
                rec[f"runs_{k}"] = avg(rows, "runs.n_p_lt_0.01", k)
                rec[f"clocked_{k}"] = avg(rows, "clocked.n_flagged", k)
                rec[f"ks_{k}"] = avg(rows, "marking.ks_ratio", k)
            rec["alarms"] = summ.get("n_alarm_episodes", 0)
            rc = summ.get("recall") or {}
            for pn in PATTERNS:
                rec[f"recall_{pn}"] = rc.get(pn, {}).get("recall", float("nan"))
                rec[f"recall_n_{pn}"] = rc.get(pn, {}).get("n", 0)
            recs.append(rec)
            name = pair[:-3].upper()
            for k in ("reference", "suspect"):
                lines.append(
                    f"{name if k == 'reference' else ''} & {k} & {rec[f'du_{k}']:.2f} & {rec[f'psi_mob_{k}']:.1f} & "
                    f"{rec[f'psi_moa_{k}']:.1f} & {rec[f'd2x_{k}']:.3f} & {rec[f'self_{k}']:.1f} & {rec[f'ping_{k}']:.3f} & "
                    f"{rec[f'mirror_{k}']:.3f} & {rec[f'runs_{k}']:.1f} & {rec[f'clocked_{k}']:.1f} & {rec[f'ks_{k}']:.2f} \\\\")
            recall_lines.append(name + " & " + " & ".join(
                (f"{rec[f'recall_{pn}']:.2f}" if rec[f'recall_n_{pn}'] else "--") for pn in PATTERNS) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    Path(args.out).write_text("\n".join(lines) + "\n")
    recall_lines += [r"\bottomrule", r"\end{tabular}"]
    rp = Path(args.out).with_name(Path(args.out).stem + "_recall.tex")
    rp.write_text("\n".join(recall_lines) + "\n")
    print(f"wrote {rp}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            keys = sorted({k for r in recs for k in r})
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(recs)
    print(f"wrote {args.out} ({len(recs)} pairs)")


if __name__ == "__main__":
    main()
