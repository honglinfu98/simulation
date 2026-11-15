# Wash-trading arm (Kraken, October 2026)

Implements the online detector of the paper's placeholder appendix
(`paper/section/appx_wash_trading.tex`): per-event SS2P2 compensator masses,
pooled and per event-type subset, turned into differential 3S residuals,
windowed 3S, triggered gaps with winner terms, and the hourly-marking test.

Pairs (from the 2026-10-29 Kraken screen of Cong et al. signatures):

| role | pairs | built days | train | reference | suspect |
|---|---|---|---|---|---|
| suspects | fun flux zama sxt deep pro space cfg plume zrx (usd) | 1-29 | 1-21 | 22-25 | 26-29 |
| controls | eth sol xrp pepe hype (usd) | 1-9 | 1-5 | 6-7 | 8-9 |

Each pair is scored under a reference SS2P2 trained on its **own** early days
(Shchur-style out-of-distribution recipe). This cannot separate a pair that is
washed every day from one that is not; the cross-pair comparison of residual
statistics and the Coinbase same-asset reference (phase 2) address that.

## Stages (cluster)

```bash
qsub scripts/wash/fetch_krkn.sh                 # 1. raw books + trades -> /SAN
bash scripts/wash/build_events_pairs.sh         # 2. per-day event arrays (login node)
qsub -t 1 scripts/wash/train_score.sh           # 3. smoke: funusd train+score+detect
qsub scripts/wash/train_score.sh                # 3. all 15 pairs
```

Stage 3 writes `experiments/wash/krkn_oct/<pair>/{train,scores,detect}`.
`scores/*.npz` is one file per day (see `wash_score.py` docstring);
`detect/per_day.csv`, `detect/alarms.csv`, `detect/summary.json` are the
detector outputs. Rsync `experiments/wash` back and compare pairs with
`python -m volume_set_mtpp.evaluation.wash_detect` locally if needed.

Scoring uses `--consistent-query-path` (CONSISTENT=1): inter-event queries use
the training semantics for layers > 0, the one-line fix recorded in the
2026-09-25 audit. Set CONSISTENT=0 to score with the locked-paper query path.
