#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N cbse_fetch_ext
#$ -l h_rt=8:00:00
#$ -l tmem=4G
#$ -l h_vmem=4G
# Extend the Coinbase raw archive beyond January 2026 for the "longer periods"
# request of ICLR reviewer qLsX (and reviewer iGDJ's "seven days, one venue").
#
# January 2026 (31 days) is already on the SAN for btcusdt/ethusdt/solusdt
# (+ xrpusdt/dogeusdt/bnbusd); the paper used days 1-7 only. This job adds
# February and March 2026 for the three benchmark assets, giving one contiguous
# quarter (1 Jan - 31 Mar 2026, 90 days) for day-level and out-of-time splits.
# Raw size: 13.5 GB (354 files; dry-run of 2026-11-11 found none missing).
#
#   cd ~/simulation && mkdir -p logs/reviewer_data
#   qsub -o logs/reviewer_data/ scripts/reviewer_data/fetch_cbse_extend.sh
#   # other spans / assets. `qsub -v` splits its argument on commas, so lists are
#   # written with '+' here and converted below:
#   qsub -o logs/reviewer_data/ -v SPEC=2026-04:1-30+2026-05:1-31,PAIRS=btcusdt+ethusdt+solusdt \
#        scripts/reviewer_data/fetch_cbse_extend.sh
#
# While the cluster home is at quota, the deployed copy lives on the SAN:
#   cd /SAN/medic/TFOW/reviewer_data && qsub -o logs/ -l h='!hoots*' code/fetch_cbse_extend.sh
#
# Reuses scripts/wash/gcs_fetch.py (idempotent; validates every gz).
hostname; date
REPO="${REPO:-$HOME/simulation}"
cd "$HOME/volume-set-mtpp" || exit 1
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null
source venv/bin/activate 2>/dev/null
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

EXCHANGE="${EXCHANGE:-cbse}"
PAIRS="${PAIRS:-btcusdt,ethusdt,solusdt}"; PAIRS="${PAIRS//+/,}"
SPEC="${SPEC:-2026-02:1-28 2026-03:1-31}"; SPEC="${SPEC//+/ }"   # <YYYY-MM>:<day-range> entries

[ -d /SAN/medic/TFOW ] || { echo "SAN_NOT_VISIBLE host=$(hostname)"; exit 1; }
rc=0
for s in $SPEC; do
  mo="${s%%:*}"; dd="${s##*:}"
  echo "== fetch $EXCHANGE $PAIRS $mo days $dd  $(date)"
  python3 "$REPO/scripts/wash/gcs_fetch.py" --exchange "$EXCHANGE" --pairs "$PAIRS" --month "$mo" --days "$dd" || rc=1
done
date; echo "FETCH_DONE rc=$rc"
exit $rc
