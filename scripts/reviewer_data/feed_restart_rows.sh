#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N restarts
#$ -l h_rt=4:00:00
#$ -l tmem=3G
#$ -l h_vmem=3G
#$ -t 1-24
# Feed restarts in the raw order book and the market-order blocks they leave in
# the built events (see feed_restart_rows.py). Default: the benchmark sets, the
# Gemini set and every Kraken set.
#
#   cd /SAN/medic/TFOW/reviewer_data
#   qsub -o logs/ -l h='!hoots*' code/feed_restart_rows.sh
#   # merge afterwards:
#   (head -1 restarts/part_1.tsv; tail -q -n +2 restarts/part_*.tsv | sort) > FEED_RESTARTS.tsv
#   (head -1 restarts/list_1.tsv; tail -q -n +2 restarts/list_*.tsv | sort) > FEED_RESTART_LIST.tsv
# Other sets: -v SETS=binc_mars  ('+' joins several, because qsub -v splits on commas)
hostname; date
[ -d /SAN/medic/TFOW ] || { echo "SAN_NOT_VISIBLE host=$(hostname)"; exit 1; }
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null
CODE="${CODE:-/SAN/medic/TFOW/reviewer_data/code}"
OUTDIR="${OUTDIR:-/SAN/medic/TFOW/reviewer_data/restarts}"
NTASKS="${NTASKS:-24}"          # must equal the -t range
if [ -z "${SETS:-}" ]; then
  SETS="cbse_btc_7d,cbse_eth_7d,cbse_sol_7d,gmni_eth_7_v2_marks"
  for d in /SAN/medic/TFOW/data/events/krkn_*_oct; do SETS="$SETS,$(basename "$d")"; done
fi
SETS="${SETS//+/,}"
mkdir -p "$OUTDIR"
python3 -u "$CODE/feed_restart_rows.py" --sets "$SETS" --ntasks "$NTASKS" --task "${SGE_TASK_ID:-1}" \
        --out "$OUTDIR/part_${SGE_TASK_ID:-1}.tsv" --list "$OUTDIR/list_${SGE_TASK_ID:-1}.tsv"
rc=$?
date; echo "RESTARTS_DONE task=${SGE_TASK_ID:-1} rc=$rc"
exit $rc
