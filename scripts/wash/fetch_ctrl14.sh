#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N wash_fetch14
#$ -l h_rt=8:00:00
#$ -l tmem=4G
#$ -l h_vmem=4G
# Fetch raw Kraken order books + trades for the 14-day design (days 16-29)
# for the dense controls btc/eth/xrp. Idempotent.
#   qsub -o logs/wash/ scripts/wash/fetch_ctrl14.sh
hostname; date
REPO="${REPO:-$HOME/simulation}"
cd "$HOME/volume-set-mtpp" || exit 1
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null
source venv/bin/activate 2>/dev/null
export PYTHONUNBUFFERED=1
PAIRS="${PAIRS:-btcusd,ethusd,xrpusd}"
MONTH="${MONTH:-2026-10}"
DAYS="${DAYS:-16-29}"
echo "== fetch $PAIRS $MONTH days $DAYS"
python3 "$REPO/scripts/wash/gcs_fetch.py" --exchange krkn --pairs "$PAIRS" --month "$MONTH" --days "$DAYS"
date; echo FETCH_DONE
