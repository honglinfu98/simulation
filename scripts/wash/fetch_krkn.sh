#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N wash_fetch
#$ -l h_rt=12:00:00
#$ -l tmem=4G
#$ -l h_vmem=4G
# Fetch raw Kraken order books + trades for the wash-trading pairs (Oct 2026).
# Suspects get the whole month window (days 1-29); dense controls get days 1-9
# only (their event construction is the expensive part). Idempotent.
#
#   qsub scripts/wash/fetch_krkn.sh          # or: bash scripts/wash/fetch_krkn.sh
hostname; date
REPO="${REPO:-$HOME/simulation}"
cd "$HOME/volume-set-mtpp" || exit 1
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null
source venv/bin/activate 2>/dev/null
export PYTHONUNBUFFERED=1

SUSPECTS="${SUSPECTS:-funusd,fluxusd,zamausd,sxtusd,deepusd,prousd,spaceusd,cfgusd,plumeusd,zrxusd}"
CONTROLS="${CONTROLS:-ethusd,solusd,xrpusd,pepeusd,hypeusd}"
MONTH="${MONTH:-2026-10}"
DAYS_SUSPECT="${DAYS_SUSPECT:-1-29}"
DAYS_CONTROL="${DAYS_CONTROL:-1-9}"

echo "== probe Coinbase listings for the same bases"
python3 "$REPO/scripts/wash/gcs_fetch.py" --pairs "$SUSPECTS,$CONTROLS" --probe cbse
echo "== fetch suspects $MONTH days $DAYS_SUSPECT"
python3 "$REPO/scripts/wash/gcs_fetch.py" --exchange krkn --pairs "$SUSPECTS" --month "$MONTH" --days "$DAYS_SUSPECT"
echo "== fetch controls $MONTH days $DAYS_CONTROL"
python3 "$REPO/scripts/wash/gcs_fetch.py" --exchange krkn --pairs "$CONTROLS" --month "$MONTH" --days "$DAYS_CONTROL"
echo "== fetch Coinbase same-asset reference for listed suspects (phase 2), days $DAYS_SUSPECT"
python3 "$REPO/scripts/wash/gcs_fetch.py" --exchange cbse --pairs "${CBSE_SUSPECTS:-zamausd,sxtusd,deepusd,prousd,cfgusd,plumeusd,zrxusd}" --month "$MONTH" --days "$DAYS_SUSPECT"
date; echo FETCH_DONE
