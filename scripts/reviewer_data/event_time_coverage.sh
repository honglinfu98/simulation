#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N ev_timecov
#$ -l h_rt=4:00:00
#$ -l tmem=2G
#$ -l h_vmem=2G
#$ -t 1-24
# Time coverage inside every built event day file (see event_time_coverage.py):
# first and last row time, rows, events, longest silence. Catches day files that
# a wall-time kill cut short, which the day-level audit cannot see.
#
# The cluster HOME is at quota, so code and logs live on the SAN:
#   cd /SAN/medic/TFOW/reviewer_data
#   qsub -o logs/ -l h='!hoots*' code/event_time_coverage.sh
#   # afterwards, merge the parts:
#   python3 code/event_time_coverage.py --summarise timecov > EVENT_TIME_COVERAGE.tsv
# Restrict to some sets with a '+' list (qsub -v splits on commas):
#   qsub -o logs/ -l h='!hoots*' -t 1-4 -v NTASKS=4,SETS=cbse_btc_7d+cbse_eth_7d+cbse_sol_7d code/event_time_coverage.sh
# List every silence of a liquid pair (KEEP) into its own directory (OUTDIR):
#   qsub -o logs/ -l h='!hoots*' -t 1-6 -v NTASKS=6,KEEP=5000,OUTDIR=/SAN/medic/TFOW/reviewer_data/timecov_krkn,SETS=krkn_btcusd_oct+krkn_ethusd_oct+krkn_xrpusd_oct code/event_time_coverage.sh
# Raw order-book files instead of built events (190 G; 48 tasks take a few minutes each):
#   qsub -o logs/ -l h='!hoots*' -N raw_timecov -t 1-48 -v RAW=1,NTASKS=48 code/event_time_coverage.sh
#   python3 code/event_time_coverage.py --summarise timecov_raw > RAW_TIME_COVERAGE.tsv
hostname; date
[ -d /SAN/medic/TFOW ] || { echo "SAN_NOT_VISIBLE host=$(hostname)"; exit 1; }
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null
CODE="${CODE:-/SAN/medic/TFOW/reviewer_data/code}"
EVENTS="${EVENTS:-/SAN/medic/TFOW/data/events}"
OUTDIR="${OUTDIR:-/SAN/medic/TFOW/reviewer_data/timecov}"
NTASKS="${NTASKS:-24}"          # must equal the -t range
SETS="${SETS:-}"; SETS="${SETS//+/,}"
KEEP="${KEEP:-12}"            # longest silences listed per file
RAW="${RAW:-0}"               # 1 = scan the raw order-book files instead (SETS then lists venues)
EXTRA=""
if [ "$RAW" = 1 ]; then
  EXTRA="--raw"
  [ "$EVENTS" = /SAN/medic/TFOW/data/events ] && EVENTS=/SAN/medic/TFOW/data/full_order_book
  [ "$OUTDIR" = /SAN/medic/TFOW/reviewer_data/timecov ] && OUTDIR=/SAN/medic/TFOW/reviewer_data/timecov_raw
fi
mkdir -p "$OUTDIR"
python3 -u "$CODE/event_time_coverage.py" --events "$EVENTS" --ntasks "$NTASKS" --task "${SGE_TASK_ID:-1}" \
        --sets "$SETS" --keep-gaps "$KEEP" $EXTRA --out "$OUTDIR/part_${SGE_TASK_ID:-1}.tsv"
rc=$?
date; echo "TIMECOV_DONE task=${SGE_TASK_ID:-1} rc=$rc"
exit $rc
