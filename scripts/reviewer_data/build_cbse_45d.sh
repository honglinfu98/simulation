#!/usr/bin/env bash
# Submit per-day event builds on Coinbase for the 45-day window 26 Sep - 9 Nov
# 2026. This is the clean-venue reference window of the wash study: the period
# of the Kraken study (October) plus the eleven days after the screen.
#
#   suspects  cfgusd plumeusd prousd sxtusd zrxusd deepusd zamausd   (raw on disk)
#   majors    btcusdt ethusdt xrpusdt   (the Kraken controls; raw on disk, fetched
#             with fetch_cbse_extend.sh, EXCHANGE=cbse, one job per month)
#
# Run on the LOGIN node, from the code tree the tasks should run:
#     bash <tree>/scripts/reviewer_data/build_cbse_45d.sh majors
#     OUTOFK=0 bash <tree>/scripts/reviewer_data/build_cbse_45d.sh suspects
#     HOLD=<job ids, comma separated> bash <tree>/... majors    # wait for fetch jobs
#     DRYRUN=1 bash <tree>/... majors                           # print the qsub commands
#
# Event vocabulary. OUTOFK=1 (default) keeps LO/CO beyond the 10th level, the
# input of the 68-type vocabulary, and writes cbse_<pair>_45d_e68. OUTOFK=0
# drops them and writes cbse_<pair>_45d, the 62-type sets built on 2026-11-15.
# With OUTOFK=1 each task also checks its day against cbse_<pair>_45d where that
# file exists (COMPARE_SUFFIX= turns the check off), and a report job that
# waits for every array writes one table for the whole build.
#
# Rule set. RULES=paper (default) is the construction of every set built before
# 2026-11-25. RULES=book builds the sets whose events reproduce the book (an
# emptied level is a CO, rows sharing a timestamp are one record, identical
# trades are kept, a trade is netted in the record that shows its decrease) and
# writes cbse_<pair>_45d_book. Each task then replays its events onto the raw
# book (VERIFY=1 in the worker), and the report job writes the tables of
# event_book_report.py. EVENTS_ROOT=<dir> writes the sets under <dir> instead
# of /SAN/medic/TFOW/data/events. The build of 2026-11-25:
#     RULES=book EVENTS_ROOT=/SAN/medic/TFOW/data/events_book PAIRS="btcusdt ethusdt solusdt" \
#         HRT=8:00:00 bash <tree>/scripts/reviewer_data/build_cbse_45d.sh majors
#
# One array per pair and month; the task id is the day of the month. The worker
# is the single event-construction script, scripts/build_events_day.sh, which
# skips a day whose output already exists and is a valid gzip, so this can be
# rerun to fill in failed days.
#
# Output: /SAN/medic/TFOW/data/events/cbse_<pair>_<SUFFIX>/events_cbse_<pair>_<day>.jsonl.gz
# Logs:   /SAN/medic/TFOW/reviewer_data/logs/build_cbse_<SUFFIX>/
# Report: /SAN/medic/TFOW/reviewer_data/experiments/build_cbse_<SUFFIX>/REPORT.txt
set -euo pipefail

GROUP="${1:?usage: build_cbse_45d.sh suspects|majors}"
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # code tree the tasks run
WORKER="${WORKER:-$REPO/scripts/build_events_day.sh}"
SPEC="${SPEC:-2026-09:26-30 2026-10:1-31 2026-11:1-9}"   # <YYYY-MM>:<day range>
OUTOFK="${OUTOFK:-1}"
RULES="${RULES:-paper}"
if [ "$RULES" = book ]; then
  SUFFIX="${SUFFIX:-45d_book}"; COMPARE_SUFFIX="${COMPARE_SUFFIX-}"
  REPORTER="${REPORTER:-$REPO/scripts/reviewer_data/event_book_report.sh}"
elif [ "$RULES" != paper ]; then
  echo "unknown RULES: $RULES (paper|book)"; exit 1
elif [ "$OUTOFK" = 0 ]; then
  SUFFIX="${SUFFIX:-45d}";     COMPARE_SUFFIX="${COMPARE_SUFFIX-}"
else
  SUFFIX="${SUFFIX:-45d_e68}"; COMPARE_SUFFIX="${COMPARE_SUFFIX-45d}"
fi
REPORTER="${REPORTER:-$REPO/scripts/reviewer_data/event_build_report.sh}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/build_cbse_${SUFFIX}}"
REPORT_DIR="${REPORT_DIR:-/SAN/medic/TFOW/reviewer_data/experiments/build_cbse_${SUFFIX}}"
EVENTS=/SAN/medic/TFOW/data/events            # where the sets of earlier builds are
OUT_EVENTS="${EVENTS_ROOT:-$EVENTS}"           # where this build writes its sets (EVENTS_ROOT=<dir> for another root)

case "$GROUP" in
  suspects) PAIRS="${PAIRS:-cfgusd plumeusd prousd sxtusd zrxusd deepusd zamausd}"
            TMEM="${TMEM:-16G}"; HRT="${HRT:-24:00:00}" ;;
  majors)   PAIRS="${PAIRS:-btcusdt ethusdt xrpusdt}"
            TMEM="${TMEM:-24G}"; HRT="${HRT:-36:00:00}" ;;
  *) echo "unknown group: $GROUP (suspects|majors)"; exit 1 ;;
esac
[ -f "$WORKER" ] || { echo "worker missing: $WORKER"; exit 1; }
[ -f "$REPO/volume_set_mtpp/process/event_construction_chunked.py" ] || { echo "no constructor under REPO=$REPO"; exit 1; }
if [ "$OUTOFK" != 0 ] && ! grep -q 'OUTOFK' "$WORKER"; then
  echo "worker $WORKER predates out-of-K events; set REPO to a current code tree or OUTOFK=0"; exit 1
fi
if [ "$RULES" != paper ]; then
  grep -q 'RULES' "$WORKER" || { echo "worker $WORKER predates the rule sets; set REPO to a current code tree"; exit 1; }
  [ -f "$REPO/scripts/verify_event_book.py" ] || { echo "no scripts/verify_event_book.py under REPO=$REPO"; exit 1; }
fi
run() { if [ -n "${DRYRUN:-}" ]; then echo "DRYRUN qsub $*" >&2; echo "0"; else qsub -terse "$@"; fi; }
[ -n "${DRYRUN:-}" ] || mkdir -p "$LOGS" "$REPORT_DIR"
hold=(); [ -n "${HOLD:-}" ] && hold=(-hold_jid "$HOLD")

echo "Submitting $GROUP: out_of_k=$OUTOFK$([ "$RULES" != paper ] && echo " rules=$RULES") sets=cbse_<pair>_${SUFFIX} tmem=$TMEM h_rt=$HRT spec='$SPEC'"
echo "  code tree $REPO"
[ -n "$COMPARE_SUFFIX" ] && echo "  each day is checked against cbse_<pair>_${COMPARE_SUFFIX}"
jobs=""
for p in $PAIRS; do
  vars="VENUE=cbse,SYMBOL=${p},OUTSET=cbse_${p}_${SUFFIX},REPO=${REPO},OUTOFK=${OUTOFK}"
  [ "$RULES" != paper ] && vars="$vars,RULES=${RULES},VERIFY=1,CHECK_DIR=${REPORT_DIR}/check/cbse_${p}_${SUFFIX}"
  [ "$OUT_EVENTS" != "$EVENTS" ] && vars="$vars,OUTDIR=${OUT_EVENTS}/cbse_${p}_${SUFFIX}"
  if [ -n "$COMPARE_SUFFIX" ] && [ -d "$EVENTS/cbse_${p}_${COMPARE_SUFFIX}" ]; then
    vars="$vars,COMPARE_SET=cbse_${p}_${COMPARE_SUFFIX},COMPARE_DIR=${REPORT_DIR}/compare/cbse_${p}_${SUFFIX}"
  fi
  for s in $SPEC; do
    m="${s%%:*}"; d="${s##*:}"
    # hoots* nodes do not mount the SAN.
    jid=$(run -N "ev${SUFFIX}_${p}_${m#2026-}" -l h='!hoots*' -l tmem="$TMEM" -l h_rt="$HRT" \
          ${hold[@]+"${hold[@]}"} -o "$LOGS/" -v "$vars,MONTH=${m}" -t "$d" "$WORKER")
    jid="${jid%%.*}"
    jobs="${jobs:+$jobs,}$jid"
    echo "  ${p}  ${m}  days=${d}  -> cbse_${p}_${SUFFIX}  job=${jid}"
  done
done

# Report: runs once every array above has finished.
rvars="REPO=${REPO},PAIRS=${PAIRS// /+},SPEC=${SPEC// /+},SUFFIX=${SUFFIX},OUT=${REPORT_DIR}/REPORT.txt"
[ -n "$COMPARE_SUFFIX" ] && rvars="$rvars,COMPARE_DIR=${REPORT_DIR}/compare"
if [ "$RULES" != paper ]; then
  rvars="$rvars,CHECK_DIR=${REPORT_DIR}/check,EVENTS_ROOT=${OUT_EVENTS}"
  # arrivals of an earlier build of the same days, where its report exists (no spaces or commas in these)
  [ -n "${BASELINE_TSV:-}" ] && rvars="$rvars,BASELINE_TSV=${BASELINE_TSV},BASELINE_NAME=${BASELINE_NAME:-earlier_build}"
fi
rid=$(run -N "evrep_${SUFFIX}" -hold_jid "$jobs" -l h='!hoots*' -o "$LOGS/" -v "$rvars" "$REPORTER")
echo "  report job=${rid%%.*} (held on the arrays) -> ${REPORT_DIR}/REPORT.txt"
echo "Watch: qstat -u \$USER   Outputs: $OUT_EVENTS/cbse_*_${SUFFIX}/"
