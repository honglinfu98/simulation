#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N ev_report
#$ -l h_rt=0:30:00
#$ -l tmem=2G
# Report job of an event build: submitted by build_cbse_45d.sh with -hold_jid on
# every build array, so it runs once all of them have finished, and writes
# $OUT (table) and <stem>_days.tsv (one row per pair and day).
#
# `qsub -v` splits its argument on commas, so PAIRS and SPEC are '+'-separated.
hostname; date
REPO="${REPO:?REPO=<code tree>}"
PAIRS="${PAIRS:?}"; PAIRS="${PAIRS//+/ }"
SPEC="${SPEC:?}"; SPEC="${SPEC//+/ }"
SUFFIX="${SUFFIX:?}"
OUT="${OUT:?}"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
[ -d /SAN/medic/TFOW ] || { echo "SAN_NOT_VISIBLE host=$(hostname)"; exit 1; }
cargs=()
[ -n "${COMPARE_DIR:-}" ] && cargs=(--compare-dir "$COMPARE_DIR")
# shellcheck disable=SC2086
python3 "$REPO/scripts/reviewer_data/event_build_report.py" --venue "${VENUE:-cbse}" --pairs $PAIRS \
    --suffix "$SUFFIX" --spec $SPEC ${cargs[@]+"${cargs[@]}"} --out "$OUT"
rc=$?
echo "REPORT_DONE rc=$rc $(date) $OUT"
exit $rc
