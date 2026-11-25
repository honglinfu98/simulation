#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N evbook_report
#$ -l h_rt=0:30:00
#$ -l tmem=2G
# Report job of an event build with RULES=book: submitted by build_cbse_45d.sh
# with -hold_jid on every build array, so it runs once all of them have
# finished, and writes $OUT (tables) and <stem>_days.tsv (one row per pair and
# day) from the stats_*.json and verify_*.json files under $CHECK_DIR.
#
# `qsub -v` splits its argument on commas, so PAIRS and SPEC are '+'-separated.
hostname; date
REPO="${REPO:?REPO=<code tree>}"
PAIRS="${PAIRS:?}"; PAIRS="${PAIRS//+/ }"
SPEC="${SPEC:?}"; SPEC="${SPEC//+/ }"
SUFFIX="${SUFFIX:?}"
OUT="${OUT:?}"
CHECK_DIR="${CHECK_DIR:?}"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
[ -d /SAN/medic/TFOW ] || { echo "SAN_NOT_VISIBLE host=$(hostname)"; exit 1; }
bargs=()
[ -n "${BASELINE_TSV:-}" ] && bargs=(--baseline-tsv "$BASELINE_TSV" --baseline-name "${BASELINE_NAME:-earlier build}")
[ -n "${EVENTS_ROOT:-}" ] && bargs+=(--events-root "$EVENTS_ROOT")
# shellcheck disable=SC2086
python3 "$REPO/scripts/reviewer_data/event_book_report.py" --venue "${VENUE:-cbse}" --pairs $PAIRS \
    --suffix "$SUFFIX" --spec $SPEC --check-dir "$CHECK_DIR" ${bargs[@]+"${bargs[@]}"} --out "$OUT"
rc=$?
echo "REPORT_DONE rc=$rc $(date) $OUT"
exit $rc
