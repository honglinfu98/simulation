#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N build_events
#$ -l h_rt=36:00:00
#$ -l tmem=24G
#$ -t 1-7
set -o pipefail

# Build trade-correct, lob_state event JSONL from raw order-book + trades, one
# SGE array task per January day. Parametrized over venue/symbol so a single
# script serves every (venue, symbol) -- the SINGLE event-construction pipeline.
#
# Constructor: volume_set_mtpp/process/event_construction_chunked.py, imported
# from the canonical `simulation` repo (flat layout). This is the only event
# construction code path; the old `volume-set-mtpp` forks are deprecated.
#
# Override per run with qsub -v, e.g.:
#   qsub -v VENUE=cbse,SYMBOL=btcusdt,OUTSET=cbse_btc_v3 -t 1-31 scripts/build_events_day.sh
#   qsub -v VENUE=gmni,SYMBOL=ethusdt,OUTSET=gmni_eth_v3 -t 1-31 scripts/build_events_day.sh
#   qsub -v VENUE=gmni,SYMBOL=btcusdt,OUTSET=gmni_btc_v3 -t 1-31 scripts/build_events_day.sh
#
# Event vocabulary: OUTOFK=1 (default) writes LO/CO beyond the KLEVELS-th level
# as events with level KLEVELS+1, the input of the 68-type vocabulary. OUTOFK=0
# drops them, which reproduces the files of the 62-type datasets. An existing
# valid output is skipped, so a rebuild with out-of-K events needs an OUTSET
# that does not exist yet (the 62-type sets were built into *_7d, *_45d, *_oct,
# *_v3); the loader warns when a file holds no out-of-K LO/CO. A set holds one
# construction: the first task records OUTOFK in <set>/BUILD_INFO and a task
# with the other setting stops (SET_MISMATCH), as does an OUTOFK=1 task on a
# set that has event files and no BUILD_INFO (built before out-of-K events).
#
# A day is written to events_<...>.part.gz and renamed to .jsonl.gz once it is
# complete and a valid gzip, so a killed task leaves no partial file under the
# name the loaders read.
#
# Rule set: RULES=paper (default) is the construction of every set built before
# 2026-11-25. RULES=book makes the events a complete account of the book (an
# emptied level is a CO, rows sharing a timestamp are one record, identical
# trades are kept, a trade is netted in the record that shows its decrease; see
# the constructor's docstring). A set holds one rule set, recorded in BUILD_INFO
# like OUTOFK; a set without a "rules=" line was built with the paper rules.
#
# Optional check for RULES=book, VERIFY=1: after the build the events are
# replayed onto the raw book (scripts/verify_event_book.py) and the result is
# kept as $CHECK_DIR/verify_<venue>_<symbol>_<day>.json, next to the
# constructor's counters, stats_<venue>_<symbol>_<day>.json. A day that is
# already built is verified if its verify file is missing.
#
# Optional check, COMPARE_SET=<set built without out-of-K events>: after the
# build the day is compared with the same day of that set
# (scripts/compare_event_builds.py); COMPARE_DIR=<dir> also keeps the result as
# compare_<venue>_<symbol>_<day>.json. The check does not change the exit status.
#
# h_rt is 36h (was 12h in the old per-venue scripts -- that walltime, not any
# code cap, truncated cbse_btc_7_v2 to ~14.5h/day; ast.literal_eval per book row
# is the bottleneck). A full 24h day needs ~20h compute on a dense book.

VENUE="${VENUE:-cbse}"
SYMBOL="${SYMBOL:-btcusdt}"
OUTSET="${OUTSET:-${VENUE}_${SYMBOL}_v3}"
CHUNKSIZE="${CHUNKSIZE:-20000}"
KLEVELS="${KLEVELS:-10}"
OUTOFK="${OUTOFK:-1}"    # 1 = keep LO/CO beyond level KLEVELS (68 types); 0 = drop them (62 types)
RULES="${RULES:-paper}"  # paper | book (see the header)
ATTACH_WAIT_MS="${ATTACH_WAIT_MS:-10}"   # RULES=book: how long a trade waits for its decrease
VERIFY="${VERIFY:-0}"    # RULES=book: 1 = replay the events onto the raw book after the build
CHECK_DIR="${CHECK_DIR:-}"   # where stats_*.json and verify_*.json go
MAXROWS="${MAXROWS:-}"   # empty = full day; set (e.g. MAXROWS=120000) for a quick smoke test
COMPARE_SET="${COMPARE_SET:-}"
COMPARE_DIR="${COMPARE_DIR:-}"

# Canonical code tree (flat layout: PYTHONPATH is the repo root, NOT repo/src).
REPO="${REPO:-$HOME/simulation}"
cd "$REPO" || { echo "REPO_MISSING $REPO" >&2; exit 1; }
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
# Reuse the existing working venv (pandas/numpy) from the old deploy; the canonical
# CODE comes from $REPO via PYTHONPATH, the DEPS come from the venv.
source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$REPO"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

MONTH="${MONTH:-2026-01}"   # YYYY-MM; array task id = day of month
DAY=$(printf "%s-%02d" "$MONTH" "$SGE_TASK_ID")
BASE="${BASE:-/SAN/medic/TFOW/data}"
RAW=$BASE/full_order_book/$VENUE/spot/$SYMBOL/$MONTH/full_order_book_${VENUE}_spot_${SYMBOL}_${DAY}.csv.gz
TRD=$BASE/trades/$VENUE/spot/$SYMBOL/$MONTH/trades_${VENUE}_spot_${SYMBOL}_${DAY}.csv.gz
OUTDIR="${OUTDIR:-$BASE/events/$OUTSET}"   # override for smoke builds that should stay out of data/events
OUT=$OUTDIR/events_${VENUE}_${SYMBOL}_${DAY}.jsonl.gz
PART=${OUT%.jsonl.gz}.part.gz
mkdir -p "$OUTDIR"

[ -r "$RAW" ] || { echo "SAN_NOT_VISIBLE_OR_MISSING host=$(hostname) $RAW" >&2; exit 1; }
[ -r "$TRD" ] || { echo "TRADES_MISSING $TRD" >&2; exit 1; }

# One construction per set (see the header).
case "$RULES" in paper|book) ;; *) echo "RULES must be paper or book, got $RULES" >&2; exit 1 ;; esac
INFO=$OUTDIR/BUILD_INFO
if [ -f "$INFO" ]; then
  grep -q "^out_of_k=$OUTOFK\$" "$INFO" || {
    echo "SET_MISMATCH $OUTDIR records $(grep '^out_of_k=' "$INFO"), this task has out_of_k=$OUTOFK" >&2; exit 1; }
  have_rules=$(sed -n 's/^rules=//p' "$INFO"); have_rules=${have_rules:-paper}
  [ "$have_rules" = "$RULES" ] || {
    echo "SET_MISMATCH $OUTDIR was built with rules=$have_rules, this task has rules=$RULES" >&2; exit 1; }
elif ls "$OUTDIR"/events_*.jsonl.gz >/dev/null 2>&1; then
  { [ "$OUTOFK" = 0 ] && [ "$RULES" = paper ]; } || {
    echo "SET_MISMATCH $OUTDIR holds event files built before out-of-K events; use a new OUTSET or OUTOFK=0 RULES=paper" >&2; exit 1; }
elif [ "$RULES" = paper ]; then
  printf 'out_of_k=%s\nk_levels=%s\n' "$OUTOFK" "$KLEVELS" > "$INFO"
else
  # written whole and renamed: array tasks start together and read this file
  printf 'out_of_k=%s\nk_levels=%s\nrules=%s\nattach_wait_ms=%s\n' "$OUTOFK" "$KLEVELS" "$RULES" "$ATTACH_WAIT_MS" \
    > "$INFO.tmp.$$" && mv -f "$INFO.tmp.$$" "$INFO"
fi
[ -n "$CHECK_DIR" ] && mkdir -p "$CHECK_DIR"
STATS=${CHECK_DIR:+$CHECK_DIR/stats_${VENUE}_${SYMBOL}_${DAY}.json}

if [ -s "$OUT" ] && gzip -t "$OUT" 2>/dev/null; then
  echo "SKIP_EXISTS_VALID $OUT"
else
  echo "BUILD_START $(date) venue=$VENUE sym=$SYMBOL day=$DAY host=$(hostname) repo=$REPO out_of_k=$OUTOFK rules=$RULES constructor=$(sha256sum volume_set_mtpp/process/event_construction_chunked.py 2>/dev/null | cut -c1-12)"
  python3 - <<PY
import json, os
from volume_set_mtpp.process.event_construction_chunked import process_data_files_chunked
_mr = "$MAXROWS"
_kw = {}
if "$RULES" != "paper":      # the paper rules are called as they always were
    _kw = dict(rules="$RULES", attach_wait_ms=float("$ATTACH_WAIT_MS"))
_stats = process_data_files_chunked(
    orderbook_file="$RAW",
    trades_file="$TRD",
    k_levels=$KLEVELS,
    chunksize=$CHUNKSIZE,
    max_rows=(int(_mr) if _mr else None),
    output_file="$PART",
    jsonl_format=True,
    out_of_k=("$OUTOFK" != "0"),
    **_kw,
)
if "$STATS" and _stats:
    _tmp = "$STATS" + f".tmp{os.getpid()}"
    with open(_tmp, "w") as f:
        json.dump(_stats, f, indent=1, sort_keys=True)
    os.replace(_tmp, "$STATS")
PY
  rc=$?
  [ $rc -ne 0 ] && { echo "BUILD_FAILED rc=$rc day=$DAY"; rm -f "$PART"; exit 1; }
  gzip -t "$PART" || { echo "GZIP_INVALID $PART"; rm -f "$PART"; exit 1; }
  mv -f "$PART" "$OUT" || { echo "RENAME_FAILED $PART"; exit 1; }
  echo "BUILD_OK $(date) day=$DAY size=$(du -h "$OUT" | cut -f1)"
fi

if [ "$VERIFY" = 1 ] && [ -n "$CHECK_DIR" ]; then
  VJSON=$CHECK_DIR/verify_${VENUE}_${SYMBOL}_${DAY}.json
  if [ -s "$VJSON" ] && [ "$VJSON" -nt "$OUT" ]; then
    echo "VERIFY_SKIPPED day=$DAY $VJSON is newer than the event file"
  else
    vargs=()
    [ -n "$MAXROWS" ] && vargs+=(--max-rows "$MAXROWS")
    echo "VERIFY_START $(date)"
    python3 scripts/verify_event_book.py "$RAW" "$OUT" --k "$KLEVELS" --json "$VJSON" ${vargs[@]+"${vargs[@]}"}
    echo "VERIFY_DONE $(date) day=$DAY rc=$?"
  fi
fi

if [ -n "$COMPARE_SET" ]; then
  OLD=$BASE/events/$COMPARE_SET/events_${VENUE}_${SYMBOL}_${DAY}.jsonl.gz
  if [ -r "$OLD" ]; then
    cargs=()
    [ -n "$MAXROWS" ] && cargs+=(--prefix)
    [ -n "$COMPARE_DIR" ] && cargs+=(--json "$COMPARE_DIR/compare_${VENUE}_${SYMBOL}_${DAY}.json")
    echo "COMPARE_START $(date) old=$OLD"
    python3 scripts/compare_event_builds.py "$OLD" "$OUT" ${cargs[@]+"${cargs[@]}"}
    crc=$?
    echo "COMPARE_DONE $(date) day=$DAY rc=$crc"
  else
    echo "COMPARE_SKIPPED day=$DAY no file $OLD"
  fi
fi
exit 0
