#!/usr/bin/env bash
# SINGLE ENTRY POINT for the two checks of the burst mechanism of mimic2,
# requested 2026-11-30.  Run on the login node:
#
#   bash /SAN/medic/TFOW/reviewer_data/code/mimic2_centred/scripts/run_mimic2_centred.sh
#
# 1. TRACE.  The BTC training seed 1 checkpoint of the mimic2 evaluation
#    (experiments/mimic2_7d/btc/mimic2-s1) is rolled out again with the same
#    settings and its calibrated kappa, and the field is recorded at every
#    arrival (STAGE=trace of ss2p2i_book.sh).  New files in that task folder
#    only: sf_trace_r1..3/, field_trace.npz, field_trace.txt (the per-mode
#    energies in simulation beside the same quantities on the real test
#    stream), stage_trace.log.  Nothing that exists there is changed.
#
# 2. CENTRED RETRAIN.  mimic2 in which the background modes follow the same
#    centred rule as the channel modes (M6c of mimic2_decoder.py,
#    --mimic2-bg-centre): every jump of the field is the jump minus its
#    expected value under the model's own mark distribution, so only the
#    unexpected part of an arrival moves the state.  Otherwise exactly the
#    mimic2 evaluation: same data, split, seeds, epochs, stages
#    (run_mimic2.sh).  The rollout stage also records the field
#    (FIELD_TRACE=1), and field_trace.txt has a CENTRING line that measures
#    the rule on the model's own samples.  Results in
#    experiments/mimic2_centred_7d/<coin>/REPORT.txt, which ends with the
#    table of the uncentred run and every field_trace.txt.
#
#   COINS="btc"            coins of the centred retrain (default btc eth sol, BTC submitted first)
#   TRACE_TASK=10          task of the uncentred run to trace (10, 11, 12 = seeds 1, 2, 3)
#   SKIP_TRACE=1           only the retrain;  SKIP_RETRAIN=1  only the trace
#   M2_REFERENCE=1         (added 2026-12-03) train with the reference amplitude in the type
#                          rates (M3h, --mimic2-reference).  Default 0 = the run of 2026-11-30.
#                          Use it with SKIP_TRACE=1 and a new EXP and LOGS, so that the folders
#                          of the 2026-11-30 run are not written to.
#   M2_BACKACTION=0        (with M2_REFERENCE=1) the jump only at an arrival.  Default 1 = the
#                          state after a click of homodyne counting (M6h) before the jump.
#   DRYRUN=1               print the qsub lines, submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/mimic2_centred}"
BASE_EXP="${BASE_EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic2_7d}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic2_centred_7d}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/mimic2_centred}"
COINS="${COINS:-btc eth sol}"
TRACE_COIN="${TRACE_COIN:-btc}"
TRACE_TASK="${TRACE_TASK:-10}"
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
M2_MEMORIES="${M2_MEMORIES:-1e-6+1e-5+1e-4+1e-3+1e-2+1e-1+1+10+100}"
for f in scripts/ss2p2i_book.sh scripts/run_mimic2.sh scripts/mimic2_field_trace.py volume_set_mtpp/models/mimic2_decoder.py; do
  [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
done
grep -q "bg_centre" "$REPO/volume_set_mtpp/models/mimic2_decoder.py" || { echo "$REPO has no centred-kick option"; exit 1; }
grep -q "field-trace" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" || { echo "$REPO has no field recording"; exit 1; }
grep -q "STAGE = trace\|STAGE\" = trace" "$REPO/scripts/ss2p2i_book.sh" || { echo "$REPO/scripts/ss2p2i_book.sh has no trace stage"; exit 1; }
mkdir -p "$LOGS" "$EXP"
submit(){ if [ "${DRYRUN:-0}" = "1" ]; then echo "DRYRUN qsub $*" >&2; echo 0; else qsub -terse "$@" | head -1 | cut -d. -f1; fi; }

TRID=""
if [ "${SKIP_TRACE:-0}" != "1" ]; then
  SEED=$(( (TRACE_TASK - 1) % 3 + 1 ))
  TB="$BASE_EXP/$TRACE_COIN/mimic2-s$SEED"
  [ -s "$TB/train/best_model.pt" ] || { echo "no checkpoint in $TB"; exit 1; }
  [ -s "$TB/sf_r1/stylized_facts_mimic2-s$SEED.json" ] || { echo "no calibrated rollout in $TB (its kappa is needed)"; exit 1; }
  SRC="/SAN/medic/TFOW/data/events_book/cbse_${TRACE_COIN}usdt_45d_book"
  DATA="/SAN/medic/TFOW/data/events_book/cbse_${TRACE_COIN}usdt_${NDAYS}d_book_${FIRST_DAY//-/}"
  [ -d "$DATA" ] || { echo "missing event set $DATA"; exit 1; }
  cd "$LOGS"
  TRID=$(submit -N "m2_trace_${TRACE_COIN}" -t "$TRACE_TASK" \
    -v "REPO=$REPO,COIN=$TRACE_COIN,ROOT=$BASE_EXP/$TRACE_COIN,DATA=$DATA,CACHE=$SRC/.day_cache,MAXFILES=$NDAYS,SPLIT_DAYS=5+1+1,M2_MEMORIES=$M2_MEMORIES,ROLLOUT_BATCH=1,CLOSED_SAMPLER=thinning,STAGE=trace" \
    "$REPO/scripts/ss2p2i_book.sh")
  echo "trace: job $TRID (task $TRACE_TASK) -> $TB/field_trace.txt"
  [ "${DRYRUN:-0}" = "1" ] || echo "$(date -u '+%Y-%m-%d %H:%M UTC') trace=$TRID task=$TRACE_TASK folder=$TB repo=$REPO" >> "$EXP/SUBMITTED.txt"
fi

if [ "${SKIP_RETRAIN:-0}" != "1" ]; then
  COINS="$COINS" EXP="$EXP" LOGS="$LOGS" REPO="$REPO" FIRST_DAY="$FIRST_DAY" NDAYS="$NDAYS" M2_MEMORIES="$M2_MEMORIES" \
    M2_BG_CENTRE=1 M2_REFERENCE="${M2_REFERENCE:-0}" M2_BACKACTION="${M2_BACKACTION:-1}" FIELD_TRACE=1 COMPARE="$BASE_EXP" JOBNAME="${JOBNAME:-m2c}" HOLD_EXTRA="$TRID" DRYRUN="${DRYRUN:-0}" \
    bash "$REPO/scripts/run_mimic2.sh"
fi
echo
echo "trace result:   $BASE_EXP/$TRACE_COIN/mimic2-s$(( (TRACE_TASK - 1) % 3 + 1 ))/field_trace.txt"
echo "centred result: $EXP/ALL_REPORTS.txt"
