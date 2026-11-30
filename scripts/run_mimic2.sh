#!/usr/bin/env bash
# SINGLE ENTRY POINT for the evaluation of mimic2, requested 2026-11-29:
# the photon-counting rate law (volume_set_mtpp/models/mimic2_decoder.py) with
# channel and background memories 1 us, 10 us, ..., 100 s, on 7 days of the
# Coinbase book-rule events of BTC, ETH and SOL, rollouts drawn by Ogata
# thinning (under a local bound).
#
# Per coin: the 7 days from FIRST_DAY of events_book/cbse_<coin>usdt_45d_book,
# linked into a set of their own (the BTC set is the one of the physics_mimic
# cap sweep of 2026-11-28, run_physics_mimic_zmax.sh), whole-day split
# 5 / 1 / 1, 68 types, 3 training seeds, same backbone, optimiser and 12
# epochs as that sweep, streaming prediction metrics on the test day, rate
# calibration on the validation day, 3 rollout seeds of 32 x 600 s after a
# 900 s burn-in.  The day caches of the 45-day sets are reused.
#
# Per coin it submits three 3-task arrays (tasks 10-12 of ss2p2i_book.sh =
# arm mimic2, training seeds 1-3), one per stage:
#   train      settings check, unit tests (tests/test_mimic2.py), training
#   genuine    streaming prediction metrics on the test day
#   sf         rate calibration, then the 3 rollout seeds in one batch
# Task i of a later stage waits for task i of the train array.  A report job
# per coin, held on its three arrays, joins the stage logs and writes
# <coin>/REPORT.txt; where a physics_mimic cap sweep on the same days exists
# (BTC), its rows are printed beside mimic2's.  One last job, held on every
# report, writes ALL_REPORTS.txt, which ends with "TASKS_OK n of N".
#
#   ssh peacock
#   bash /SAN/medic/TFOW/reviewer_data/code/mimic2/scripts/run_mimic2.sh
#
#   COINS="eth"            one coin only
#   TASKS=10               one training seed only (10, 11, 12 = seeds 1, 2, 3)
#   STAGES="sf"            only these stages, on the checkpoints that exist
#   OVERWRITE=1            needed when "train" is among the stages and a coin has task folders
#   M2_MEMORIES=1e-3+1     other memories ('+' between values: qsub -v splits on commas)
#   CLOSED_SAMPLER=inversion   draw rollouts by inverting the compensator (default thinning)
#   DRYRUN=1               print the qsub lines, submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/mimic2}"
COINS="${COINS:-btc eth sol}"
TASKS="${TASKS:-10-12}"
STAGES="${STAGES:-train genuine sf}"
STREAM_LANES="${STREAM_LANES:-32}"
ROLLOUT_BATCH="${ROLLOUT_BATCH:-1}"
M2_MEMORIES="${M2_MEMORIES:-1e-6+1e-5+1e-4+1e-3+1e-2+1e-1+1+10+100}"
CLOSED_SAMPLER="${CLOSED_SAMPLER:-thinning}"
# Added 2026-11-30.  M2_BG_CENTRE=1: centred background kicks (M6c).
# FIELD_TRACE=1: the sf stage records the field at every arrival of the
# calibrated rollouts and writes <task>/field_trace.txt.  COMPARE: another
# mimic2 experiment root whose table is printed below this one's.
# JOBNAME: prefix of the job names.
M2_BG_CENTRE="${M2_BG_CENTRE:-0}"
FIELD_TRACE="${FIELD_TRACE:-0}"
COMPARE="${COMPARE:-}"
JOBNAME="${JOBNAME:-mimic2}"
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
SPLIT_DAYS="${SPLIT_DAYS:-5+1+1}"
CAL_STEP="${CAL_STEP:-1.25}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/mimic2}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic2_${NDAYS}d}"
MEM_TXT="$(echo "$M2_MEMORIES" | tr '+' ' ') s"
STAMP="$(date -u +%Y%m%d%H%M%S)"
for f in scripts/ss2p2i_book.sh scripts/ss2p2i_finish.sh scripts/mimic2_report.py volume_set_mtpp/models/mimic2_decoder.py; do
  [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
done
for s in $STAGES; do
  case "$s" in train|genuine|sf) ;; *) echo "bad stage '$s' in STAGES (train genuine sf)"; exit 1 ;; esac
done
case "$CLOSED_SAMPLER" in thinning|inversion) ;; *) echo "bad CLOSED_SAMPLER '$CLOSED_SAMPLER' (thinning | inversion)"; exit 1 ;; esac
HAS_TRAIN=0; case " $STAGES " in *" train "*) HAS_TRAIN=1 ;; esac
for COIN in $COINS; do
  [ -d "/SAN/medic/TFOW/data/events_book/cbse_${COIN}usdt_45d_book" ] || { echo "missing event set for $COIN"; exit 1; }
  if [ "$HAS_TRAIN" = "1" ] && [ "${OVERWRITE:-0}" != "1" ] && [ "${DRYRUN:-0}" != "1" ]; then
    if ls -d "$EXP/$COIN"/mimic2-s[0-9]* > /dev/null 2>&1; then
      echo "$EXP/$COIN already holds task folders; the train stage would delete them."
      echo "Use another EXP, or STAGES without train, or OVERWRITE=1."
      exit 1
    fi
  fi
done
mkdir -p "$LOGS" "$EXP"
cd "$LOGS"
submit(){ if [ "${DRYRUN:-0}" = "1" ]; then echo "DRYRUN qsub $*" >&2; echo 0; else qsub -terse "$@" | head -1 | cut -d. -f1; fi; }

REPORTS=""
for COIN in $COINS; do
  SRC="/SAN/medic/TFOW/data/events_book/cbse_${COIN}usdt_45d_book"
  DATA="/SAN/medic/TFOW/data/events_book/cbse_${COIN}usdt_${NDAYS}d_book_${FIRST_DAY//-/}"
  ROOT="$EXP/$COIN"
  BASELINE="/SAN/medic/TFOW/reviewer_data/experiments/physics_mimic_zmax_${COIN}${NDAYS}d_fast"
  [ -d "$BASELINE" ] || BASELINE=""
  # ---- the 7-day set: links to NDAYS consecutive files of the 45-day set ----
  mapfile -t ALLF < <(ls "$SRC"/*.jsonl.gz | sort)
  START=-1
  for i in "${!ALLF[@]}"; do case "${ALLF[$i]}" in *"_${FIRST_DAY}.jsonl.gz") START=$i ;; esac; done
  [ "$START" -ge 0 ] || { echo "no file for $FIRST_DAY in $SRC"; exit 1; }
  [ $((START + NDAYS)) -le "${#ALLF[@]}" ] || { echo "fewer than $NDAYS files from $FIRST_DAY in $SRC"; exit 1; }
  if [ "${DRYRUN:-0}" != "1" ]; then
    mkdir -p "$DATA"
    # written only where they differ, so a set that running jobs read is not touched
    for f in "${ALLF[@]:$START:$NDAYS}"; do
      l="$DATA/$(basename "$f")"
      [ "$(readlink "$l" 2>/dev/null || true)" = "$f" ] || ln -sfn "$f" "$l"
    done
    NLINK=$(ls "$DATA"/*.jsonl.gz | wc -l)
    [ "$NLINK" -eq "$NDAYS" ] || { echo "$DATA holds $NLINK files, expected $NDAYS (remove the folder and rerun)"; exit 1; }
    INFO="$(cat "$SRC/BUILD_INFO" 2>/dev/null || true; echo "subset=${NDAYS} days from ${FIRST_DAY} of $(basename "$SRC") (symbolic links)")"
    [ "$(cat "$DATA/BUILD_INFO" 2>/dev/null || true)" = "$INFO" ] || echo "$INFO" > "$DATA/BUILD_INFO"
  fi
  echo "$COIN data: $DATA ($(ls "$DATA" 2>/dev/null | grep -c jsonl) files)"

  VARS="REPO=$REPO,COIN=$COIN,ROOT=$ROOT,DATA=$DATA,CACHE=$SRC/.day_cache,MAXFILES=$NDAYS,SPLIT_DAYS=$SPLIT_DAYS,M2_MEMORIES=$M2_MEMORIES,CAL_STEP=$CAL_STEP,BESTK=1,STREAM_LANES=$STREAM_LANES,ROLLOUT_BATCH=$ROLLOUT_BATCH,RUN_TESTS=1,CLOSED_SAMPLER=$CLOSED_SAMPLER,M2_BG_CENTRE=$M2_BG_CENTRE,FIELD_TRACE=$FIELD_TRACE"
  TID=""; IDS=""; LINE=""
  if [ "$HAS_TRAIN" = "1" ]; then
    TID=$(submit -N "${JOBNAME}_${COIN}_train" -t "$TASKS" -v "$VARS,STAGE=train" "$REPO/scripts/ss2p2i_book.sh")
    IDS="$TID"; LINE="train=$TID"
  fi
  for s in $STAGES; do
    [ "$s" = train ] && continue
    HOLD=""; [ -n "$TID" ] && HOLD="-hold_jid_ad $TID"
    SID=$(submit -N "${JOBNAME}_${COIN}_$s" -t "$TASKS" $HOLD -v "$VARS,STAGE=$s" "$REPO/scripts/ss2p2i_book.sh")
    IDS="${IDS:+$IDS,}$SID"; LINE="${LINE:+$LINE }$s=$SID"
  done

  RSH="$LOGS/_report_${COIN}.$STAMP.sh"
  cat > "$RSH" <<EOS
#!/usr/bin/env bash
#\$ -S /bin/bash
#\$ -cwd
#\$ -j y
#\$ -l h_rt=0:30:00
#\$ -l tmem=8G
#\$ -l h_vmem=8G
#\$ -l h=!hoots*
hostname; date
cd "$REPO"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "\$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$REPO"
export EXPECT_MODELS="mimic2"
STAGES="train genuine sf" bash scripts/ss2p2i_finish.sh "$ROOT"/mimic2-s[0-9]*      # stage logs -> master.log with the DONE line
{ echo "mimic2   $COIN   background kicks: \$( [ "$M2_BG_CENTRE" = 1 ] && echo "CENTRED (M6c)" || echo "as built (M6)" )"
  echo "mimic2   $COIN   memories $MEM_TXT (channel and background), sampler $CLOSED_SAMPLER, book-rule events, $NDAYS days from $FIRST_DAY (split ${SPLIT_DAYS//+/ / })"
  echo "written \$(date)"
  echo "task status:"; grep -h "^DONE" "$ROOT"/mimic2-s*/master.log 2>/dev/null | sed 's/^/  /'
  echo
  python3 scripts/mimic2_report.py "$ROOT" $BASELINE 2>&1
  echo
  echo "---------------- standard tables (mimic2 only)"
  python3 scripts/final_report.py "$ROOT" --seeds 1,2,3 --rollout-seeds 1,2,3 2>&1
  if [ -n "$COMPARE" ] && [ -d "$COMPARE/$COIN" ]; then
    echo; echo "---------------- for comparison: mimic2 in $COMPARE/$COIN"
    python3 scripts/mimic2_report.py "$COMPARE/$COIN" 2>&1
    for f in "$COMPARE/$COIN"/mimic2-s*/field_trace.txt; do
      [ -s "\$f" ] && { echo; echo "---------------- field trace, comparison run: \$f"; cat "\$f"; }
    done
  fi
  for f in "$ROOT"/mimic2-s*/field_trace.txt; do
    [ -s "\$f" ] && { echo; echo "---------------- field trace: \$f"; cat "\$f"; }
  done
} > "$ROOT/REPORT.txt" 2>&1
cat "$ROOT/REPORT.txt"
exit 0
EOS
  RID=$(submit -N "${JOBNAME}_report_$COIN" -hold_jid "$IDS${HOLD_EXTRA:+,$HOLD_EXTRA}" "$RSH")    # HOLD_EXTRA: other job ids the report waits for
  REPORTS="${REPORTS:+$REPORTS,}$RID"
  echo "$COIN: $LINE (tasks $TASKS) -> report $RID   results $ROOT"
  [ "${DRYRUN:-0}" = "1" ] || echo "$(date -u '+%Y-%m-%d %H:%M UTC') coin=$COIN $LINE report=$RID tasks=$TASKS memories=$M2_MEMORIES sampler=$CLOSED_SAMPLER data=$DATA stream_lanes=$STREAM_LANES rollout_batch=$ROLLOUT_BATCH bg_centre=$M2_BG_CENTRE field_trace=$FIELD_TRACE repo=$REPO baseline=${BASELINE:-none}" >> "$EXP/SUBMITTED.txt"
done

ASH="$LOGS/_report_all.$STAMP.sh"
cat > "$ASH" <<EOS
#!/usr/bin/env bash
#\$ -S /bin/bash
#\$ -cwd
#\$ -j y
#\$ -l h_rt=0:10:00
#\$ -l tmem=2G
#\$ -l h_vmem=2G
#\$ -l h=!hoots*
{ echo "mimic2: memories $MEM_TXT (channel and background), rollouts by $CLOSED_SAMPLER, book-rule events, $NDAYS days from $FIRST_DAY"
  echo "background kicks: \$( [ "$M2_BG_CENTRE" = 1 ] && echo "CENTRED (M6c): channel and background modes both jump by the jump minus its expected value" || echo "as built (M6, not centred)" )"
  echo "written \$(date)"
  for c in $COINS; do
    echo; echo "################################################################ \$c"
    cat "$EXP/\$c/REPORT.txt" 2>/dev/null || echo "no REPORT.txt for \$c"
  done
  echo; n_ok=\$(grep -h "^DONE" "$EXP"/*/mimic2-s*/master.log 2>/dev/null | grep -c "STATUS=0")
  n_all=\$(ls -d "$EXP"/*/mimic2-s[0-9]* 2>/dev/null | wc -l)
  echo "TASKS_OK \$n_ok of \$n_all"
} > "$EXP/ALL_REPORTS.txt" 2>&1
tail -1 "$EXP/ALL_REPORTS.txt"
EOS
ALL=$(submit -N "${JOBNAME}_report_all" -hold_jid "$REPORTS" "$ASH")
[ "${DRYRUN:-0}" = "1" ] || echo "$(date -u '+%Y-%m-%d %H:%M UTC') all-coins report=$ALL (held on $REPORTS)" >> "$EXP/SUBMITTED.txt"
echo "all-coins report job: $ALL (held on $REPORTS)"
echo
echo "watch:    qstat -u \$USER"
echo "progress: tail -n 2 $EXP/*/mimic2-s*/stage_*.log     (master.log is written by the report jobs)"
echo "results:  cat $EXP/ALL_REPORTS.txt     (per coin: $EXP/<coin>/REPORT.txt)"
echo "table:    python3 $REPO/scripts/mimic2_report.py $EXP/<coin> [physics_mimic sweep folder]     (any time; reads what exists)"
