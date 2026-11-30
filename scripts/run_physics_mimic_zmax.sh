#!/usr/bin/env bash
# SINGLE ENTRY POINT for the physics_mimic cap sweep, requested 2026-11-28:
# physics_mimic (the intf-full arm of ss2p2i_book.sh: channel read as ||Z||^2)
# with z_max = 6, 10, 14 and channel memories 0.2 ms / 2 s / 200 s, on 7 days
# of the Coinbase BTC book-rule events.  No base arm, no twin arm.
#
# Per cap it submits four 3-task arrays (training seeds 1-3; tasks 7-9 of
# ss2p2i_book.sh), one per stage:
#   train      settings check, unit tests, training
#   genuine    streaming prediction metrics on the test day
#   sf         rate calibration, then the 3 rollout seeds in one batch
#   selfread   the self-read rollout (own calibration)
# The last three need only the checkpoint.  Task i of each waits for task i of
# the train array (qsub -hold_jid_ad) and then runs on a GPU of its own, so the
# three run at the same time when GPUs are free.  A report job per cap is held
# on all four arrays; it first joins the stage logs of every task into its
# master.log (scripts/ss2p2i_finish.sh).  One last job, held on every report,
# writes ALL_REPORTS.txt with the cross-cap Fano table first.
#
#   ssh peacock
#   bash /SAN/medic/TFOW/reviewer_data/code/physics_mimic_fast/scripts/run_physics_mimic_zmax.sh
#
#   ZMAXES="14"            one cap only
#   TASKS=8                one training seed only (7, 8, 9 = seeds 1, 2, 3)
#   STAGES="sf selfread"   only these stages, on the checkpoints that exist (each
#                          stage removes its own outputs; without "train" nothing waits)
#   OVERWRITE=1            needed when "train" is among the stages and the cap already
#                          has task folders: the train stage deletes a task folder
#   DRYRUN=1               print the qsub lines, submit nothing
#
# Speed settings (2026-11-28), all three on by default here:
#   STREAM_LANES=32   the test day is scored as 32 contiguous segments side by
#                     side, each started from the state carried to it; metrics
#                     as with one lane, fewer sequential steps.  0 = one lane.
#   ROLLOUT_BATCH=1   the 3 rollout seeds are drawn in one batch after the
#                     calibration (same warm starts, one generator): the same
#                     distribution as three runs, different draws.  0 = three runs.
#   one job per stage, as described above.
#
# Data: 7 consecutive days of events_book/cbse_btcusdt_45d_book, starting at
# FIRST_DAY, linked into a set of their own (the loader takes the first N
# files of a folder).  Whole-day split 5 / 1 / 1.  The default window, 8 to 14
# October 2026, was chosen because its validation day (13 Oct, 5.61 M
# arrivals) and test day (14 Oct, 5.37 M) have nearly the same event count:
# the rate is calibrated on the validation day and compared on the test day.
# The day caches of the 45-day set are reused (they are keyed by file name).
#
# Differences from the 45-day run (run_ss2p2i_book.sh), besides cap, memories
# and data: the calibration brackets its target in steps of 1.25 in kappa
# (was 4), which changes the probes that are run and not the acceptance rule;
# and a checkpoint whose calibration fails gets its diagnostic rollout at the
# probed kappa closest to the target (sf_bestk_r1), not at kappa = 1.
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/physics_mimic_fast}"
COIN="${COIN:-btc}"
ZMAXES="${ZMAXES:-6 10 14}"
TASKS="${TASKS:-7-9}"
STAGES="${STAGES:-train genuine sf selfread}"
STREAM_LANES="${STREAM_LANES:-32}"
ROLLOUT_BATCH="${ROLLOUT_BATCH:-1}"
MEMORIES="${MEMORIES:-0.0002+2+200}"          # seconds; '+' because qsub -v splits on commas
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
SPLIT_DAYS="${SPLIT_DAYS:-5+1+1}"
CAL_STEP="${CAL_STEP:-1.25}"
SRC="${SRC:-/SAN/medic/TFOW/data/events_book/cbse_${COIN}usdt_45d_book}"
DATA="${DATA:-/SAN/medic/TFOW/data/events_book/cbse_${COIN}usdt_${NDAYS}d_book_${FIRST_DAY//-/}}"
# The first submission of this sweep (2026-11-27, one job per task, old code
# snapshot physics_mimic_zmax) wrote to experiments/physics_mimic_zmax_btc7d
# and was stopped on 2026-11-28 with 8 of 9 tasks trained; that folder is kept.
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/physics_mimic_zmax_fast}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/physics_mimic_zmax_${COIN}${NDAYS}d_fast}"
MEM_TXT="$(echo "$MEMORIES" | tr '+' ' ') s"
STAMP="$(date -u +%Y%m%d%H%M%S)"
[ -d "$SRC" ] || { echo "missing event set $SRC"; exit 1; }
[ -f "$REPO/scripts/ss2p2i_book.sh" ] || { echo "missing code snapshot $REPO"; exit 1; }
[ -f "$REPO/scripts/ss2p2i_finish.sh" ] || { echo "code snapshot $REPO has no ss2p2i_finish.sh (stage jobs need it)"; exit 1; }
for s in $STAGES; do
  case "$s" in train|genuine|sf|selfread) ;; *) echo "bad stage '$s' in STAGES (train genuine sf selfread)"; exit 1 ;; esac
done
HAS_TRAIN=0; case " $STAGES " in *" train "*) HAS_TRAIN=1 ;; esac
# The train stage deletes its task folder.  Refuse to do that to a cap that
# already has task folders unless the caller says so.
if [ "$HAS_TRAIN" = "1" ] && [ "${OVERWRITE:-0}" != "1" ] && [ "${DRYRUN:-0}" != "1" ]; then
  for Z in $ZMAXES; do
    if ls -d "$EXP/z$Z"/*-s[0-9]* > /dev/null 2>&1; then
      echo "$EXP/z$Z already holds task folders; the train stage would delete them."
      echo "Use another EXP, or STAGES without train, or OVERWRITE=1."
      exit 1
    fi
  done
fi
mkdir -p "$LOGS" "$EXP"

# ---- the 7-day set: links to NDAYS consecutive files of the 45-day set ------
mapfile -t ALLF < <(ls "$SRC"/*.jsonl.gz | sort)
START=-1
for i in "${!ALLF[@]}"; do case "${ALLF[$i]}" in *"_${FIRST_DAY}.jsonl.gz") START=$i ;; esac; done
[ "$START" -ge 0 ] || { echo "no file for $FIRST_DAY in $SRC"; exit 1; }
[ $((START + NDAYS)) -le "${#ALLF[@]}" ] || { echo "fewer than $NDAYS files from $FIRST_DAY"; exit 1; }
mkdir -p "$DATA"
# Links and BUILD_INFO are written only where they differ, so a second
# submission does not touch a folder that running jobs are reading.
for f in "${ALLF[@]:$START:$NDAYS}"; do
  l="$DATA/$(basename "$f")"
  [ "$(readlink "$l" 2>/dev/null || true)" = "$f" ] || ln -sfn "$f" "$l"
done
NLINK=$(ls "$DATA"/*.jsonl.gz | wc -l)
[ "$NLINK" -eq "$NDAYS" ] || { echo "$DATA holds $NLINK files, expected $NDAYS (remove the folder and rerun)"; exit 1; }
INFO="$(cat "$SRC/BUILD_INFO" 2>/dev/null || true; echo "subset=${NDAYS} days from ${FIRST_DAY} of $(basename "$SRC") (symbolic links)")"
[ "$(cat "$DATA/BUILD_INFO" 2>/dev/null || true)" = "$INFO" ] || echo "$INFO" > "$DATA/BUILD_INFO"
echo "data: $DATA"; ls "$DATA" | grep jsonl | sed 's/^/  /'

cd "$LOGS"
submit(){ if [ "${DRYRUN:-0}" = "1" ]; then echo "DRYRUN qsub $*" >&2; echo 0; else qsub -terse "$@" | head -1 | cut -d. -f1; fi; }

REPORTS=""
for Z in $ZMAXES; do
  ROOT="$EXP/z$Z"
  VARS="REPO=$REPO,COIN=$COIN,ROOT=$ROOT,DATA=$DATA,CACHE=$SRC/.day_cache,MAXFILES=$NDAYS,SPLIT_DAYS=$SPLIT_DAYS,ZMAX=$Z,MEMORIES=$MEMORIES,CAL_STEP=$CAL_STEP,BESTK=1,STREAM_LANES=$STREAM_LANES,ROLLOUT_BATCH=$ROLLOUT_BATCH,RUN_TESTS=1"
  # one array per stage; task i of a later stage waits for task i of the train array
  TID=""; IDS=""; LINE=""
  if [ "$HAS_TRAIN" = "1" ]; then
    TID=$(submit -N "pm_z${Z}_${COIN}_train" -t "$TASKS" -v "$VARS,STAGE=train" "$REPO/scripts/ss2p2i_book.sh")
    IDS="$TID"; LINE="train=$TID"
  fi
  for s in $STAGES; do
    [ "$s" = train ] && continue
    HOLD=""; [ -n "$TID" ] && HOLD="-hold_jid_ad $TID"
    SID=$(submit -N "pm_z${Z}_${COIN}_$s" -t "$TASKS" $HOLD -v "$VARS,STAGE=$s" "$REPO/scripts/ss2p2i_book.sh")
    IDS="${IDS:+$IDS,}$SID"; LINE="${LINE:+$LINE }$s=$SID"
  done
  RSH="$LOGS/_report_z${Z}.$STAMP.sh"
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
export EXPECT_MODELS="intf-full"
bash scripts/ss2p2i_finish.sh "$ROOT"/*-s[0-9]*      # stage logs -> master.log with the DONE line
{ echo "physics_mimic   $COIN   z_max $Z, memories $MEM_TXT, book-rule events, $NDAYS days from $FIRST_DAY (split ${SPLIT_DAYS//+/ / })"
  echo "task status:"; grep -h "^DONE" "$ROOT"/*/master.log 2>/dev/null | sed 's/^/  /'
  echo; } > "$ROOT/REPORT.txt"
python3 scripts/final_report.py "$ROOT" --seeds 1,2,3 --rollout-seeds 1,2,3 >> "$ROOT/REPORT.txt" 2>&1
python3 scripts/ss2p2i_summary.py "$ROOT" > "$ROOT/CHANNEL_SUMMARY.txt" 2>&1
cat "$ROOT/REPORT.txt" "$ROOT/CHANNEL_SUMMARY.txt"
exit 0
EOS
  RID=$(submit -N "pm_report_z$Z" -hold_jid "$IDS" "$RSH")
  REPORTS="${REPORTS:+$REPORTS,}$RID"
  echo "z_max $Z: $LINE (tasks $TASKS) -> report $RID   results $ROOT"
  [ "${DRYRUN:-0}" = "1" ] || echo "$(date -u '+%Y-%m-%d %H:%M UTC') coin=$COIN z_max=$Z $LINE report=$RID tasks=$TASKS memories=$MEMORIES data=$DATA stream_lanes=$STREAM_LANES rollout_batch=$ROLLOUT_BATCH repo=$REPO" >> "$EXP/SUBMITTED.txt"
done

ASH="$LOGS/_report_all.$STAMP.sh"
cat > "$ASH" <<EOS
#!/usr/bin/env bash
#\$ -S /bin/bash
#\$ -cwd
#\$ -j y
#\$ -l h_rt=0:20:00
#\$ -l tmem=4G
#\$ -l h_vmem=4G
#\$ -l h=!hoots*
cd "$REPO"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "\$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
{ echo "physics_mimic cap sweep: $COIN, book-rule events, $NDAYS days from $FIRST_DAY, memories $MEM_TXT"
  echo "written \$(date)"
  echo
  python3 scripts/physics_mimic_zmax_table.py "$EXP" 2>&1
  for d in "$EXP"/z*/; do
    z=\$(basename "\$d")
    echo; echo "################################################################ \$z"
    cat "\$d/REPORT.txt" 2>/dev/null || echo "no REPORT.txt for \$z"
    echo; cat "\$d/CHANNEL_SUMMARY.txt" 2>/dev/null || echo "no CHANNEL_SUMMARY.txt for \$z"
  done
  echo; n_ok=\$(grep -h "^DONE" "$EXP"/z*/*/master.log 2>/dev/null | grep -c "STATUS=0")
  n_all=\$(ls -d "$EXP"/z*/*-s[0-9]* 2>/dev/null | wc -l)
  echo "TASKS_OK \$n_ok of \$n_all"
} > "$EXP/ALL_REPORTS.txt" 2>&1
tail -1 "$EXP/ALL_REPORTS.txt"
EOS
ALL=$(submit -N pm_report_all -hold_jid "$REPORTS" "$ASH")
[ "${DRYRUN:-0}" = "1" ] || echo "$(date -u '+%Y-%m-%d %H:%M UTC') all-caps report=$ALL (held on $REPORTS)" >> "$EXP/SUBMITTED.txt"
echo "all-caps report job: $ALL (held on $REPORTS)"
echo
echo "watch:    qstat -u \$USER"
echo "progress: tail -n 2 $EXP/z*/*/stage_*.log     (master.log is written by the report job)"
echo "results:  cat $EXP/ALL_REPORTS.txt     (per cap: $EXP/z<cap>/REPORT.txt and CHANNEL_SUMMARY.txt)"
echo "table:    python3 $REPO/scripts/physics_mimic_zmax_table.py $EXP     (any time; reads what exists)"
