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
# Added 2026-12-03.  M2_REFERENCE=1: reference amplitude in the type rates (M3h).
M2_REFERENCE="${M2_REFERENCE:-0}"
# M2_BACKACTION (read only with M2_REFERENCE=1): 1 (default) = the state after a click of
# homodyne counting (M6h) before the jump; 0 = the jump only (--mimic2-no-backaction).
M2_BACKACTION="${M2_BACKACTION:-1}"
# MODEL (added 2026-12-03): mimic2 (default; tasks 10-12 of ss2p2i_book.sh) or mimic3
# (tasks 13-15), the user's name for the mimic2 decoder with centred jumps (M6c), the
# reference amplitude (M3h) and the click of homodyne counting (M6h); the three options
# above are then 1 whatever was passed.  Task folders are <MODEL>-s<seed>.
# COMPARE: for a root of mimic2 / mimic3 task folders per coin, its rows are printed in
# the tables of this run (scripts/mimic2_report.py), and its standard tables below them.
# EXTRA_VARS: more job variables for ss2p2i_book.sh, "A=1,B=2" (a short test run:
# EPOCHS, ROLLOUT_DURATION, BURN).
# MODEL=mimic4 (added 2026-12-05; tasks 16-18): one emitter and one detector per event type
# (volume_set_mtpp/models/mimic4_decoder.py).  The M2_* options and the field trace do not
# apply to it; M4_MEMORY_RANGE is the range an emitter's memory is learned in ('+' between
# the two values).  COMPARE may then name several roots, separated by spaces.
MODEL="${MODEL:-mimic2}"
M4_MEMORY_RANGE="${M4_MEMORY_RANGE:-1e-6+100}"
# M4_MEMORY_START: the memory every emitter of mimic4 starts from, seconds; 0 = the mean time
# between two arrivals of its type on the training days.
M4_MEMORY_START="${M4_MEMORY_START:-0}"
case "$MODEL" in
  mimic2) TASKS="${TASKS:-10-12}"; TMIN=10; TMAX=12 ;;
  mimic3) TASKS="${TASKS:-13-15}"; TMIN=13; TMAX=15; M2_BG_CENTRE=1; M2_REFERENCE=1; M2_BACKACTION=1 ;;
  mimic4) TASKS="${TASKS:-16-18}"; TMIN=16; TMAX=18 ;;
  # mimic5 (added 2026-12-11; tasks 19-21): mimic3 with the sorter tied to the two sides of the
  # book (S1-S4 of mimic2_decoder.py): every mode even or odd under the exchange of bid and ask,
  # an even and an odd mode per memory of M2_MEMORIES, one reference amplitude per bid / ask pair.
  mimic5) TASKS="${TASKS:-19-21}"; TMIN=19; TMAX=21; M2_BG_CENTRE=1; M2_REFERENCE=1; M2_BACKACTION=1 ;;
  # mimic6 (added 2026-12-14; tasks 22-24): colour = type (volume_set_mtpp/models/mimic6_decoder.py):
  # one light of 68 colours behind a prism, a reference amplitude per colour, every colour with
  # the memories M6_MEMORIES ('+' between the values), one gain.  M6_CLICK=0 switches the state
  # after a click off.  The M2_* and M4_* options and the field trace do not apply to it.
  mimic6) TASKS="${TASKS:-22-24}"; TMIN=22; TMAX=24 ;;
  # mimic6_exact (added 2026-12-16; tasks 25-27): mimic6 as a whole number of emitters that each
  # keep their own state (volume_set_mtpp/models/mimic6_exact_decoder.py); an arrival is the
  # click of one emitter, the kick goes to all.  It reads M6_MEMORIES; M6X_EMITTERS is the
  # number of emitters (0 = the starting gain of mimic6 for the coin, rounded).
  mimic6_exact) TASKS="${TASKS:-25-27}"; TMIN=25; TMAX=27 ;;
  # mimic6_v4 (added 2026-12-17; tasks 28-30): mimic6_exact with the kick as a drive pulse on
  # every emitter (a rotation) and M6V4_PATHS paths of clicked emitters in the streaming
  # evaluator (volume_set_mtpp/models/mimic6_v4_decoder.py).  It reads M6_MEMORIES,
  # M6X_EMITTERS and M6X_STATE_GB as mimic6_exact does.  Since the rewrite of 2026-12-17 the
  # number of emitters is LEARNED (the gain s of mimic6 is a parameter; round(s) emitters are
  # stored, each with the weight s / round(s)); M6X_EMITTERS is where the gain starts and
  # M6V4_GAIN_CAP the largest stored count as a multiple of the starting count.
  mimic6_v4) TASKS="${TASKS:-28-30}"; TMIN=28; TMAX=30 ;;
  *) echo "bad MODEL '$MODEL' (mimic2 | mimic3 | mimic4 | mimic5 | mimic6 | mimic6_exact | mimic6_v4)"; exit 1 ;;
esac
M6X_EMITTERS="${M6X_EMITTERS:-0}"
M6X_STATE_GB="${M6X_STATE_GB:-6}"
M6V4_PATHS="${M6V4_PATHS:-8}"
M6V4_GAIN_CAP="${M6V4_GAIN_CAP:-4}"
M6_MEMORIES="${M6_MEMORIES:-1e-6+1e-5+1e-4+1e-3+1e-2+1e-1+1+10+100}"
M6_CLICK="${M6_CLICK:-1}"
SORTER_TXT=""; SORTER_ALL=""
if [ "$MODEL" = mimic5 ]; then
  SORTER_TXT="
$MODEL   COIN_HERE   sorter: SIDES (S1-S4): every mode even or odd under bid <-> ask, an even and an odd mode per memory (channel and background), one reference amplitude per bid / ask pair"
  SORTER_ALL="
sorter: SIDES (S1-S4 of mimic2_decoder.py): one light and 68 detectors as in mimic3; the frame Q is tied to the 34 bid / ask pairs of the vocabulary, Q[(b,k),j] = q_kj / sqrt(2), Q[(a,k),j] = sigma_j q_kj / sqrt(2), sigma_j = +1 (even mode) or -1 (odd mode); every memory carries an even and an odd mode in the channel and in the background (twice the modes of mimic3); beta_(b,k) = beta_(a,k)"
fi
T0="${TASKS%-*}"; T1="${TASKS#*-}"
{ [ "$T0" -ge "$TMIN" ] && [ "$T1" -le "$TMAX" ] && [ "$T0" -le "$T1" ]; } 2>/dev/null \
  || { echo "TASKS=$TASKS are not tasks of $MODEL ($TMIN-$TMAX)"; exit 1; }
EXTRA_VARS="${EXTRA_VARS:-}"
FIELD_TRACE="${FIELD_TRACE:-0}"
[ "$MODEL" = mimic4 ] && FIELD_TRACE=0          # the field trace reads the modes of the mimic2 decoder
[ "$MODEL" = mimic6 ] && FIELD_TRACE=0
[ "$MODEL" = mimic6_exact ] && FIELD_TRACE=0
[ "$MODEL" = mimic6_v4 ] && FIELD_TRACE=0
COMPARE="${COMPARE:-}"
JOBNAME="${JOBNAME:-$MODEL}"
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
if [ "$MODEL" = mimic4 ]; then
  for f in volume_set_mtpp/models/mimic4_decoder.py tests/test_mimic4.py; do
    [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
  done
fi
if [ "$MODEL" = mimic6 ]; then
  for f in volume_set_mtpp/models/mimic6_decoder.py tests/test_mimic6.py; do
    [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
  done
fi
if [ "$MODEL" = mimic6_exact ]; then
  for f in volume_set_mtpp/models/mimic6_decoder.py volume_set_mtpp/models/mimic6_exact_decoder.py \
           tests/test_mimic6.py tests/test_mimic6_exact.py; do
    [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
  done
fi
if [ "$MODEL" = mimic6_v4 ]; then
  for f in volume_set_mtpp/models/mimic6_decoder.py volume_set_mtpp/models/mimic6_exact_decoder.py \
           volume_set_mtpp/models/mimic6_v4_decoder.py tests/test_mimic6.py tests/test_mimic6_exact.py \
           tests/test_mimic6_v4.py; do
    [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
  done
fi
for s in $STAGES; do
  case "$s" in train|genuine|sf) ;; *) echo "bad stage '$s' in STAGES (train genuine sf)"; exit 1 ;; esac
done
case "$CLOSED_SAMPLER" in thinning|inversion) ;; *) echo "bad CLOSED_SAMPLER '$CLOSED_SAMPLER' (thinning | inversion)"; exit 1 ;; esac
HAS_TRAIN=0; case " $STAGES " in *" train "*) HAS_TRAIN=1 ;; esac
for COIN in $COINS; do
  [ -d "/SAN/medic/TFOW/data/events_book/cbse_${COIN}usdt_45d_book" ] || { echo "missing event set for $COIN"; exit 1; }
  if [ "$HAS_TRAIN" = "1" ] && [ "${OVERWRITE:-0}" != "1" ] && [ "${DRYRUN:-0}" != "1" ]; then
    if ls -d "$EXP/$COIN"/"$MODEL"-s[0-9]* > /dev/null 2>&1; then
      echo "$EXP/$COIN already holds task folders; the train stage would delete them."
      echo "Use another EXP, or STAGES without train, or OVERWRITE=1."
      exit 1
    fi
  fi
done
mkdir -p "$LOGS" "$EXP"
cd "$LOGS"
submit(){ if [ "${DRYRUN:-0}" = "1" ]; then echo "DRYRUN qsub $*" >&2; echo 0; else qsub -terse "$@" | head -1 | cut -d. -f1; fi; }
# GPU_TYPE: the card models the stage jobs may run on, e.g. "(a6000|rtx4090)" (the form of
# qsub -l gpu_type=); empty = what ss2p2i_book.sh asks for.  H_RT: their run-time limit,
# e.g. 96:00:00; empty = the 48 h of ss2p2i_book.sh.  Options on the command line replace
# the ones in the job script.
GPU_TYPE="${GPU_TYPE:-}"; H_RT="${H_RT:-}"
QX=()
[ -n "$GPU_TYPE" ] && QX+=(-l "gpu_type=$GPU_TYPE")
[ -n "$H_RT" ] && QX+=(-l "h_rt=$H_RT")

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

  VARS="REPO=$REPO,COIN=$COIN,ROOT=$ROOT,DATA=$DATA,CACHE=$SRC/.day_cache,MAXFILES=$NDAYS,SPLIT_DAYS=$SPLIT_DAYS,M2_MEMORIES=$M2_MEMORIES,CAL_STEP=$CAL_STEP,BESTK=1,STREAM_LANES=$STREAM_LANES,ROLLOUT_BATCH=$ROLLOUT_BATCH,RUN_TESTS=1,CLOSED_SAMPLER=$CLOSED_SAMPLER,M2_BG_CENTRE=$M2_BG_CENTRE,M2_REFERENCE=$M2_REFERENCE,M2_BACKACTION=$M2_BACKACTION,FIELD_TRACE=$FIELD_TRACE,M4_MEMORY_RANGE=$M4_MEMORY_RANGE,M4_MEMORY_START=$M4_MEMORY_START,M6_MEMORIES=$M6_MEMORIES,M6_CLICK=$M6_CLICK,M6X_EMITTERS=$M6X_EMITTERS,M6X_STATE_GB=$M6X_STATE_GB,M6V4_PATHS=$M6V4_PATHS,M6V4_GAIN_CAP=$M6V4_GAIN_CAP${EXTRA_VARS:+,$EXTRA_VARS}"
  CMP=""                                        # the comparison roots that hold this coin
  for c in $COMPARE; do [ -d "$c/$COIN" ] && CMP="${CMP:+$CMP }$c/$COIN"; done
  # COMPARE_LATE: roots of runs still in progress; a coin's folder is read when the report is
  # written, whether or not it exists now
  for c in ${COMPARE_LATE:-}; do CMP="${CMP:+$CMP }$c/$COIN"; done
  if [ "$MODEL" = mimic6_v4 ]; then
    HDR="$MODEL   $COIN   mimic6 with the rules of the whole system and a LEARNED number of emitters: the gain s is a parameter (it starts at $( [ "$M6X_EMITTERS" = 0 ] && echo "the starting gain of mimic6 for this coin, rounded" || echo "$M6X_EMITTERS" )); N = round(s) emitters are stored (at most $M6V4_GAIN_CAP times the starting count), each with its own state (a ground level and 68 colours x the memories) and the weight w = s / N, which is within 1 / (2 N) of 1 (mimic6_v4_decoder.py)
$MODEL   $COIN   type rates: V1, w times the sum over the stored emitters of r_c(i) = [(A_c(i) + beta_c g_i)^2 + beta_c^2 E_i] / (g_i^2 + E_i); the compensator carries the same weight
$MODEL   $COIN   state after an arrival: V4, the click (L_e + beta_e) on ONE emitter, drawn with its rate of the arriving type (the record does not name it); then V5, the centred kick C7 as a DRIVE PULSE on every emitter: the rotation by arctan |k|_S between the ground level and the direction k (mimic6_exact adds g_i k and rescales, which no controller can do with certainty)
$MODEL   $COIN   scores: training follows one drawn path of clicked emitters; the prediction metrics follow $M6V4_PATHS paths side by side (a particle filter, resampled every chunk) and are those of the mixture over the paths
$MODEL   $COIN   memories of every colour: $(echo "$M6_MEMORIES" | tr '+' ' ') s; sampler: Ogata thinning under a bound over a window ahead; kappa = the gain of a rollout over the trained gain (round(kappa N) stored emitters with the weight kappa s / round(kappa N)); book-rule events, $NDAYS days from $FIRST_DAY (split ${SPLIT_DAYS//+/ / })"
  elif [ "$MODEL" = mimic6_exact ]; then
    HDR="$MODEL   $COIN   mimic6 as an ensemble: $( [ "$M6X_EMITTERS" = 0 ] && echo "as many emitters as the starting gain of mimic6 for this coin, rounded" || echo "$M6X_EMITTERS emitters" ), each with its own state (a ground level and 68 colours x the memories), no gain learned (mimic6_exact_decoder.py)
$MODEL   $COIN   type rates: X1, the sum over the emitters of C2 without the gain, r_c(i) = [(A_c(i) + beta_c g_i)^2 + beta_c^2 E_i] / (g_i^2 + E_i)
$MODEL   $COIN   state after an arrival: X4, the click (L_e + beta_e) on ONE emitter, drawn with its rate of the arriving type (the record does not name it; the scores are those of one drawn path of clicked emitters); then X5, the centred kicks C7 to every emitter
$MODEL   $COIN   memories of every colour: $(echo "$M6_MEMORIES" | tr '+' ' ') s; sampler: Ogata thinning under a bound over a window ahead; kappa = the number of emitters of a rollout over the trained number; book-rule events, $NDAYS days from $FIRST_DAY (split ${SPLIT_DAYS//+/ / })"
  elif [ "$MODEL" = mimic6 ]; then
    HDR="$MODEL   $COIN   colour = type: one light of 68 colours behind a prism, one detector and one reference amplitude per colour, one gain (mimic6_decoder.py)
$MODEL   $COIN   type rates: C2, rate_c = s [(A_c + beta_c g)^2 + beta_c^2 E] / (g^2 + E), A_c the light of colour c alone
$MODEL   $COIN   state after an arrival: $( [ "$M6_CLICK" = 1 ] && echo "C6, the click of detector e (g <- g + A_e / beta_e: every colour divided by the same number), then the centred kicks C7" || echo "the centred kicks C7 only (click switched off)" )
$MODEL   $COIN   memories of every colour: $(echo "$M6_MEMORIES" | tr '+' ' ') s (one output per colour drains them all); sampler: Ogata thinning under a bound over a window ahead; kappa = a factor of the rates; book-rule events, $NDAYS days from $FIRST_DAY (split ${SPLIT_DAYS//+/ / })"
  elif [ "$MODEL" = mimic4 ]; then
    HDR="$MODEL   $COIN   emitters: one per event type, one mode and one detector each, no gain (mimic4_decoder.py)
$MODEL   $COIN   type rates: N1, homodyne counting with a single detector per emitter, reference amplitude beta_e
$MODEL   $COIN   state after an arrival: N5, the click on the emitter of the type that arrived, alone; then the centred kicks N6
$MODEL   $COIN   memories: one per emitter, learned inside $(echo "$M4_MEMORY_RANGE" | tr '+' ' ') s, starting from $( [ "$M4_MEMORY_START" = 0 ] && echo "the mean time between two arrivals of the type" || echo "$M4_MEMORY_START s for every emitter" ); sampler: Ogata thinning under the bound of the emitters; kappa = clock of the emitters; book-rule events, $NDAYS days from $FIRST_DAY (split ${SPLIT_DAYS//+/ / })"
  else
    HDR="$MODEL   $COIN   background kicks: $( [ "$M2_BG_CENTRE" = 1 ] && echo "CENTRED (M6c)" || echo "as built (M6)" )
$MODEL   $COIN   type rates: $( [ "$M2_REFERENCE" = 1 ] && echo "M3h, reference amplitude (dark counts beta_e^2)" || echo "M3, dark counts d_e" )
$MODEL   $COIN   state after an arrival: $( [ "$M2_REFERENCE" = 1 ] && [ "$M2_BACKACTION" = 1 ] && echo "M6h, click (L_e + beta_e) Psi, then the jump" || echo "the jump only" )
$MODEL   $COIN   memories $MEM_TXT (channel and background), sampler $CLOSED_SAMPLER, book-rule events, $NDAYS days from $FIRST_DAY (split ${SPLIT_DAYS//+/ / })${SORTER_TXT//COIN_HERE/$COIN}"
  fi
  TID=""; IDS=""; LINE=""
  if [ "$HAS_TRAIN" = "1" ]; then
    TID=$(submit -N "${JOBNAME}_${COIN}_train" -t "$TASKS" ${QX[@]+"${QX[@]}"} -v "$VARS,STAGE=train" "$REPO/scripts/ss2p2i_book.sh")
    IDS="$TID"; LINE="train=$TID"
  fi
  for s in $STAGES; do
    [ "$s" = train ] && continue
    HOLD=""; [ -n "$TID" ] && HOLD="-hold_jid_ad $TID"
    SID=$(submit -N "${JOBNAME}_${COIN}_$s" -t "$TASKS" $HOLD ${QX[@]+"${QX[@]}"} -v "$VARS,STAGE=$s" "$REPO/scripts/ss2p2i_book.sh")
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
export EXPECT_MODELS="$MODEL"
STAGES="train genuine sf" bash scripts/ss2p2i_finish.sh "$ROOT"/$MODEL-s[0-9]*      # stage logs -> master.log with the DONE line
{ cat <<'HDR_END'
$HDR
HDR_END
  echo "written \$(date)"
  echo "task status:"; grep -h "^DONE" "$ROOT"/$MODEL-s*/master.log 2>/dev/null | sed 's/^/  /'
  echo
  python3 scripts/mimic2_report.py "$ROOT" $BASELINE $CMP 2>&1
  echo
  echo "---------------- standard tables ($MODEL only)"
  python3 scripts/final_report.py "$ROOT" --seeds 1,2,3 --rollout-seeds 1,2,3 2>&1
  # the comparison runs: their rows are in the tables above; here their standard
  # tables and the summary lines of their field traces
  for cr in $CMP; do
    for m in \$(ls -d "\$cr"/mimic[0-9]*-s[0-9]* 2>/dev/null | sed 's/.*\///; s/-s[0-9]*\$//' | sort -u); do
      echo; echo "---------------- for comparison: standard tables of \$m in \$cr"
      EXPECT_MODELS="\$m" python3 scripts/final_report.py "\$cr" --seeds 1,2,3 --rollout-seeds 1,2,3 2>&1
    done
    echo; echo "---------------- for comparison: field traces in \$cr (summary lines; the files hold the rest)"
    for f in "\$cr"/mimic[0-9]*-s*/field_trace.txt; do
      [ -s "\$f" ] && { echo "\$f"; grep -E "^(CENTRING|CLICK)" "\$f" | cut -c1-400 | sed 's/^/  /'; }
    done
  done
  for f in "$ROOT"/$MODEL-s*/field_trace.txt; do
    [ -s "\$f" ] && { echo; echo "---------------- field trace: \$f"; cat "\$f"; }
  done
} > "$ROOT/REPORT.txt" 2>&1
cat "$ROOT/REPORT.txt"
exit 0
EOS
  RID=$(submit -N "${JOBNAME}_report_$COIN" -hold_jid "$IDS${HOLD_EXTRA:+,$HOLD_EXTRA}" "$RSH")    # HOLD_EXTRA: other job ids the report waits for
  REPORTS="${REPORTS:+$REPORTS,}$RID"
  echo "$COIN: $LINE (tasks $TASKS) -> report $RID   results $ROOT"
  [ "${DRYRUN:-0}" = "1" ] || echo "$(date -u '+%Y-%m-%d %H:%M UTC') model=$MODEL coin=$COIN $LINE report=$RID tasks=$TASKS extra_vars=${EXTRA_VARS:-none} compare=${CMP:-none} m4_memory_range=$M4_MEMORY_RANGE m4_memory_start=$M4_MEMORY_START memories=$M2_MEMORIES sampler=$CLOSED_SAMPLER m6x_emitters=$M6X_EMITTERS m6v4_paths=$M6V4_PATHS m6v4_gain_cap=$M6V4_GAIN_CAP gpu_type=${GPU_TYPE:-script} h_rt=${H_RT:-script} data=$DATA stream_lanes=$STREAM_LANES rollout_batch=$ROLLOUT_BATCH bg_centre=$M2_BG_CENTRE reference=$M2_REFERENCE backaction=$M2_BACKACTION field_trace=$FIELD_TRACE repo=$REPO baseline=${BASELINE:-none}" >> "$EXP/SUBMITTED.txt"
done

if [ "$MODEL" = mimic6_v4 ]; then
  ALLHDR="$MODEL: mimic6 with the rules of the whole system, the kick included, and a LEARNED number of emitters.  The gain s is a parameter (it starts at $( [ "$M6X_EMITTERS" = 0 ] && echo "the starting gain of mimic6 for the coin, rounded" || echo "$M6X_EMITTERS" )); N = round(s) emitters are stored (at most $M6V4_GAIN_CAP times the starting count), each with its own state (a ground level and 68 colours x the memories $(echo "$M6_MEMORIES" | tr '+' ' ') s) and the weight w = s / N; one detector per colour collects the light of every emitter, each emitter in a mode of its own, so a click names the colour and not the emitter; rollouts by Ogata thinning under a bound over a window ahead; book-rule events, $NDAYS days from $FIRST_DAY
number of emitters: V0: N follows s before every training window and at every change between training and evaluation, so |w - 1| <= 1 / (2 N) unless N is at its cap; the gradient in log s is the compensator minus the arrivals counted; with w = 1 the rules below are those of N independent emitters, with N = 1 those of mimic6 at gain s
type rates: V1: rate_c = w sum_i [(A_c(i) + beta_c g_i)^2 + beta_c^2 E_i] / (g_i^2 + E_i)
between arrivals: V2, V3: every emitter follows C4; the compensator is w times the sum over the emitters of C5
state after an arrival: V4: the click (g_j, psi_j) <- (A_e(j) + beta_e g_j, beta_e psi_j) on ONE emitter j, drawn with probability r_e(j) / rate_e; then V5: a drive pulse on every emitter, the rotation by theta = arctan |k|_S in the plane of the ground level and the direction k: a_i = sum_c k_c^T S psi_i,c, g_i <- rho (g_i - a_i), psi_i <- psi_i + k (rho g_i - sigma a_i), rho = 1 / sqrt(1 + |k|_S^2), sigma = rho^2 / (1 + rho), k the centred kick of C7
scores: training follows one drawn path of clicked emitters (log w = sum log rate_e(t-) - compensators); the prediction metrics are those of the mixture over $M6V4_PATHS paths followed side by side and resampled every chunk (a particle filter), with the spread over the paths reported
kappa: a rollout has the gain kappa s: round(kappa N) stored emitters with the weight kappa s / round(kappa N); 1 in training, calibrated on the validation day for the rollouts"
elif [ "$MODEL" = mimic6_exact ]; then
  ALLHDR="$MODEL: mimic6 as an ensemble.  $( [ "$M6X_EMITTERS" = 0 ] && echo "As many emitters as the starting gain of mimic6 for the coin, rounded" || echo "$M6X_EMITTERS emitters" ), each with its own state (a ground level and 68 colours x the memories $(echo "$M6_MEMORIES" | tr '+' ' ') s), every one read by its own 68 detectors, the clicks pooled into one record; no gain is learned; rollouts by Ogata thinning under a bound over a window ahead; book-rule events, $NDAYS days from $FIRST_DAY
type rates: X1: rate_c = sum_i [(A_c(i) + beta_c g_i)^2 + beta_c^2 E_i] / (g_i^2 + E_i)  (C2 of mimic6 for every emitter, no factor s)
between arrivals: X2, X3: every emitter follows C4; the compensator is the sum over the emitters of C5
state after an arrival: X4: the click (g_j, psi_j) <- (A_e(j) + beta_e g_j, beta_e psi_j) on ONE emitter j, the other emitters keep their state; the record does not name j, which is drawn with probability r_e(j) / rate_e; then X5: the centred kicks C7 to every emitter, psi_i <- psi_i + g_i k
scores: log w = sum log rate_e(t-) - compensators along one drawn path of clicked emitters; the mean of w over paths is the likelihood of the record, so log w is a draw of a lower bound of the log-likelihood
kappa: a rollout runs round(kappa x trained number) emitters; 1 in training, calibrated on the validation day for the rollouts"
elif [ "$MODEL" = mimic6 ]; then
  ALLHDR="$MODEL: colour = type.  One light of 68 colours behind a prism, one detector and one reference amplitude per colour, one gain; every colour has the memories $(echo "$M6_MEMORIES" | tr '+' ' ') s, drained by the colour's one output; rollouts by Ogata thinning under a bound over a window ahead; book-rule events, $NDAYS days from $FIRST_DAY
type rates: C2: rate_c = kappa s [(A_c + beta_c g)^2 + beta_c^2 E] / (g^2 + E), A_c = sum_m sqrt(gamma_m) psi_cm, E = sum_c psi_c^T S psi_c, S_mn = 2 sqrt(omega_m omega_n) / (omega_m + omega_n)
between arrivals: C4: psi_cm decays at omega_m, g <- 1 - sum_c beta_c sum_m (2 / sqrt(gamma_m)) (1 - exp(-omega_m u)) psi_cm (no reference can be balanced behind a prism)
state after an arrival: $( [ "$M6_CLICK" = 1 ] && echo "C6: the click of detector e, g <- g + A_e / beta_e, i.e. every colour divided by 1 + A_e / beta_e; then the centred kicks C7, k = (a[e] - sum p a) + b(t) (c[e] - sum p c), tables [68, 68, memories]" || echo "the centred kicks C7 only (click switched off)" )
kappa: a factor of the rates (of the gain), as in mimic3; 1 in training, calibrated on the validation day for the rollouts"
elif [ "$MODEL" = mimic4 ]; then
  ALLHDR="$MODEL: one emitter and one detector per event type, one learned memory each inside $(echo "$M4_MEMORY_RANGE" | tr '+' ' ') s (start: $( [ "$M4_MEMORY_START" = 0 ] && echo "the mean time between two arrivals of the type" || echo "$M4_MEMORY_START s for every emitter" )), no gain; rollouts by Ogata thinning under the bound of the emitters; book-rule events, $NDAYS days from $FIRST_DAY
type rates: N1: rate_e = kappa [(sqrt(gamma_e) x_e + beta_e c_e)^2 + beta_e^2 x_e^2] / (c_e^2 + x_e^2), homodyne counting with a single detector per emitter
between arrivals: N3: x_e decays at kappa omega_e, c_e <- c_e - (2 beta_e / sqrt(gamma_e)) (1 - exp(-kappa omega_e u)) x_e
state after an arrival: N5: the click (c_e, x_e) <- (sqrt(gamma_e) x_e + beta_e c_e, beta_e x_e) on the emitter of the type that arrived, alone; then the centred kicks N6
kappa: the clock of the emitters (rates and decay both times kappa); 1 in training, calibrated on the validation day for the rollouts"
else
  ALLHDR="$MODEL: memories $MEM_TXT (channel and background), rollouts by $CLOSED_SAMPLER, book-rule events, $NDAYS days from $FIRST_DAY
background kicks: $( [ "$M2_BG_CENTRE" = 1 ] && echo "CENTRED (M6c): channel and background modes both jump by the jump minus its expected value" || echo "as built (M6, not centred)" )
type rates: $( [ "$M2_REFERENCE" = 1 ] && echo "M3h: reference amplitude beta_e inside the square, sum_e beta_e l_e = 0, dark counts beta_e^2" || echo "M3: squared amplitude plus dark counts d_e" )
state after an arrival: $( [ "$M2_REFERENCE" = 1 ] && [ "$M2_BACKACTION" = 1 ] && echo "M6h: the click Psi <- (L_e + beta_e) Psi, i.e. psi / (1 + l_e.psi / beta_e), then the jump" || echo "the jump only" )$SORTER_ALL"
fi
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
{ cat <<'HDR_END'
$ALLHDR
HDR_END
  [ -n "$COMPARE${COMPARE_LATE:-}" ] && echo "compared with: $COMPARE ${COMPARE_LATE:-} (rows in the tables of every coin)"
  echo "written \$(date)"
  for c in $COINS; do
    echo; echo "################################################################ \$c"
    cat "$EXP/\$c/REPORT.txt" 2>/dev/null || echo "no REPORT.txt for \$c"
  done
  echo; n_ok=\$(grep -h "^DONE" "$EXP"/*/$MODEL-s*/master.log 2>/dev/null | grep -c "STATUS=0")
  n_all=\$(ls -d "$EXP"/*/$MODEL-s[0-9]* 2>/dev/null | wc -l)
  echo "TASKS_OK \$n_ok of \$n_all"
} > "$EXP/ALL_REPORTS.txt" 2>&1
tail -1 "$EXP/ALL_REPORTS.txt"
EOS
ALL=$(submit -N "${JOBNAME}_report_all" -hold_jid "$REPORTS" "$ASH")
[ "${DRYRUN:-0}" = "1" ] || echo "$(date -u '+%Y-%m-%d %H:%M UTC') all-coins report=$ALL (held on $REPORTS)" >> "$EXP/SUBMITTED.txt"
echo "all-coins report job: $ALL (held on $REPORTS)"
echo
echo "watch:    qstat -u \$USER"
echo "progress: tail -n 2 $EXP/*/$MODEL-s*/stage_*.log     (master.log is written by the report jobs)"
echo "results:  cat $EXP/ALL_REPORTS.txt     (per coin: $EXP/<coin>/REPORT.txt)"
echo "table:    python3 $REPO/scripts/mimic2_report.py $EXP/<coin> [physics_mimic sweep folder]     (any time; reads what exists)"
