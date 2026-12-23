#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N ss2p2i_book
#$ -l h_rt=48:00:00
#$ -l tmem=48G
#$ -l gpu=true
#$ -l gpu_type=!(gtx1080|rtx2080)
#$ -l h=!hoots*
#$ -pe gpu 1
#$ -R y
#$ -t 1-9
set -o pipefail

# SS2P2 WITH AN INTERFERENCE CHANNEL on the BOOK-RULE event sets, Coinbase,
# 45 days (26 Sep - 9 Nov 2026), one coin per array (btc | eth | sol).
# Requested 2026-11-25: z_max = 6, channel memories 0.2 / 2 / 20 ms, the
# likelihood defaults of train.py for ss2p2i (per-gap quadrature, log lambda
# over every arrival).  Entry point: scripts/run_ss2p2i_book.sh.
#
# Three arms x 3 training seeds x 3 rollout seeds:
#   intf-base  SS2P2, no channel, same training as the other two arms
#   intf-twin  channel read as its self terms only (sum_r D_r)
#   intf-full  channel read as ||Z||^2 (self + cross terms), the method
# Task map: t 1-3 -> intf-base s1-3, t 4-6 -> intf-twin s1-3, t 7-9 -> intf-full s1-3.
#
# Differences from ss2p2i_cbse.sh (the 7-day, 62-type, z_max = 14 run):
#   - data: events_book/cbse_<coin>usdt_45d_book (constructor rules = book),
#     68-type vocabulary, whole-day split 31 / 7 / 7 days (compact day store)
#   - z_max = 6, memories 0.0002 / 0.002 / 0.02 s
#   - the two ss2p2i arms do NOT pass --compensator or --count-untyped: they
#     take train.py's defaults for ss2p2i, and the task stops before training
#     if those do not resolve to quadrature / every arrival (SETTINGS line).
#     The base arm is ss2p2, whose defaults are the endpoint rule and typed
#     arrivals only, so it is given the same two settings explicitly.
#   - streaming prediction metrics on a time grid that starts at 1e-5 s with
#     64 points (was 1e-4 s, 32 points): the old grid does not count the mass
#     before 0.1 ms, which is where a 0.2 ms channel acts.
# Everything else is as in ss2p2i_cbse.sh: backbone (2 layers, H = 64), AdamW
# lr 2e-3 / wd 1e-6, 64 lanes, windows of 1024 arrivals with truncated BPTT,
# 12 epochs, best-validation checkpoint, carried-state validation and test,
# exact thinning for rollouts and calibration probes, 16 warm windows, 900 s
# burn-in, val-split rate calibration with a 15% full-scale check, 32 x 600 s
# rollouts, and one self-read rollout for intf-full.
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/ss2p2i_book}"
COIN="${COIN:-eth}"
DATA="${DATA:-/SAN/medic/TFOW/data/events_book/cbse_${COIN}usdt_45d_book}"
MAXFILES="${MAXFILES:-45}"
SPLIT_DAYS="${SPLIT_DAYS:-31,7,7}"; SPLIT_DAYS="${SPLIT_DAYS//+/,}"     # qsub -v splits on commas: pass 31+7+7
SCHEMA="${SCHEMA:-68}"
CACHE="${CACHE:-$DATA/.day_cache}"
EPOCHS="${EPOCHS:-12}"
SEQ="${SEQ:-1024}"; STRIDE="${STRIDE:-$SEQ}"
BATCH="${BATCH:-64}"
ROOT="${ROOT:-/SAN/medic/TFOW/reviewer_data/experiments/ss2p2i_book_ms/$COIN}"
ROLLOUT_SEEDS="${ROLLOUT_SEEDS:-1 2 3}"
ROLLOUT_DURATION="${ROLLOUT_DURATION:-600}"
ROLLOUT_SEQS="${ROLLOUT_SEQS:-32}"
SF_BATCH="${SF_BATCH:-256}"
WARM="${WARM:-16}"
BURN="${BURN:-900}"
CAL_TOL="${CAL_TOL:-0.15}"
# CAL_STEP: factor by which kappa is moved while bracketing the calibration
#   target (4 = as in the first run; 1.25 keeps the probes near the target).
# BESTK=1: when the calibration fails, the diagnostic rollout is run at the
#   probed kappa whose rate came closest to the target (sf_bestk_r<seed>), in
#   place of the kappa = 1 rollout.  The task still ends with STATUS=1.
# FIXED_K=<kappa>: the rollouts are drawn at this kappa and the calibration is
#   skipped (sf_r<seed>, as a calibrated run; the stage ends with STATUS=0).
#   For a checkpoint whose calibration ended without a value and whose kappa is
#   known from its probes.  Everything else is the calibrated run's.
CAL_STEP="${CAL_STEP:-4.0}"
BESTK="${BESTK:-0}"
# STAGE: which part of a task this job runs.
#   all (default)   everything in one job, as before; the log is master.log
#   train           settings check, unit tests, training
#   genuine         streaming prediction metrics on the test split
#   sf              rate calibration and the rollouts of the trained arm
#   selfread        the self-read rollout (intf-full only)
#   The last three need only the checkpoint, so they can run at the same time
#   on separate GPUs once the train stage has ended.  Each stage writes
#   stage_<name>.log and ends it with "STAGE_DONE ... STATUS="; afterwards
#   scripts/ss2p2i_finish.sh joins the stage logs into master.log with the
#   one "DONE ... STATUS=" line that the reports read.
# STREAM_LANES: the streaming evaluation cuts every test day into contiguous
#   segments scored side by side, about this many lanes in total; each segment
#   starts from the state carried to its first chunk, so the metrics are those
#   of one lane per day.  0 or 1 = one lane per test day, as before.
# ROLLOUT_BATCH=1: all rollout seeds are drawn in one batch after the
#   calibration (same warm starts for every seed, one generator), in place of
#   one run per seed.  Same distribution, different draws.  0 = as before.
STAGE="${STAGE:-all}"
STREAM_LANES="${STREAM_LANES:-0}"
ROLLOUT_BATCH="${ROLLOUT_BATCH:-0}"
ZMAX="${ZMAX:-6.0}"
MEMORIES="${MEMORIES:-0.0002,0.002,0.02}"; MEMORIES="${MEMORIES//+/,}"  # seconds
Q0="${Q0:-0.06}"
GRID_MIN="${GRID_MIN:-1e-5}"
GRID_PTS="${GRID_PTS:-64}"
DEVICE="${DEVICE:-cuda}"
HIDDEN="${HIDDEN:-64}"

# mimic2 (added 2026-11-29): the photon-counting rate law of mimic2_decoder.py
# as a fourth arm, tasks 10-12 -> mimic2 s1-3 (a fifth arm, mimic3, tasks 13-15,
# is the same decoder under fixed options, see ARMS below).  Same backbone, data, split,
# optimiser and stages as the other arms.  It takes train.py's defaults for
# mimic2 (closed-form compensator, log lambda over every arrival); z_max, the
# channel memories above and q0 do not apply to it.  M2_MEMORIES are the
# memories of its channel modes and of its background modes, in seconds.
M2_MEMORIES="${M2_MEMORIES:-1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,10,100}"; M2_MEMORIES="${M2_MEMORIES//+/,}"
# M2_BG_CENTRE=1 (added 2026-11-30): centred background kicks, M6c of
# mimic2_decoder.py, so that the background modes follow the same rule as the
# channel modes (jump minus its expected value under the model's own marks).
# FIELD_TRACE=1: the sf stage also records the field at every arrival of the
# calibrated rollouts and writes field_trace.txt (scripts/mimic2_field_trace.py).
# STAGE=trace does that for a checkpoint whose rollouts exist already: same
# rollout settings, the kappa of sf_r1 (or TRACE_K), outputs sf_trace_r<seed>/,
# field_trace.npz, field_trace.txt; nothing else in the task folder is touched.
M2_BG_CENTRE="${M2_BG_CENTRE:-0}"; export M2_BG_CENTRE     # read by the settings check below
# M2_REFERENCE=1 (added 2026-12-03): reference amplitude in the type rates, M3h
# of mimic2_decoder.py: rate_e = s[((l_e.psi)^2 + 2 beta_e l_e.psi)/(1+|psi|^2)
# + beta_e^2] with sum_e beta_e l_e = 0.  A training option; the later stages
# read it from the checkpoint's config.
M2_REFERENCE="${M2_REFERENCE:-0}"; export M2_REFERENCE     # read by the settings check below
# M2_BACKACTION (added 2026-12-03, read only with M2_REFERENCE=1).  1 (default):
# the state after a click of homodyne counting, M6h of mimic2_decoder.py, the
# field is divided by 1 + l_e.psi / beta_e before the jump is added.  0: the
# jump only (--mimic2-no-backaction), the rule before M6h.  A training option;
# the later stages read it from the checkpoint's config.
M2_BACKACTION="${M2_BACKACTION:-1}"; export M2_BACKACTION  # read by the settings check below
FIELD_TRACE="${FIELD_TRACE:-0}"
TRACE_REAL_WINDOWS="${TRACE_REAL_WINDOWS:-2048}"
# mimic3 (the user's name, 2026-12-03), tasks 13-15 -> mimic3 s1-3: the mimic2
# decoder with centred jumps in every mode (M6c), the reference amplitude in the
# type rates (M3h) and the state after a click of homodyne counting (M6h).  It
# is train.py --decoder-type mimic3; M2_BG_CENTRE, M2_REFERENCE and M2_BACKACTION
# are set to 1 for it, whatever was passed.  Task folders and result files carry
# the tag mimic3-s<seed>; the configuration stores decoder_type mimic2 and
# model_name mimic3.
# mimic4 (the user's name, 2026-12-05), tasks 16-18 -> mimic4 s1-3: one emitter
# and one detector per event type (volume_set_mtpp/models/mimic4_decoder.py,
# train.py --decoder-type mimic4).  A decoder of its own: no analysers, no
# gain, a memory and a reference amplitude per type; rollouts by Ogata
# thinning under the emitters' bound, kappa = the clock of the emitters.
# M4_MEMORY_RANGE: smallest and largest memory an emitter may learn, seconds.
# The M2_* options and the field trace do not apply to it.
M4_MEMORY_RANGE="${M4_MEMORY_RANGE:-1e-6,100}"; M4_MEMORY_RANGE="${M4_MEMORY_RANGE//+/,}"
# M4_MEMORY_START (added 2026-12-05): the memory every emitter starts from, seconds;
# 0 (default) = the mean time between two arrivals of its type on the training days.
M4_MEMORY_START="${M4_MEMORY_START:-0}"
# mimic5 (the user's name, 2026-12-11), tasks 19-21 -> mimic5 s1-3: mimic3 with
# the sorter tied to the two sides of the book (S1-S4 of mimic2_decoder.py).
# One light and 68 detectors as in mimic3; every mode is even or odd under the
# exchange of bid and ask, each memory of M2_MEMORIES carries an even and an odd
# mode in the channel and in the background (36 modes for nine memories, mimic3
# has 18), and the two types of a bid / ask pair share one reference amplitude.
# It is train.py --decoder-type mimic5; M2_BG_CENTRE, M2_REFERENCE and
# M2_BACKACTION are set to 1 for it.  Task folders and result files carry the
# tag mimic5-s<seed>; the configuration stores decoder_type mimic2,
# mimic2_sorter sides and model_name mimic5.
# mimic6 (the user's name, 2026-12-14), tasks 22-24 -> mimic6 s1-3: colour = type
# (volume_set_mtpp/models/mimic6_decoder.py, train.py --decoder-type mimic6).  One
# light of 68 colours behind a prism, one detector and one reference amplitude
# per colour, every colour with the memories M6_MEMORIES (the nine of mimic3 by
# default; they share the colour's one output), one gain; an arrival of type a
# pumps every colour through the tables a, c [68, 68, memories].  A decoder of
# its own; rollouts by Ogata thinning under a bound over a window ahead, kappa =
# a factor of the rates (the gain) as in mimic3.  M6_CLICK=0 leaves the field in
# place at an arrival (--mimic6-no-click).  The M2_* and M4_* options and the
# field trace do not apply to it.
M6_MEMORIES="${M6_MEMORIES:-1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,10,100}"; M6_MEMORIES="${M6_MEMORIES//+/,}"
M6_CLICK="${M6_CLICK:-1}"; export M6_CLICK                 # read by the settings check below
# mimic6_exact (the user's name, 2026-12-16), tasks 25-27 -> mimic6_exact s1-3: mimic6 as
# a whole number of emitters that each keep their own state
# (volume_set_mtpp/models/mimic6_exact_decoder.py, train.py --decoder-type mimic6_exact).
# The rates are the sums over the emitters, an arrival is the click of one emitter (drawn
# with its rate of the arriving type) and the kick goes to all; no gain is learned.  It
# reads M6_MEMORIES.  M6X_EMITTERS: the number of emitters, 0 (default) = the starting
# gain of mimic6 for the coin, rounded.  Rollouts by Ogata thinning under a bound over a
# window ahead; kappa = the number of emitters of the rollout over the trained number.
# M6X_STATE_GB: memory the saved states of the backward sweep may take (lanes are swept
# in groups that fit).  M6_CLICK, the M2_* and M4_* options and the field trace do not
# apply to it.
M6X_EMITTERS="${M6X_EMITTERS:-0}"; export M6X_EMITTERS     # read by the settings check below
M6X_STATE_GB="${M6X_STATE_GB:-6}"
# mimic6_v4 (the user's name, 2026-12-17), tasks 28-30 -> mimic6_v4 s1-3: mimic6_exact with
# the kick as a drive pulse on every emitter (a rotation, the operation a controller can
# apply) and several paths of clicked emitters in the streaming evaluator
# (volume_set_mtpp/models/mimic6_v4_decoder.py, train.py --decoder-type mimic6_v4).  It
# reads M6_MEMORIES, M6X_EMITTERS and M6X_STATE_GB as mimic6_exact does.  M6V4_PATHS: the
# paths the evaluator follows side by side (a particle filter; training follows one path).
# Since the rewrite of 2026-12-17 ("I wish the number of emitters to be learned for
# mimic6_v4.  Please make sure that s is not fixed") the number of emitters is LEARNED: the
# gain s of mimic6 is a parameter, round(s) emitters are stored and each carries the weight
# s / round(s).  M6X_EMITTERS is where the gain starts (0 = the starting gain of mimic6).
# M6V4_GAIN_CAP: the largest stored count as a multiple of the starting count (memory and
# time grow with the count; beyond it the weight carries the rest).
M6V4_PATHS="${M6V4_PATHS:-8}"; export M6V4_PATHS           # read by the settings check below
M6V4_GAIN_CAP="${M6V4_GAIN_CAP:-4}"; export M6V4_GAIN_CAP  # read by the settings check below
ARMS=(intf-base intf-twin intf-full mimic2 mimic3 mimic4 mimic5 mimic6 mimic6_exact mimic6_v4)
T="${SGE_TASK_ID:-1}"
case "$T" in ''|*[!0-9]*) T=1 ;; esac          # non-array submissions set SGE_TASK_ID=undefined
AI=$(( (T - 1) / 3 ))
SEED=$(( (T - 1) % 3 + 1 ))
ARM="${ARMS[$AI]}"
case "$ARM" in
  intf-base) EXTRA="--decoder-type ss2p2 --consistent-query --compensator quadrature --count-untyped" ;;
  intf-twin) EXTRA="--decoder-type ss2p2i --intf-mode self --intf-memories $MEMORIES --intf-q0 $Q0" ;;
  intf-full) EXTRA="--decoder-type ss2p2i --intf-mode full --intf-memories $MEMORIES --intf-q0 $Q0" ;;
  mimic2)    EXTRA="--decoder-type mimic2 --mimic2-memories $M2_MEMORIES"
             [ "$M2_BG_CENTRE" = "1" ] && EXTRA="$EXTRA --mimic2-bg-centre"
             if [ "$M2_REFERENCE" = "1" ]; then
               EXTRA="$EXTRA --mimic2-reference"
               if [ "$M2_BACKACTION" = "0" ]; then EXTRA="$EXTRA --mimic2-no-backaction"; fi
             fi ;;
  mimic3)    M2_BG_CENTRE=1; M2_REFERENCE=1; M2_BACKACTION=1      # exported above: the settings check reads them
             EXTRA="--decoder-type mimic3 --mimic2-memories $M2_MEMORIES" ;;
  mimic4)    EXTRA="--decoder-type mimic4 --mimic4-memory-range $M4_MEMORY_RANGE --mimic4-memory-start $M4_MEMORY_START" ;;
  mimic5)    M2_BG_CENTRE=1; M2_REFERENCE=1; M2_BACKACTION=1      # exported above: the settings check reads them
             EXTRA="--decoder-type mimic5 --mimic2-memories $M2_MEMORIES" ;;
  mimic6)    EXTRA="--decoder-type mimic6 --mimic6-memories $M6_MEMORIES"
             [ "$M6_CLICK" = "0" ] && EXTRA="$EXTRA --mimic6-no-click" ;;
  mimic6_exact) EXTRA="--decoder-type mimic6_exact --mimic6-memories $M6_MEMORIES --mimic6-emitters $M6X_EMITTERS --mimic6-state-gb $M6X_STATE_GB" ;;
  mimic6_v4) EXTRA="--decoder-type mimic6_v4 --mimic6-memories $M6_MEMORIES --mimic6-emitters $M6X_EMITTERS --mimic6-state-gb $M6X_STATE_GB --mimic6-paths $M6V4_PATHS --mimic6-gain-cap $M6V4_GAIN_CAP" ;;
  *) echo "bad task id $T"; exit 2 ;;
esac
IS_M2=0; case "$ARM" in mimic2|mimic3|mimic5) IS_M2=1 ;; esac      # the arms of the mimic2 decoder
IS_M4=0; case "$ARM" in mimic4) IS_M4=1 ;; esac             # the arm of the mimic4 decoder
IS_M6=0; case "$ARM" in mimic6) IS_M6=1 ;; esac             # the arm of the mimic6 decoder
IS_M6X=0; case "$ARM" in mimic6_exact|mimic6_v4) IS_M6X=1 ;; esac     # the arms with one state per emitter
IS_M6V4=0; case "$ARM" in mimic6_v4) IS_M6V4=1 ;; esac      # the arm of the mimic6_v4 decoder
export M2_ARM="$ARM"                                        # read by the settings check below
EXTRA="$EXTRA --s2p2-layers 2 --ss2p2-wnorm-cap $ZMAX --target-rate -1 --tbptt --s2p2-scan --stateful-val"
EXTRA="$EXTRA --split-mode day --split-days $SPLIT_DAYS --event-schema $SCHEMA"
TAG="${ARM}-s${SEED}"
SF_COMMON="--sampler thinning-exact --calibrate-sampler thinning-exact --warm-windows $WARM --burn-in $BURN --context-mode carried --match-durations"
# mimic2 only: how its rollouts and calibration probes are drawn.  thinning
# (default, as the user asked on 2026-11-29) is Ogata thinning under a local
# bound; inversion inverts the closed-form compensator.  Both are exact
# samplers of the same process.
CLOSED_SAMPLER="${CLOSED_SAMPLER:-thinning}"
[ "$IS_M2" = 1 ] && SF_COMMON="$SF_COMMON --closed-sampler $CLOSED_SAMPLER"
[ "$IS_M4" = 1 ] && SF_COMMON="$SF_COMMON --closed-sampler thinning"      # mimic4: Ogata thinning only
[ "$IS_M6" = 1 ] && SF_COMMON="$SF_COMMON --closed-sampler thinning"      # mimic6: Ogata thinning only
[ "$IS_M6X" = 1 ] && SF_COMMON="$SF_COMMON --closed-sampler thinning"     # mimic6_exact: Ogata thinning only
SF_CAL="--calibrate-rate -1 --calibrate-split val --calibrate-probe-duration $ROLLOUT_DURATION --calibrate-final-tol $CAL_TOL --calibrate-bracket-step $CAL_STEP"

cd "$REPO" || { echo "REPO_NOT_VISIBLE $REPO on $(hostname)"; exit 1; }
[ -d "$DATA" ] || { echo "SAN_NOT_VISIBLE $DATA on $(hostname)"; exit 1; }
if [ "${NO_ENV:-0}" != "1" ]; then
  source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
  source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
fi
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
B="$ROOT/$TAG"
CKPT="$B/train/best_model.pt"
case "$STAGE" in
  all) ML="$B/master.log" ;;
  train|genuine|sf|selfread|trace) ML="$B/stage_$STAGE.log" ;;
  *) echo "bad STAGE '$STAGE' (all | train | genuine | sf | selfread | trace)"; exit 2 ;;
esac
want(){ [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
# What a job removes before it starts.  One job per task (STAGE=all): the whole
# task folder, or with RESUME=1 (keep the checkpoint + prediction json, redo
# only the simulation stages) the simulation outputs.  One job per stage: the
# train stage starts the task afresh; every other stage removes its own
# outputs and nothing else.
case "$STAGE" in
  all)      if [ "${RESUME:-0}" = "1" ] && [ -s "$CKPT" ]; then rm -rf "$B"/sf_r* "$B"/sf_selfread_r*; else rm -rf "$B"; fi ;;
  train)    rm -rf "$B" ;;
  genuine)  rm -f "$B/genuine_${TAG}.json" ;;
  sf)       rm -rf "$B"/sf_r* "$B"/sf_bestk_r* "$B"/sf_uncal_r* ;;
  selfread) rm -rf "$B"/sf_selfread_r* ;;
  trace)    rm -rf "$B"/sf_trace_r* "$B"/sf_trace.log "$B"/field_trace.npz "$B"/field_trace.txt "$B"/field_trace.json ;;
esac
mkdir -p "$B"
if [ "$STAGE" = trace ]; then rm -f "$ML"             # an extra measurement: master.log stays as it is
elif [ "$STAGE" != all ]; then rm -f "$ML" "$B/master.log"; fi     # master.log is rebuilt from the stage logs afterwards
log(){ echo "$@" | tee -a "$ML"; }
fail(){
  if [ "$STAGE" = all ]; then log "DONE $(date) STATUS=1 stage=$1 rc=$2 BASE=$B"
  else log "STAGE_DONE $(date) STATUS=1 STAGE=$STAGE stage=$1 rc=$2"; fi
  exit 1
}
log "START $(date) COIN=$COIN TAG=$TAG STAGE=$STAGE host=$(hostname) job=${JOB_ID:-local}.${T} RESUME=${RESUME:-0}"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tee -a "$ML"
log "CODE $(cat "$REPO/DEPLOYED_FROM" 2>/dev/null || echo 'working tree')"
log "DATA $DATA ($(cat "$DATA/BUILD_INFO" 2>/dev/null | tr '\n' ' '))"
if [ "$STAGE" != all ] && [ "$STAGE" != train ] && [ ! -s "$CKPT" ]; then
  log "no checkpoint at $CKPT: the train stage did not produce one"
  fail no_checkpoint 1
fi

if want train; then
# Settings as train.py will resolve them, read from its own parser before any
# training.  The run requires the per-gap quadrature and log lambda over every
# arrival; for the ss2p2i arms both must come from the decoder's defaults.
SETTINGS=$(python3 - $EXTRA <<'PY'
import sys
from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults
a = build_parser().parse_args(sys.argv[1:])
filled = resolve_decoder_defaults(a)
ok = a.compensator == "quadrature" and a.count_untyped is True
if a.decoder_type == "mimic2" and __import__("os").environ.get("M2_ARM") == "mimic4":
    print("arm mimic4 resolved to the mimic2 decoder"); sys.exit(3)
if (a.decoder_type == "mimic6") != (__import__("os").environ.get("M2_ARM") == "mimic6"):
    print(f"arm {__import__('os').environ.get('M2_ARM')} resolved to the decoder {a.decoder_type}"); sys.exit(3)
if (a.decoder_type == "mimic6_exact") != (__import__("os").environ.get("M2_ARM") == "mimic6_exact"):
    print(f"arm {__import__('os').environ.get('M2_ARM')} resolved to the decoder {a.decoder_type}"); sys.exit(3)
if (a.decoder_type == "mimic6_v4") != (__import__("os").environ.get("M2_ARM") == "mimic6_v4"):
    print(f"arm {__import__('os').environ.get('M2_ARM')} resolved to the decoder {a.decoder_type}"); sys.exit(3)
if a.decoder_type in ("mimic6_exact", "mimic6_v4"):
    import os
    v4 = a.decoder_type == "mimic6_v4"
    ok = (a.compensator == "closed" and a.count_untyped is True and a.model_name == a.decoder_type
          and "compensator" in filled and "count_untyped" in filled and not a.mimic6_no_click
          and int(a.mimic6_emitters) == int(os.environ.get("M6X_EMITTERS", "0"))
          and (not v4 or int(a.mimic6_paths) == int(os.environ.get("M6V4_PATHS", "8")))
          and (not v4 or float(a.mimic6_gain_cap) == float(os.environ.get("M6V4_GAIN_CAP", "4"))))
    if v4:
        # the number of emitters must be a parameter of the decoder this code builds
        from volume_set_mtpp.models.mimic6_v4_decoder import Mimic6V4Decoder
        ok = ok and bool(Mimic6V4Decoder.learn_gain) and bool(Mimic6V4Decoder.pulse)
    print(f"decoder={a.decoder_type} model={a.model_name} compensator={a.compensator} count_untyped={a.count_untyped} "
          f"colours=one_per_type memories_s={a.mimic6_memories} click_rule=one_emitter "
          f"kick_rule={'drive_pulse' if v4 else 'added_amplitude'} eval_paths={int(a.mimic6_paths) if v4 else 1} "
          f"number_of_emitters={('LEARNED_gain_cap_x' + format(float(a.mimic6_gain_cap), 'g')) if v4 else 'fixed'} "
          f"emitters{'_start' if v4 else ''}={a.mimic6_emitters or 'starting_gain_of_mimic6'} amplitudes={'float64' if a.mimic6_ens_double else 'float32'} "
          f"ckpt={a.mimic6_ckpt} state_gb={a.mimic6_state_gb} time_quantum_s={a.mimic6_time_quantum} "
          f"branch_table={a.mimic6_branch_table} branch_network={a.mimic6_branch_network} fill={a.mimic6_fill} "
          f"event_schema={a.event_schema} split={a.split_mode}:{a.split_days} "
          f"from_decoder_defaults={'+'.join(filled) or 'none'} ok={ok}")
    sys.exit(0 if ok else 3)
if a.decoder_type == "mimic6":
    import os
    click = not bool(a.mimic6_no_click)
    ok = (a.compensator == "closed" and a.count_untyped is True and a.model_name == "mimic6"
          and "compensator" in filled and "count_untyped" in filled
          and click == (os.environ.get("M6_CLICK", "1") == "1"))
    print(f"decoder=mimic6 model={a.model_name} compensator={a.compensator} count_untyped={a.count_untyped} "
          f"colours=one_per_type memories_s={a.mimic6_memories} click_rule={click} "
          f"time_quantum_s={a.mimic6_time_quantum} "
          f"branch_table={a.mimic6_branch_table} branch_network={a.mimic6_branch_network} fill={a.mimic6_fill} "
          f"event_schema={a.event_schema} split={a.split_mode}:{a.split_days} "
          f"from_decoder_defaults={'+'.join(filled) or 'none'} ok={ok}")
    sys.exit(0 if ok else 3)
if a.decoder_type == "ss2p2i":
    ok = ok and "compensator" in filled and "count_untyped" in filled
if a.decoder_type == "mimic2":
    import os
    ok = (a.compensator == "closed" and a.count_untyped is True
          and "compensator" in filled and "count_untyped" in filled
          and bool(a.mimic2_bg_centre) == (os.environ.get("M2_BG_CENTRE", "0") == "1")
          and bool(a.mimic2_reference) == (os.environ.get("M2_REFERENCE", "0") == "1"))
    click = bool(a.mimic2_reference) and not bool(a.mimic2_no_backaction)       # M6h, as train.py resolves it
    ok = ok and click == (os.environ.get("M2_REFERENCE", "0") == "1" and os.environ.get("M2_BACKACTION", "1") == "1")
    if os.environ.get("M2_ARM") == "mimic3":       # the arm mimic3 must resolve to the model mimic3
        ok = ok and a.model_name == "mimic3" and bool(a.mimic2_bg_centre) and bool(a.mimic2_reference) and click
    if os.environ.get("M2_ARM") == "mimic5":       # the arm mimic5 must resolve to the model mimic5
        ok = (ok and a.model_name == "mimic5" and bool(a.mimic2_bg_centre) and bool(a.mimic2_reference) and click
              and a.mimic2_sorter == "sides")
    else:                                          # every other arm of this decoder has the free sorter
        ok = ok and a.mimic2_sorter == "free"
    print(f"decoder=mimic2 model={a.model_name} compensator={a.compensator} count_untyped={a.count_untyped} "
          f"memories_s={a.mimic2_memories} bg_memories_s={a.mimic2_bg_memories or 'same'} "
          f"time_quantum_s={a.mimic2_time_quantum} bg_centre={a.mimic2_bg_centre} "
          f"reference={a.mimic2_reference} click_rule={click} sorter={a.mimic2_sorter} event_schema={a.event_schema} "
          f"split={a.split_mode}:{a.split_days} from_decoder_defaults={'+'.join(filled) or 'none'} ok={ok}")
    sys.exit(0 if ok else 3)
if a.decoder_type == "mimic4":
    import os
    ok = (a.compensator == "closed" and a.count_untyped is True and a.model_name == "mimic4"
          and "compensator" in filled and "count_untyped" in filled and os.environ.get("M2_ARM") == "mimic4")
    print(f"decoder=mimic4 model={a.model_name} compensator={a.compensator} count_untyped={a.count_untyped} "
          f"emitters=one_per_type memory_range_s={a.mimic4_memory_range} memory_start_s={a.mimic4_memory_start} "
          f"time_quantum_s={a.mimic4_time_quantum} "
          f"branch_table={a.mimic4_branch_table} branch_network={a.mimic4_branch_network} "
          f"event_schema={a.event_schema} split={a.split_mode}:{a.split_days} "
          f"from_decoder_defaults={'+'.join(filled) or 'none'} ok={ok}")
    sys.exit(0 if ok else 3)
print(f"decoder={a.decoder_type} compensator={a.compensator} count_untyped={a.count_untyped} "
      f"z_max={a.ss2p2_wnorm_cap} quad_nodes={a.quad_nodes}/{a.quad_nodes_eval} intf_mode={a.intf_mode} "
      f"memories_s={a.intf_memories} event_schema={a.event_schema} split={a.split_mode}:{a.split_days} "
      f"from_decoder_defaults={'+'.join(filled) or 'none'} ok={ok}")
sys.exit(0 if ok else 3)
PY
)
SET_RC=$?
log "SETTINGS $(echo "$SETTINGS" | tail -1)"
[ "$SET_RC" -eq 0 ] || fail settings "$SET_RC"

if [ "${RUN_TESTS:-0}" = "1" ]; then
  log "TESTS $(date)"
  TESTFILE=tests/test_ss2p2i.py; [ "$IS_M2" = 1 ] && TESTFILE=tests/test_mimic2.py
  [ "$IS_M4" = 1 ] && TESTFILE=tests/test_mimic4.py
  [ "$IS_M6" = 1 ] && TESTFILE=tests/test_mimic6.py
  [ "$IS_M6X" = 1 ] && TESTFILE=tests/test_mimic6_exact.py
  [ "$IS_M6V4" = 1 ] && TESTFILE=tests/test_mimic6_v4.py
  python3 -u "$TESTFILE" > "$B/tests.log" 2>&1; TEST_RC=$?
  tail -2 "$B/tests.log" | tee -a "$ML"
  [ "$TEST_RC" -eq 0 ] || fail tests "$TEST_RC"
fi
fi    # want train (settings check and unit tests)

SKIP_PRED=0
if [ "$STAGE" = all ] && [ "${RESUME:-0}" = "1" ] && [ -s "$CKPT" ] && [ -s "$B/genuine_${TAG}.json" ]; then
  log "RESUME: reusing checkpoint + genuine json; redoing SF only"
  SKIP_PRED=1
fi

if want train && [ "$SKIP_PRED" = "0" ]; then
log "TRAIN $(date) seed=$SEED"
python3 -u -m volume_set_mtpp.training.train --data-dir "$DATA" --max-files "$MAXFILES" --cache-dir "$CACHE" \
  --channel-emb-size "$HIDDEN" --time-emb-size "$HIDDEN" --recurrent-hidden "$HIDDEN" \
  --batch-size "$BATCH" --epochs "$EPOCHS" --lr 2e-3 --weight-decay 1e-6 \
  --seq-length "$SEQ" --stride "$STRIDE" --num-workers 0 --save-every "$EPOCHS" \
  --mark-head categorical --set-loss-reduction sum --no-volume-input-scaling --allow-tf32 --seed "$SEED" \
  --device "$DEVICE" $EXTRA --output-dir "$B/train" --log-dir "$B/train/logs" > "$B/train.log" 2>&1
TRAIN_RC=$?
log "TRAIN_RC=$TRAIN_RC"
{ [ "$TRAIN_RC" -eq 0 ] && [ -s "$CKPT" ]; } || { tail -25 "$B/train.log" | tee -a "$ML"; fail train "$TRAIN_RC"; }
grep -E "Loaded compact store|Target rate|ss2p2i settings|mimic2 settings|mimic2 sorter|mimic2 field|mimic4 settings|mimic4 emitters|mimic6 settings|mimic6 colours|mimic6_exact settings|mimic6_exact emitters|mimic6_v4 settings|mimic6_v4 emitters|Interference channel|Rate ceiling|Compensator|Stateful validation:" "$B/train.log" | cut -c1-600 | tee -a "$ML"
if [ "$IS_M2" = 1 ] || [ "$IS_M4" = 1 ] || [ "$IS_M6" = 1 ] || [ "$IS_M6X" = 1 ]; then grep -E "Average (train|validation) loss|CHANNEL\[" "$B/train.log" | tail -4 | cut -c1-2400 | tee -a "$ML"
else grep -E "Average (train|validation) loss|CHANNEL\[" "$B/train.log" | tail -4 | cut -c1-600 | tee -a "$ML"; fi
python3 -c "
import json, sys
c = json.load(open(sys.argv[1]))
keys = ('decoder_type', 'quad_compensator', 'count_untyped_arrivals', 'ss2p2_wnorm_cap', 'quad_nodes', 'quad_nodes_eval',
        'intf_mode', 'intf_memories', 'intf_q0', 'event_schema', 'split_mode', 'split_days', 'target_rate',
        'intf_signed_fraction', 'intf_alpha_init', 's2p2_consistent_query')
if c.get('decoder_type') == 'mimic2':
    keys = ('decoder_type', 'model_name', 'compensator', 'count_untyped_arrivals', 'mimic2_memories', 'mimic2_bg_memories',
            'mimic2_time_quantum', 'mimic2_bg_centre', 'mimic2_reference', 'mimic2_backaction', 'mimic2_sorter', 'mimic2_branch_channel', 'mimic2_branch_background', 'mimic2_fill',
            'mimic2_init_scales', 'event_schema', 'split_mode', 'split_days', 'target_rate',
            'intf_signed_fraction', 's2p2_consistent_query')
if c.get('decoder_type') == 'mimic4':
    keys = ('decoder_type', 'model_name', 'compensator', 'count_untyped_arrivals', 'mimic4_memory_range',
            'mimic4_memory_start', 'mimic4_time_quantum', 'mimic4_branch_table', 'mimic4_branch_network', 'event_schema', 'split_mode',
            'split_days', 'target_rate', 's2p2_consistent_query')
if c.get('decoder_type') == 'mimic6':
    keys = ('decoder_type', 'model_name', 'compensator', 'count_untyped_arrivals', 'mimic6_memories', 'mimic6_click',
            'mimic6_time_quantum', 'mimic6_branch_table', 'mimic6_branch_network', 'mimic6_fill', 'event_schema',
            'split_mode', 'split_days', 'target_rate', 's2p2_consistent_query')
if c.get('decoder_type') in ('mimic6_exact', 'mimic6_v4'):
    keys = ('decoder_type', 'model_name', 'compensator', 'count_untyped_arrivals', 'mimic6_memories', 'mimic6_emitters',
            'mimic6_paths', 'mimic6_gain_cap', 'mimic6_ens_single', 'mimic6_ckpt', 'mimic6_state_bytes', 'mimic6_time_quantum', 'mimic6_branch_table',
            'mimic6_branch_network', 'mimic6_fill', 'event_schema', 'split_mode', 'split_days', 'target_rate',
            's2p2_consistent_query')
out = {k: c.get(k) for k in keys}
if c.get('decoder_type') in ('mimic6', 'mimic6_exact', 'mimic6_v4'):
    sc = c.get('mimic6_init_scales') or {}
    out['mimic6_start'] = {'gain': sc.get('gain'), 'reference_share': sc.get('reference_share'),
                           'branching_start': sc.get('branching_start')}
if c.get('decoder_type') == 'mimic4':
    sc = c.get('mimic4_init_scales') or {}
    out['mimic4_start'] = {'reference_share': sc.get('reference_share'), 'branching_start': sc.get('branching_start'),
                           'memories_min_max': [min(sc.get('memories', [0])), max(sc.get('memories', [0]))]}
print('CONFIG', json.dumps(out))" "$B/train/config.json" | tee -a "$ML"
fi    # want train

if want genuine && [ "$SKIP_PRED" = "0" ]; then
log "GENUINE-STREAMING $(date) lanes=$STREAM_LANES"
python3 -u -m volume_set_mtpp.evaluation.genuine_eval --checkpoint "$CKPT" --data-dir "$DATA" --max-files "$MAXFILES" --cache-dir "$CACHE" \
  --seq-length "$SEQ" --stride "$STRIDE" --batch-size "$BATCH" --device "$DEVICE" --label "$TAG" --stream-lanes "$STREAM_LANES" \
  --streaming --dt-horizon 60 --dt-grid-min "$GRID_MIN" --dt-grid-points "$GRID_PTS" --output "$B/genuine_${TAG}.json" 2>&1 | tail -34 | tee -a "$ML"
GEN_RC=$?
{ [ "$GEN_RC" -eq 0 ] && [ -s "$B/genuine_${TAG}.json" ]; } || fail genuine "$GEN_RC"
fi    # want genuine

sf_py(){    # sf_py <log file> <flags...>: one run of the rollout script; its exit code
  local lg="$1"; shift
  python3 -u -m volume_set_mtpp.evaluation.stylized_facts --data-dir "$DATA" --max-files "$MAXFILES" --cache-dir "$CACHE" \
    --checkpoint "$CKPT" --label "$TAG" --device "$DEVICE" $SF_COMMON "$@" \
    --seq-length "$SEQ" --stride "$STRIDE" --batch-size "$SF_BATCH" --rollout-duration "$ROLLOUT_DURATION" \
    --rollout-sequences "$ROLLOUT_SEQS" --bucket-seconds 1.0 --max-real-windows 4096 > "$lg" 2>&1
  local rc=$?
  grep -E "CONTEXT_MODE|WARM_START|CALIBRAT|CAL_VERIFY|CAL_TRANSFER|THINNING_EXACT|INTF_MODE|FIXED_K|ROLLOUT_BATCH|ROLLOUT_SEED|FIELD_TRACE|SIM events" "$lg" | cut -c1-600 | tee -a "$ML"
  return "$rc"
}
sf_run(){   # sf_run <outdir> <rollout seed> <extra flags...>: one rollout seed
  local out="$1" r="$2"; shift 2
  mkdir -p "$out"
  sf_py "$out.log" --output-dir "$out" --rollout-seed "$r" "$@" || return 1
  [ -s "$out/stylized_facts_${TAG}.json" ] || return 1
  return 0
}
sf_run_batch(){   # sf_run_batch <log file> <seeds, comma separated> <extra flags...>: all seeds in one batch -> sf_r<seed>/
  local lg="$1" csv="$2" r; shift 2
  sf_py "$lg" --output-dir "$B/sf_r{seed}" --rollout-seeds "$csv" "$@" || return 1
  for r in ${csv//,/ }; do [ -s "$B/sf_r$r/stylized_facts_${TAG}.json" ] || return 1; done
  return 0
}
# trace_report: field_trace.npz of this task -> field_trace.txt / .json, with
# the same quantities on the real test stream.  Never fails the task.
trace_report(){
  [ -s "$B/field_trace.npz" ] || { log "TRACE_REPORT no field_trace.npz"; return 0; }
  python3 -u scripts/mimic2_field_trace.py --trace "$B/field_trace.npz" --checkpoint "$CKPT" --data-dir "$DATA" \
    --cache-dir "$CACHE" --max-files "$MAXFILES" --seq-length "$SEQ" --real-windows "$TRACE_REAL_WINDOWS" \
    --piece "$ROLLOUT_DURATION" --device "$DEVICE" --json "$B/field_trace.json" > "$B/field_trace.txt" 2>&1 \
    || { tail -15 "$B/field_trace.txt" | tee -a "$ML"; log "TRACE_REPORT_FAILED (not fatal)"; return 0; }
  log "TRACE_REPORT $B/field_trace.txt ($(grep -c . "$B/field_trace.txt") lines)"
  grep -E "^(CENTRING|CLICK)" "$B/field_trace.txt" | cut -c1-400 | tee -a "$ML"
}
TRACE_FLAGS=""
[ "$FIELD_TRACE" = "1" ] && [ "$IS_M2" = 1 ] && TRACE_FLAGS="--field-trace $B/field_trace.npz"
kappa_of(){ python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['rate_scale_k'])" "$1"; }
# best_probe_k <sf log>: the kappa of the calibration probe whose rate is
# closest to the target in log ratio ("CAL probe k=K -> rate R (target T)").
best_probe_k(){
  awk '/CAL probe k=/ {
         k = $0; sub(/.*CAL probe k=/, "", k); sub(/ .*/, "", k)
         r = $0; sub(/.*-> rate /, "", r);    sub(/ .*/, "", r)
         t = $0; sub(/.*\(target /, "", t);   sub(/\).*/, "", t)
         if (r + 0 > 0 && t + 0 > 0 && k + 0 > 0) {
           d = log((r + 0) / (t + 0)); if (d < 0) d = -d
           if (best == "" || d < bd) { best = k; bd = d; br = r }
         }
       }
       END { if (best != "") print best, br }' "$1" 2>/dev/null
}

if want sf; then
KAPPA=""
SEEDS_CSV="$(echo $ROLLOUT_SEEDS | tr ' ' ',')"
for R in $ROLLOUT_SEEDS; do
  if [ "$ROLLOUT_BATCH" = "1" ] && [ -n "$KAPPA" ]; then break; fi      # the batch covered every seed
  if [ "$ROLLOUT_BATCH" = "1" ]; then log "SF $(date) rollout_seeds=$SEEDS_CSV (one batch after the calibration)"
  else log "SF $(date) rollout_seed=$R"; fi
  if [ -z "$KAPPA" ]; then
    if [ -n "${FIXED_K:-}" ]; then
      log "FIXED_K $(date) rollout_seeds=$SEEDS_CSV kappa=$FIXED_K (calibration skipped; constant supplied by caller)"
      sf_run_batch "$B/sf_r$R.log" "$SEEDS_CSV" --fixed-k "$FIXED_K" $TRACE_FLAGS; SF_RC=$?
    elif [ "$ROLLOUT_BATCH" = "1" ]; then sf_run_batch "$B/sf_r$R.log" "$SEEDS_CSV" $SF_CAL $TRACE_FLAGS; SF_RC=$?
    else sf_run "$B/sf_r$R" "$R" $SF_CAL $TRACE_FLAGS; SF_RC=$?; fi
    if [ "$SF_RC" -ne 0 ]; then
      tail -25 "$B/sf_r$R.log" | tee -a "$ML"
      # The calibration, or its full-scale check, failed: this checkpoint has no
      # calibrated rollout and the task ends with STATUS=1, as before.  One
      # rollout at kappa = 1 is still written, so that the channel diagnostics
      # of the model's own samples exist.  It is not a calibrated result.
      KB=""; KB_RATE=""
      if [ "$BESTK" = "1" ]; then read -r KB KB_RATE <<< "$(best_probe_k "$B/sf_r$R.log")"; fi
      if [ -n "$KB" ]; then
        log "SF-BESTK $(date) rollout_seed=$R kappa=$KB probe_rate=$KB_RATE (closest probe to the target; calibration failed; diagnostic only)"
        sf_run "$B/sf_bestk_r$R" "$R" --fixed-k "$KB" $TRACE_FLAGS || log "BESTK_FAILED (not fatal)"
      else
        log "SF-UNCALIBRATED $(date) rollout_seed=$R kappa=1 (diagnostic only)"
        sf_run "$B/sf_uncal_r$R" "$R" --fixed-k 1.0 $TRACE_FLAGS || log "UNCALIBRATED_FAILED (not fatal)"
      fi
      [ -n "$TRACE_FLAGS" ] && trace_report      # the field of the diagnostic rollout
      fail "sf_r$R" 1
    fi
    KAPPA="$(kappa_of "$B/sf_r$R/stylized_facts_${TAG}.json")" || fail "kappa_r$R" 1
    if [ "$ROLLOUT_BATCH" = "1" ]; then
      if [ -n "${FIXED_K:-}" ]; then KNOTE="fixed by the caller (FIXED_K), calibration skipped"
      else KNOTE="calibrated once on the val split"; fi
      log "KAPPA=$KAPPA ($KNOTE; rollout seeds $SEEDS_CSV drawn in one batch)"
    else log "KAPPA=$KAPPA (calibrated once on the val split; reused for the other rollout seeds)"; fi
  else
    sf_run "$B/sf_r$R" "$R" --fixed-k "$KAPPA" || { tail -25 "$B/sf_r$R.log" | tee -a "$ML"; fail "sf_r$R" 1; }
  fi
done
[ -n "$TRACE_FLAGS" ] && trace_report
fi    # want sf

if [ "$STAGE" = trace ]; then
  [ "$IS_M2" = 1 ] || fail trace_needs_mimic2 2
  TK="${TRACE_K:-}"
  if [ -z "$TK" ]; then
    FIRST_R="${ROLLOUT_SEEDS%% *}"
    TK="$(kappa_of "$B/sf_r$FIRST_R/stylized_facts_${TAG}.json" 2>/dev/null)" || TK=""
  fi
  [ -n "$TK" ] || fail trace_no_kappa 1
  SEEDS_CSV="$(echo $ROLLOUT_SEEDS | tr ' ' ',')"
  log "TRACE $(date) rollout_seeds=$SEEDS_CSV kappa=$TK (fixed; the calibrated value of this checkpoint)"
  sf_py "$B/sf_trace.log" --output-dir "$B/sf_trace_r{seed}" --rollout-seeds "$SEEDS_CSV" --fixed-k "$TK" \
    --field-trace "$B/field_trace.npz" || { tail -25 "$B/sf_trace.log" | tee -a "$ML"; fail trace 1; }
  trace_report
fi    # trace

if want selfread; then
if [ "$ARM" = "intf-full" ] && [ "${SELFREAD:-1}" = "1" ]; then
  # Same checkpoint, cross terms switched off (channel read as sum_r D_r),
  # recalibrated to the same val rate.  Extra measurement: never fails the task.
  log "SF-SELFREAD $(date) rollout_seed=1"
  sf_run "$B/sf_selfread_r1" 1 --intf-mode self $SF_CAL \
    || { tail -15 "$B/sf_selfread_r1.log" | tee -a "$ML"; log "SELFREAD_FAILED (not fatal)"; }
elif [ "$STAGE" = selfread ]; then
  log "SF-SELFREAD not run (arm $ARM, SELFREAD=${SELFREAD:-1})"
fi
fi    # want selfread

if [ "$STAGE" = all ]; then log "DONE $(date) STATUS=0 COIN=$COIN BASE=$B"
else log "STAGE_DONE $(date) STATUS=0 STAGE=$STAGE"; fi
