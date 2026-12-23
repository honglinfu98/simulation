#!/usr/bin/env bash
# SINGLE ENTRY POINT for the evaluation of mimic6_v4, the model requested on 2026-12-17
# ("I want mimic6 to satisfy the last two for s emitters and give click to the detect who
# is hit and have hidden emitter.  Also.  I want mimic6 to overcome the first three limits.
# ... call it mimic6_v4").  Run on the login node:
#
#   bash /SAN/medic/TFOW/reviewer_data/code/mimic6_v4/scripts/run_mimic6_v4.sh
#
# Rewritten the same day ("I wish the number of emitters to be learned for mimic6_v4.  Please
# make sure that s is not fixed.  Help me rewrite the model"): the number of emitters is a
# learned parameter.
#
# mimic6_v4 = mimic6 with the rules of the whole system, the kick included, and a learned
# number of emitters (volume_set_mtpp/models/mimic6_v4_decoder.py, rules V0-V5):
#   s emitters of mimic6 (a ground level and 68 colours x the memories each); one detector
#   per colour collects the light of every emitter, each emitter in a mode of its own, so
#   a click names the colour (the type) and not the emitter;
#   V0     s is LEARNED: the gain of mimic6, a real parameter with mimic6's start.  N =
#          round(s) emitters are stored (at most M6V4_GAIN_CAP times the starting count) and
#          each carries the weight w = s / N.  N follows s before every training window, so
#          |w - 1| <= 1 / (2 N); with w = 1 the rules are those of N independent emitters,
#          with N = 1 those of mimic6 at gain s;
#   V1-V3  the rates, the quiet gap and the compensator of mimic6_exact (X1-X3), the rates
#          and the compensator times w;
#   V4     an arrival of type e is the click of ONE emitter j, hidden, drawn with
#          probability r_e(j) / rate_e (X4);
#   V5     the centred kick C7 as a DRIVE PULSE on every emitter: the rotation by
#          arctan |k|_S between the ground level and the direction k.  mimic6_exact adds
#          g_i k to the amplitudes and rescales, a map no controller can apply with
#          certainty; the pulse is a unitary, so every rule is one of continuous
#          measurement with feedback.
#   scores: training follows one drawn path of clicked emitters; the prediction metrics
#          follow M6V4_PATHS paths side by side (a particle filter, resampled at every
#          chunk of 1024 arrivals) and are those of the mixture over the paths.
# It is train.py --decoder-type mimic6_v4 (arm mimic6_v4 of ss2p2i_book.sh, tasks 28-30 =
# training seeds 1-3); task folders and result files are mimic6_v4-s<seed>.
#
# Setting: that of experiments/mimic6_7d and experiments/mimic6_exact_7d: BTC / ETH / SOL,
# the 7 days from 2026-10-08 of the Coinbase book-rule events split 5 / 1 / 1, 68 types,
# 2 backbone layers of width 64, windows of 1024 arrivals, 64 lanes, 12 epochs, AdamW 2e-3,
# 3 training seeds, streaming prediction metrics on the test day, rate calibration on the
# validation day, 3 rollout seeds of 32 x 600 s in one batch after a 900 s burn-in, Ogata
# thinning, facts inside the 600 s sequences.  The gain starts where mimic6's starts,
# which is the count of mimic6_exact (the starting gain of mimic6 for the coin, rounded).
# kappa of a rollout is its gain over the trained gain.
#
# Compared with (rows in the tables of every coin, standard tables below):
#   experiments/mimic6_7d              mimic6
#   experiments/mimic6_exact_7d        mimic6_exact (still running on 2026-12-17: its rows
#                                      are those it has when a report is written)
# Results: experiments/mimic6_v4_7d/ALL_REPORTS.txt, which ends with "TASKS_OK n of 9".
#
#   COINS="sol"            one coin only
#   TASKS=28               one training seed only (28, 29, 30 = seeds 1, 2, 3)
#   STAGES="genuine sf"    only these stages, on the checkpoints that exist
#   M6V4_PATHS=8           paths of clicked emitters in the prediction metrics
#   M6X_EMITTERS=512       where the learned gain starts (default 0 = the starting gain of
#                          mimic6 for the coin, rounded)
#   M6V4_GAIN_CAP=4        the largest stored count as a multiple of the starting count (the
#                          time of a batch grows with the count)
#   M6X_STATE_GB=6         memory the saved states of the backward sweep may take
#   M6_MEMORIES="1e-2"     other memories for every colour ('+' between values)
#   GPU_TYPE="(a100|l40s)" the card models the stage jobs may run on (qsub -l gpu_type=)
#   H_RT=168:00:00         run-time limit of a stage job (default: the 48 h of ss2p2i_book.sh)
#   SMOKE=1                a short test of every stage: one coin (SOL), seed 1, 1 epoch,
#                          120 s rollouts after a 30 s burn-in, in experiments/_smoke_mimic6_v4
#   DRYRUN=1               print the qsub lines, submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/mimic6_v4}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic6_v4_7d}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/mimic6_v4}"
COMPARE="${COMPARE-/SAN/medic/TFOW/reviewer_data/experiments/mimic6_7d}"
COMPARE_LATE="${COMPARE_LATE-/SAN/medic/TFOW/reviewer_data/experiments/mimic6_exact_7d}"
COINS="${COINS:-btc eth sol}"
TASKS="${TASKS:-28-30}"
STAGES="${STAGES:-train genuine sf}"
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
M6_MEMORIES="${M6_MEMORIES:-1e-6+1e-5+1e-4+1e-3+1e-2+1e-1+1+10+100}"
M6X_EMITTERS="${M6X_EMITTERS:-0}"
M6X_STATE_GB="${M6X_STATE_GB:-6}"
M6V4_PATHS="${M6V4_PATHS:-8}"
M6V4_GAIN_CAP="${M6V4_GAIN_CAP:-4}"
JOBNAME="${JOBNAME:-m6v4}"
EXTRA_VARS="${EXTRA_VARS:-}"
if [ "${SMOKE:-0}" = "1" ]; then
  EXP="/SAN/medic/TFOW/reviewer_data/experiments/_smoke_mimic6_v4"
  LOGS="/SAN/medic/TFOW/reviewer_data/logs/_smoke_mimic6_v4"
  COINS="${SMOKE_COINS:-sol}"; TASKS=28; JOBNAME="m6v4smoke"
  EXTRA_VARS="EPOCHS=1,ROLLOUT_DURATION=120,BURN=30${EXTRA_VARS:+,$EXTRA_VARS}"
  export OVERWRITE=1
fi
case "$M6X_EMITTERS" in ''|*[!0-9]*) echo "M6X_EMITTERS must be a whole number (0 = the starting gain of mimic6)"; exit 1 ;; esac
case "$M6V4_PATHS" in ''|*[!0-9]*|0) echo "M6V4_PATHS must be a whole number of at least 1"; exit 1 ;; esac
for f in scripts/ss2p2i_book.sh scripts/run_mimic2.sh scripts/mimic2_report.py scripts/ss2p2i_finish.sh scripts/final_report.py \
         volume_set_mtpp/models/mimic6_decoder.py volume_set_mtpp/models/mimic6_exact_decoder.py \
         volume_set_mtpp/models/mimic6_v4_decoder.py \
         volume_set_mtpp/evaluation/stylized_facts.py volume_set_mtpp/evaluation/genuine_eval.py \
         tests/test_mimic6.py tests/test_mimic6_exact.py tests/test_mimic6_v4.py; do
  [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
done
grep -q "'mimic6_v4'" "$REPO/volume_set_mtpp/training/train.py" \
  || { echo "$REPO/volume_set_mtpp/training/train.py does not know --decoder-type mimic6_v4"; exit 1; }
grep -q "'mimic6_v4'" "$REPO/volume_set_mtpp/models/volume_set_mtpp.py" \
  || { echo "$REPO/volume_set_mtpp/models/volume_set_mtpp.py does not build the mimic6_v4 decoder"; exit 1; }
grep -q "def _pulse_consts" "$REPO/volume_set_mtpp/models/mimic6_exact_decoder.py" \
  || { echo "$REPO/volume_set_mtpp/models/mimic6_exact_decoder.py has no drive pulse"; exit 1; }
grep -q "def recount" "$REPO/volume_set_mtpp/models/mimic6_exact_decoder.py" \
  || { echo "$REPO/volume_set_mtpp/models/mimic6_exact_decoder.py has no learned number of emitters"; exit 1; }
grep -q "learn_gain = True" "$REPO/volume_set_mtpp/models/mimic6_v4_decoder.py" \
  || { echo "$REPO/volume_set_mtpp/models/mimic6_v4_decoder.py keeps the number of emitters fixed"; exit 1; }
grep -q "mimic6-gain-cap" "$REPO/volume_set_mtpp/training/train.py" \
  || { echo "$REPO/volume_set_mtpp/training/train.py has no --mimic6-gain-cap"; exit 1; }
grep -q "ARMS=(.*mimic6_v4" "$REPO/scripts/ss2p2i_book.sh" \
  || { echo "$REPO/scripts/ss2p2i_book.sh has no arm mimic6_v4"; exit 1; }
grep -q "mimic6_v4) TASKS" "$REPO/scripts/run_mimic2.sh" \
  || { echo "$REPO/scripts/run_mimic2.sh does not take MODEL=mimic6_v4"; exit 1; }
grep -q "def _path_mixture" "$REPO/volume_set_mtpp/evaluation/genuine_eval.py" \
  || { echo "$REPO/volume_set_mtpp/evaluation/genuine_eval.py does not follow several paths"; exit 1; }
grep -q "model_tag" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO/volume_set_mtpp/evaluation/stylized_facts.py does not name the sampled model"; exit 1; }
grep -q "FACTS within sequences of" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO holds the old stylized_facts.py (no facts inside sequences)"; exit 1; }
grep -q '"mimic6_v4"' "$REPO/scripts/mimic2_report.py" \
  || { echo "$REPO/scripts/mimic2_report.py does not print the diagnostics of mimic6_v4"; exit 1; }
for cr in $COMPARE; do
  for c in $COINS; do
    [ -d "$cr/$c" ] || { echo "comparison run $cr has no folder for $c (COMPARE= switches the comparison off)"; exit 1; }
  done
done

COINS="$COINS" TASKS="$TASKS" STAGES="$STAGES" EXP="$EXP" LOGS="$LOGS" REPO="$REPO" FIRST_DAY="$FIRST_DAY" NDAYS="$NDAYS" \
  M6_MEMORIES="$M6_MEMORIES" M6X_EMITTERS="$M6X_EMITTERS" M6X_STATE_GB="$M6X_STATE_GB" M6V4_PATHS="$M6V4_PATHS" M6V4_GAIN_CAP="$M6V4_GAIN_CAP" \
  MODEL=mimic6_v4 FIELD_TRACE=0 COMPARE="$COMPARE" COMPARE_LATE="$COMPARE_LATE" JOBNAME="$JOBNAME" EXTRA_VARS="$EXTRA_VARS" \
  DRYRUN="${DRYRUN:-0}" GPU_TYPE="${GPU_TYPE:-}" H_RT="${H_RT:-}" bash "$REPO/scripts/run_mimic2.sh"
echo
echo "mimic6_v4 result:      $EXP/ALL_REPORTS.txt"
echo "compared with:         ${COMPARE:-nothing} ${COMPARE_LATE:-}"
