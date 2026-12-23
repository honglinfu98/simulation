#!/usr/bin/env bash
# SINGLE ENTRY POINT for the evaluation of mimic6_exact, the model requested on
# 2026-12-16 ("Build the exact pooled ensemble and call it mimic6_exact").
# Run on the login node:
#
#   bash /SAN/medic/TFOW/reviewer_data/code/mimic6_exact/scripts/run_mimic6_exact.sh
#
# mimic6_exact = mimic6 as an ensemble (volume_set_mtpp/models/mimic6_exact_decoder.py,
# rules X1-X5):
#   s emitters of mimic6 (a ground level and 68 colours x the memories each), every one
#   read by its own 68 detectors, the clicks pooled into one record of (time, type);
#   every emitter keeps its own state.  s is a whole number, fixed: no gain is learned;
#   type rates  rate_c = sum_i [(A_c(i) + beta_c g_i)^2 + beta_c^2 E_i] / (g_i^2 + E_i)   (X1);
#   between arrivals every emitter follows C4 of mimic6, and the compensator is the sum
#   over the emitters of C5 (X2, X3);
#   an arrival of type e is the click of ONE emitter j, (g_j, psi_j) <- (A_e(j) + beta_e g_j,
#   beta_e psi_j); the other emitters keep their state (X4).  The record does not name j:
#   it is drawn with probability r_e(j) / rate_e, and the scores are those of the drawn
#   path, whose weight has the likelihood of the record as its mean over paths;
#   feedback: the centred kicks C7 of mimic6 to every emitter (X5).
# mimic6 itself gives the state one emitter has after a click to all s of them.
# It is train.py --decoder-type mimic6_exact (arm mimic6_exact of ss2p2i_book.sh, tasks
# 25-27 = training seeds 1-3); task folders and result files are mimic6_exact-s<seed>.
#
# Setting: that of experiments/mimic6_7d: BTC / ETH / SOL, the 7 days from 2026-10-08 of
# the Coinbase book-rule events split 5 / 1 / 1, 68 types, 2 backbone layers of width 64,
# windows of 1024 arrivals, 64 lanes, 12 epochs, AdamW 2e-3, 3 training seeds, streaming
# prediction metrics on the test day, rate calibration on the validation day, 3 rollout
# seeds of 32 x 600 s in one batch after a 900 s burn-in, Ogata thinning, facts inside
# the 600 s sequences.  Two things differ from mimic6 because of the ensemble:
#   - the streaming metrics walk one lane per test day (the state carried into a chunk
#     exists only once the walk has reached it), whatever STREAM_LANES says;
#   - kappa of a rollout is the number of emitters over the trained number.
# A task costs about s times a mimic6 task in the states it moves (s = the number of
# emitters, about 600 to 1,800 for these coins at the default).  Run SMOKE=1 first: it
# measures the time of an epoch and of a rollout on the cluster's GPUs.
#
# Compared with (rows in the tables of every coin, standard tables below):
#   experiments/mimic6_7d              mimic6
#   experiments/mimic3_7d              mimic3
# Results: experiments/mimic6_exact_7d/ALL_REPORTS.txt, which ends with "TASKS_OK n of 9".
#
#   COINS="sol"            one coin only
#   TASKS=25               one training seed only (25, 26, 27 = seeds 1, 2, 3)
#   STAGES="genuine sf"    only these stages, on the checkpoints that exist
#   M6X_EMITTERS=512       the number of emitters (default 0 = the starting gain of mimic6
#                          for the coin, rounded)
#   M6X_STATE_GB=6         memory the saved states of the backward sweep may take
#   M6_MEMORIES="1e-2"     other memories for every colour ('+' between values)
#   GPU_TYPE="(a6000|rtx4090)"  the card models the stage jobs may run on (qsub -l gpu_type=)
#   H_RT=96:00:00          run-time limit of a stage job (default: the 48 h of ss2p2i_book.sh)
#   SMOKE=1                a short test of every stage: one coin (SOL), seed 1, 1 epoch,
#                          120 s rollouts after a 30 s burn-in, in experiments/_smoke_mimic6_exact
#   DRYRUN=1               print the qsub lines, submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/mimic6_exact}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic6_exact_7d}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/mimic6_exact}"
COMPARE="${COMPARE-/SAN/medic/TFOW/reviewer_data/experiments/mimic6_7d /SAN/medic/TFOW/reviewer_data/experiments/mimic3_7d}"
COINS="${COINS:-btc eth sol}"
TASKS="${TASKS:-25-27}"
STAGES="${STAGES:-train genuine sf}"
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
M6_MEMORIES="${M6_MEMORIES:-1e-6+1e-5+1e-4+1e-3+1e-2+1e-1+1+10+100}"
M6X_EMITTERS="${M6X_EMITTERS:-0}"
M6X_STATE_GB="${M6X_STATE_GB:-6}"
JOBNAME="${JOBNAME:-m6x}"
EXTRA_VARS="${EXTRA_VARS:-}"
if [ "${SMOKE:-0}" = "1" ]; then
  EXP="/SAN/medic/TFOW/reviewer_data/experiments/_smoke_mimic6_exact"
  LOGS="/SAN/medic/TFOW/reviewer_data/logs/_smoke_mimic6_exact"
  COINS="${SMOKE_COINS:-sol}"; TASKS=25; JOBNAME="m6xsmoke"
  EXTRA_VARS="EPOCHS=1,ROLLOUT_DURATION=120,BURN=30${EXTRA_VARS:+,$EXTRA_VARS}"
  export OVERWRITE=1
fi
case "$M6X_EMITTERS" in ''|*[!0-9]*) echo "M6X_EMITTERS must be a whole number (0 = the starting gain of mimic6)"; exit 1 ;; esac
for f in scripts/ss2p2i_book.sh scripts/run_mimic2.sh scripts/mimic2_report.py scripts/ss2p2i_finish.sh scripts/final_report.py \
         volume_set_mtpp/models/mimic6_decoder.py volume_set_mtpp/models/mimic6_exact_decoder.py \
         volume_set_mtpp/evaluation/stylized_facts.py volume_set_mtpp/evaluation/genuine_eval.py \
         tests/test_mimic6.py tests/test_mimic6_exact.py; do
  [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
done
grep -q "'mimic6_exact'" "$REPO/volume_set_mtpp/training/train.py" \
  || { echo "$REPO/volume_set_mtpp/training/train.py does not know --decoder-type mimic6_exact"; exit 1; }
grep -q "decoder_type == 'mimic6_exact'" "$REPO/volume_set_mtpp/models/volume_set_mtpp.py" \
  || { echo "$REPO/volume_set_mtpp/models/volume_set_mtpp.py does not build the mimic6_exact decoder"; exit 1; }
grep -q "def _compute_loss_ensemble" "$REPO/volume_set_mtpp/models/volume_set_mtpp.py" \
  || { echo "$REPO/volume_set_mtpp/models/volume_set_mtpp.py has no loss for a decoder with one state per emitter"; exit 1; }
grep -q "ARMS=(.*mimic6_exact" "$REPO/scripts/ss2p2i_book.sh" \
  || { echo "$REPO/scripts/ss2p2i_book.sh has no arm mimic6_exact"; exit 1; }
grep -q "mimic6_exact) TASKS" "$REPO/scripts/run_mimic2.sh" \
  || { echo "$REPO/scripts/run_mimic2.sh does not take MODEL=mimic6_exact"; exit 1; }
grep -q "def simulate_stream_mimic6_exact" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO/volume_set_mtpp/evaluation/stylized_facts.py has no sampler for mimic6_exact"; exit 1; }
grep -q "def _streaming_metrics_ensemble" "$REPO/volume_set_mtpp/evaluation/genuine_eval.py" \
  || { echo "$REPO/volume_set_mtpp/evaluation/genuine_eval.py does not score mimic6_exact"; exit 1; }
grep -q "FACTS within sequences of" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO holds the old stylized_facts.py (no facts inside sequences)"; exit 1; }
grep -q "def print_mimic6_exact" "$REPO/scripts/mimic2_report.py" \
  || { echo "$REPO/scripts/mimic2_report.py does not print the diagnostics of mimic6_exact"; exit 1; }
for cr in $COMPARE; do
  for c in $COINS; do
    [ -d "$cr/$c" ] || { echo "comparison run $cr has no folder for $c (COMPARE= switches the comparison off)"; exit 1; }
  done
done

COINS="$COINS" TASKS="$TASKS" STAGES="$STAGES" EXP="$EXP" LOGS="$LOGS" REPO="$REPO" FIRST_DAY="$FIRST_DAY" NDAYS="$NDAYS" \
  M6_MEMORIES="$M6_MEMORIES" M6X_EMITTERS="$M6X_EMITTERS" M6X_STATE_GB="$M6X_STATE_GB" MODEL=mimic6_exact FIELD_TRACE=0 \
  COMPARE="$COMPARE" JOBNAME="$JOBNAME" EXTRA_VARS="$EXTRA_VARS" DRYRUN="${DRYRUN:-0}" \
  GPU_TYPE="${GPU_TYPE:-}" H_RT="${H_RT:-}" bash "$REPO/scripts/run_mimic2.sh"
echo
echo "mimic6_exact result:   $EXP/ALL_REPORTS.txt"
echo "compared with:         ${COMPARE:-nothing}"
