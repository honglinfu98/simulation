#!/usr/bin/env bash
# SINGLE ENTRY POINT for the evaluation of mimic4, requested 2026-12-05
# ("Please call this model mimic4 and launch experiments on HPC with the same
# experiment settings as mimic3 so that I can compare the experiment results
# accordingly").  Run on the login node:
#
#   bash /SAN/medic/TFOW/reviewer_data/code/mimic4/scripts/run_mimic4.sh
#
# mimic4 = one emitter and one detector per event type
# (volume_set_mtpp/models/mimic4_decoder.py): 68 emitters with one mode each,
# every equation that of homodyne counting with a single detector per emitter,
#   N1  rate_e = kappa [(sqrt(gamma_e) x_e + beta_e c_e)^2 + beta_e^2 x_e^2] / (c_e^2 + x_e^2)
#   N3  between arrivals x_e decays at kappa omega_e and
#       c_e <- c_e - (2 beta_e / sqrt(gamma_e)) (1 - exp(-kappa omega_e u)) x_e
#   N4  compensator sum_e [kappa beta_e^2 u - log((c_e(u)^2 + x_e(u)^2) / (c_e^2 + x_e^2))]
#   N5  an arrival of type e is the click (c_e, x_e) <- (sqrt(gamma_e) x_e + beta_e c_e, beta_e x_e)
#       on emitter e alone
#   N6  then centred kicks on every emitter (feedback, the form of mimic3's jumps).
# No gain; each emitter learns its memory (inside 1 us .. 100 s) and its
# reference amplitude.  It is train.py --decoder-type mimic4 (arm mimic4 of
# ss2p2i_book.sh, tasks 16-18 = training seeds 1-3); task folders and result
# files are mimic4-s<seed>.
#
# Setting: that of experiments/mimic3_7d (2026-12-03, run_mimic3.sh): BTC / ETH
# / SOL, the 7 days from 2026-10-08 of the Coinbase book-rule events split
# 5 / 1 / 1, 68 types, 2 backbone layers of width 64, windows of 1024 arrivals,
# 64 lanes, 12 epochs, AdamW 2e-3, 3 training seeds, streaming prediction
# metrics on the test day (32 lanes), rate calibration on the validation day,
# 3 rollout seeds of 32 x 600 s in one batch after a 900 s burn-in, Ogata
# thinning, facts inside the 600 s sequences.  What differs is the model, and
# with it three things that belong to the model: the memories (mimic3 has nine
# fixed ones shared by all types, mimic4 one learned memory per type inside
# the same range), the meaning of the calibrated kappa (mimic3: a multiplier
# of the rates, i.e. of its gain; mimic4: the clock of the emitters, rates and
# decay together, because a multiplier of the rates alone would be a gain),
# and the field trace (it reads the modes of the mimic2 decoder; not written
# for mimic4).
#
# Compared with (rows in the tables of every coin, standard tables below):
#   experiments/mimic3_7d              mimic3
#   experiments/mimic2_centred_7d_sfv2 centred mimic2 (dark counts)
# both scored with the same stylized_facts.py statistics.  Results:
# experiments/mimic4_7d/ALL_REPORTS.txt, which ends with "TASKS_OK n of 9".
#
#   COINS="sol"            one coin only
#   TASKS=16               one training seed only (16, 17, 18 = seeds 1, 2, 3)
#   STAGES="genuine sf"    only these stages, on the checkpoints that exist
#   SMOKE=1                a short test of every stage: one coin (SOL), seed 1, 1 epoch,
#                          120 s rollouts after a 30 s burn-in, in experiments/_smoke_mimic4
#   DRYRUN=1               print the qsub lines, submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/mimic4}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic4_7d}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/mimic4}"
COMPARE="${COMPARE-/SAN/medic/TFOW/reviewer_data/experiments/mimic3_7d /SAN/medic/TFOW/reviewer_data/experiments/mimic2_centred_7d_sfv2}"
COINS="${COINS:-btc eth sol}"
TASKS="${TASKS:-16-18}"
STAGES="${STAGES:-train genuine sf}"
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
M4_MEMORY_RANGE="${M4_MEMORY_RANGE:-1e-6+100}"
# M4_MEMORY_START: the memory every emitter starts from, seconds; 0 (default) = the mean time
# between two arrivals of its type on the training days.  Give another EXP with another start.
M4_MEMORY_START="${M4_MEMORY_START:-0}"
JOBNAME="${JOBNAME:-m4}"
EXTRA_VARS="${EXTRA_VARS:-}"
if [ "${SMOKE:-0}" = "1" ]; then
  EXP="/SAN/medic/TFOW/reviewer_data/experiments/_smoke_mimic4"
  LOGS="/SAN/medic/TFOW/reviewer_data/logs/_smoke_mimic4"
  COINS="${SMOKE_COINS:-sol}"; TASKS=16; JOBNAME="m4smoke"
  EXTRA_VARS="EPOCHS=1,ROLLOUT_DURATION=120,BURN=30${EXTRA_VARS:+,$EXTRA_VARS}"
  export OVERWRITE=1
fi
for f in scripts/ss2p2i_book.sh scripts/run_mimic2.sh scripts/mimic2_report.py scripts/ss2p2i_finish.sh scripts/final_report.py \
         volume_set_mtpp/models/mimic4_decoder.py volume_set_mtpp/evaluation/stylized_facts.py tests/test_mimic4.py; do
  [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
done
grep -q "class Mimic4Decoder" "$REPO/volume_set_mtpp/models/mimic4_decoder.py" \
  || { echo "$REPO has no Mimic4Decoder"; exit 1; }
grep -q "'mimic4'" "$REPO/volume_set_mtpp/training/train.py" \
  || { echo "$REPO/volume_set_mtpp/training/train.py does not know --decoder-type mimic4"; exit 1; }
grep -q "decoder_type == 'mimic4'" "$REPO/volume_set_mtpp/models/volume_set_mtpp.py" \
  || { echo "$REPO/volume_set_mtpp/models/volume_set_mtpp.py does not build the mimic4 decoder"; exit 1; }
grep -q "ARMS=(.*mimic2 mimic3 mimic4" "$REPO/scripts/ss2p2i_book.sh" \
  || { echo "$REPO/scripts/ss2p2i_book.sh has no arm mimic4"; exit 1; }
grep -q "mimic4) TASKS" "$REPO/scripts/run_mimic2.sh" \
  || { echo "$REPO/scripts/run_mimic2.sh does not take MODEL=mimic4"; exit 1; }
grep -q "def simulate_stream_mimic4" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO/volume_set_mtpp/evaluation/stylized_facts.py has no sampler for mimic4"; exit 1; }
grep -q "FACTS within sequences of" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO holds the old stylized_facts.py (no facts inside sequences)"; exit 1; }
grep -q "mimic4" "$REPO/scripts/mimic2_report.py" \
  || { echo "$REPO/scripts/mimic2_report.py does not print the diagnostics of mimic4"; exit 1; }
for cr in $COMPARE; do
  for c in $COINS; do
    [ -d "$cr/$c" ] || { echo "comparison run $cr has no folder for $c (COMPARE= switches the comparison off)"; exit 1; }
  done
done

COINS="$COINS" TASKS="$TASKS" STAGES="$STAGES" EXP="$EXP" LOGS="$LOGS" REPO="$REPO" FIRST_DAY="$FIRST_DAY" NDAYS="$NDAYS" \
  M4_MEMORY_RANGE="$M4_MEMORY_RANGE" M4_MEMORY_START="$M4_MEMORY_START" MODEL=mimic4 FIELD_TRACE=0 COMPARE="$COMPARE" JOBNAME="$JOBNAME" EXTRA_VARS="$EXTRA_VARS" \
  DRYRUN="${DRYRUN:-0}" bash "$REPO/scripts/run_mimic2.sh"
echo
echo "mimic4 result:   $EXP/ALL_REPORTS.txt"
echo "compared with:   ${COMPARE:-nothing}"
