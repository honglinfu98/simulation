#!/usr/bin/env bash
# SINGLE ENTRY POINT for the evaluation of mimic5, requested 2026-12-11
# ("Work on mimic3.  Each event type should be its own detector, and the 68
# detectors should look at one shared light ... Work on the sorter.  Use more
# modes and tie the sorter to the structure of the types ... Launch the
# experiment on HPC with the same experiment setting as the mimic3 and call the
# model mimic5").  Run on the login node:
#
#   bash /SAN/medic/TFOW/reviewer_data/code/mimic5/scripts/run_mimic5.sh
#
# mimic5 = mimic3 with the sorter tied to the two sides of the book.  The
# arrangement is mimic3's: ONE light (the field psi, shared by all types) and
# 68 detectors, one per event type; the type of an arrival is the detector that
# clicked.  The sorter is the frame Q that sends the light to the detectors.
# In mimic3 it is a free orthonormal frame [68, 18].  In mimic5 (rules S1-S4 of
# volume_set_mtpp/models/mimic2_decoder.py):
#   S1  the 68 types are 34 bid / ask pairs (b, k), (a, k) of the same kind and level;
#   S2  every mode j is even (sigma_j = +1) or odd (sigma_j = -1) under the exchange
#       of the two sides: Q[(b,k),j] = q_kj / sqrt(2), Q[(a,k),j] = sigma_j q_kj / sqrt(2),
#       the even columns of q [34, n] orthonormal and the odd ones orthonormal;
#   S3  the two types of a pair share one reference amplitude, beta_(b,k) = beta_(a,k),
#       orthogonal to the even columns of q, so sum_e beta_e l_e = 0 as in mimic3
#       (a pair is a balanced homodyne detector for the odd field);
#   S4  every memory carries an even and an odd mode, in the channel and in the
#       background: 36 modes for the nine memories, where mimic3 has 18.
# Everything else is mimic3: centred jumps (M6c), type rates
#   rate_e = kappa s [((l_e.psi)^2 + 2 beta_e l_e.psi)/(1 + |psi|^2) + beta_e^2]   (M3h),
# and the click psi <- psi / (1 + l_e.psi / beta_e) before the centred jump (M6h).
# It is train.py --decoder-type mimic5 (arm mimic5 of ss2p2i_book.sh, tasks
# 19-21 = training seeds 1-3); task folders and result files are mimic5-s<seed>.
#
# Setting: that of experiments/mimic3_7d (2026-12-03, run_mimic3.sh): BTC / ETH
# / SOL, the 7 days from 2026-10-08 of the Coinbase book-rule events split
# 5 / 1 / 1, 68 types, memories 1 us .. 100 s, 2 backbone layers of width 64,
# windows of 1024 arrivals, 64 lanes, 12 epochs, AdamW 2e-3, 3 training seeds,
# streaming prediction metrics on the test day (32 lanes), rate calibration on
# the validation day, 3 rollout seeds of 32 x 600 s in one batch after a 900 s
# burn-in, Ogata thinning, field trace, facts inside the 600 s sequences.  The
# model is the only thing that differs from that run.
#
# Compared with (rows in the tables of every coin, standard tables below):
#   experiments/mimic3_7d              mimic3
#   experiments/mimic2_centred_7d_sfv2 centred mimic2 (dark counts)
# Results: experiments/mimic5_7d/ALL_REPORTS.txt, which ends with "TASKS_OK n of 9".
#
#   COINS="sol"            one coin only
#   TASKS=19               one training seed only (19, 20, 21 = seeds 1, 2, 3)
#   STAGES="genuine sf"    only these stages, on the checkpoints that exist
#   SMOKE=1                a short test of every stage: one coin (SOL), seed 1, 1 epoch,
#                          120 s rollouts after a 30 s burn-in, in experiments/_smoke_mimic5
#   DRYRUN=1               print the qsub lines, submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/mimic5}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic5_7d}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/mimic5}"
COMPARE="${COMPARE-/SAN/medic/TFOW/reviewer_data/experiments/mimic3_7d /SAN/medic/TFOW/reviewer_data/experiments/mimic2_centred_7d_sfv2}"
COINS="${COINS:-btc eth sol}"
TASKS="${TASKS:-19-21}"
STAGES="${STAGES:-train genuine sf}"
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
M2_MEMORIES="${M2_MEMORIES:-1e-6+1e-5+1e-4+1e-3+1e-2+1e-1+1+10+100}"
JOBNAME="${JOBNAME:-m5}"
EXTRA_VARS="${EXTRA_VARS:-}"
if [ "${SMOKE:-0}" = "1" ]; then
  EXP="/SAN/medic/TFOW/reviewer_data/experiments/_smoke_mimic5"
  LOGS="/SAN/medic/TFOW/reviewer_data/logs/_smoke_mimic5"
  COINS="${SMOKE_COINS:-sol}"; TASKS=19; JOBNAME="m5smoke"
  EXTRA_VARS="EPOCHS=1,ROLLOUT_DURATION=120,BURN=30${EXTRA_VARS:+,$EXTRA_VARS}"
  export OVERWRITE=1
fi
for f in scripts/ss2p2i_book.sh scripts/run_mimic2.sh scripts/mimic2_report.py scripts/mimic2_field_trace.py \
         scripts/ss2p2i_finish.sh scripts/final_report.py \
         volume_set_mtpp/models/mimic2_decoder.py volume_set_mtpp/evaluation/stylized_facts.py tests/test_mimic2.py; do
  [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
done
grep -q "def _pair_frame" "$REPO/volume_set_mtpp/models/mimic2_decoder.py" \
  || { echo "$REPO has no sorter 'sides' (S1-S4) in mimic2_decoder.py"; exit 1; }
grep -q "'mimic5'" "$REPO/volume_set_mtpp/training/train.py" \
  || { echo "$REPO/volume_set_mtpp/training/train.py does not know --decoder-type mimic5"; exit 1; }
grep -q "mimic2_sorter" "$REPO/volume_set_mtpp/models/volume_set_mtpp.py" \
  || { echo "$REPO/volume_set_mtpp/models/volume_set_mtpp.py does not pass the sorter to the decoder"; exit 1; }
grep -q "ARMS=(.*mimic5" "$REPO/scripts/ss2p2i_book.sh" \
  || { echo "$REPO/scripts/ss2p2i_book.sh has no arm mimic5"; exit 1; }
grep -q "mimic5) TASKS" "$REPO/scripts/run_mimic2.sh" \
  || { echo "$REPO/scripts/run_mimic2.sh does not take MODEL=mimic5"; exit 1; }
grep -q "def test_sides_sorter" "$REPO/tests/test_mimic2.py" \
  || { echo "$REPO/tests/test_mimic2.py has no tests of the sorter 'sides'"; exit 1; }
grep -q "FACTS within sequences of" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO holds the old stylized_facts.py (no facts inside sequences)"; exit 1; }
for cr in $COMPARE; do
  for c in $COINS; do
    [ -d "$cr/$c" ] || { echo "comparison run $cr has no folder for $c (COMPARE= switches the comparison off)"; exit 1; }
  done
done

COINS="$COINS" TASKS="$TASKS" STAGES="$STAGES" EXP="$EXP" LOGS="$LOGS" REPO="$REPO" FIRST_DAY="$FIRST_DAY" NDAYS="$NDAYS" \
  M2_MEMORIES="$M2_MEMORIES" MODEL=mimic5 FIELD_TRACE=1 COMPARE="$COMPARE" JOBNAME="$JOBNAME" EXTRA_VARS="$EXTRA_VARS" \
  DRYRUN="${DRYRUN:-0}" bash "$REPO/scripts/run_mimic2.sh"
echo
echo "mimic5 result:   $EXP/ALL_REPORTS.txt"
echo "compared with:   ${COMPARE:-nothing}"
