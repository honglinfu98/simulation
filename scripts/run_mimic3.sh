#!/usr/bin/env bash
# SINGLE ENTRY POINT for the evaluation of mimic3, requested 2026-12-03
# ("launch the reference model with the textbook state after a click, and call
# the model mimic3 ... in the same setting as mimic2_centred_7d on HPC, so that
# we can compare the results").  Run on the login node:
#
#   bash /SAN/medic/TFOW/reviewer_data/code/mimic3/scripts/run_mimic3.sh
#
# mimic3 = the mimic2 decoder (volume_set_mtpp/models/mimic2_decoder.py) with
#   M6c  centred jumps in the channel and in the background modes,
#   M3h  the reference amplitude in the type rates,
#        rate_e = kappa s [((l_e.psi)^2 + 2 beta_e l_e.psi)/(1 + |psi|^2) + beta_e^2],
#        sum_e beta_e l_e = 0,
#   M6h  the state after a click of homodyne counting, Psi <- (L_e + beta_e) Psi,
#        i.e. psi <- psi / (1 + l_e.psi / beta_e), before the centred jump is added.
# It is train.py --decoder-type mimic3 (arm mimic3 of ss2p2i_book.sh, tasks
# 13-15 = training seeds 1-3); task folders and result files are mimic3-s<seed>.
#
# Setting: that of experiments/mimic2_centred_7d (2026-11-30, run_mimic2.sh):
# BTC / ETH / SOL, the 7 days from 2026-10-08 of the Coinbase book-rule events
# split 5 / 1 / 1, 68 types, memories 1 us .. 100 s for channel and background,
# 2 backbone layers of width 64, windows of 1024 arrivals, 64 lanes, 12 epochs,
# AdamW 2e-3, 3 training seeds, streaming prediction metrics on the test day
# (32 lanes), rate calibration on the validation day, 3 rollout seeds of
# 32 x 600 s in one batch after a 900 s burn-in, Ogata thinning, field trace.
# The model is the only thing that differs from that run.
#
# The rollouts are scored with the rewritten stylized_facts.py (every fact
# inside the 600 s sequences), so the run to compare with is
# experiments/mimic2_centred_7d_sfv2: the nine checkpoints of mimic2_centred_7d
# scored with that script.  Its rows (model "mimic2") are printed in the tables
# of every coin beside mimic3's, and its standard tables below them.  Results:
# experiments/mimic3_7d/ALL_REPORTS.txt, which ends with "TASKS_OK n of 9".
#
#   COINS="sol"            one coin only
#   TASKS=13               one training seed only (13, 14, 15 = seeds 1, 2, 3)
#   STAGES="genuine sf"    only these stages, on the checkpoints that exist
#   SMOKE=1                a short test of every stage: one coin (SOL), seed 1, 1 epoch,
#                          120 s rollouts after a 30 s burn-in, in experiments/_smoke_mimic3
#   DRYRUN=1               print the qsub lines, submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/mimic3}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic3_7d}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/mimic3}"
COMPARE="${COMPARE-/SAN/medic/TFOW/reviewer_data/experiments/mimic2_centred_7d_sfv2}"
COINS="${COINS:-btc eth sol}"
TASKS="${TASKS:-13-15}"
STAGES="${STAGES:-train genuine sf}"
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
M2_MEMORIES="${M2_MEMORIES:-1e-6+1e-5+1e-4+1e-3+1e-2+1e-1+1+10+100}"
JOBNAME="${JOBNAME:-m3}"
EXTRA_VARS="${EXTRA_VARS:-}"
if [ "${SMOKE:-0}" = "1" ]; then
  EXP="/SAN/medic/TFOW/reviewer_data/experiments/_smoke_mimic3"
  LOGS="/SAN/medic/TFOW/reviewer_data/logs/_smoke_mimic3"
  COINS="${SMOKE_COINS:-sol}"; TASKS=13; JOBNAME="m3smoke"
  EXTRA_VARS="EPOCHS=1,ROLLOUT_DURATION=120,BURN=30${EXTRA_VARS:+,$EXTRA_VARS}"
  export OVERWRITE=1
fi
for f in scripts/ss2p2i_book.sh scripts/run_mimic2.sh scripts/mimic2_report.py scripts/mimic2_field_trace.py \
         volume_set_mtpp/models/mimic2_decoder.py volume_set_mtpp/evaluation/stylized_facts.py tests/test_mimic2.py; do
  [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
done
grep -q "def _click_factor" "$REPO/volume_set_mtpp/models/mimic2_decoder.py" \
  || { echo "$REPO has no click rule (M6h) in mimic2_decoder.py"; exit 1; }
grep -q "'mimic3'" "$REPO/volume_set_mtpp/training/train.py" \
  || { echo "$REPO/volume_set_mtpp/training/train.py does not know --decoder-type mimic3"; exit 1; }
grep -q "ARMS=(.*mimic2 mimic3" "$REPO/scripts/ss2p2i_book.sh" \
  || { echo "$REPO/scripts/ss2p2i_book.sh has no arm mimic3"; exit 1; }
grep -q 'MODEL="${MODEL:-mimic2}"' "$REPO/scripts/run_mimic2.sh" \
  || { echo "$REPO/scripts/run_mimic2.sh does not take MODEL"; exit 1; }
grep -q "FACTS within sequences of" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO holds the old stylized_facts.py (no facts inside sequences)"; exit 1; }
grep -q "MODEL_DIRS" "$REPO/scripts/mimic2_report.py" \
  || { echo "$REPO/scripts/mimic2_report.py does not read mimic3 task folders"; exit 1; }
if [ -n "$COMPARE" ]; then
  for c in $COINS; do
    [ -d "$COMPARE/$c" ] || { echo "comparison run $COMPARE has no folder for $c (COMPARE= switches the comparison off)"; exit 1; }
  done
fi

COINS="$COINS" TASKS="$TASKS" STAGES="$STAGES" EXP="$EXP" LOGS="$LOGS" REPO="$REPO" FIRST_DAY="$FIRST_DAY" NDAYS="$NDAYS" \
  M2_MEMORIES="$M2_MEMORIES" MODEL=mimic3 FIELD_TRACE=1 COMPARE="$COMPARE" JOBNAME="$JOBNAME" EXTRA_VARS="$EXTRA_VARS" \
  DRYRUN="${DRYRUN:-0}" bash "$REPO/scripts/run_mimic2.sh"
echo
echo "mimic3 result:   $EXP/ALL_REPORTS.txt"
echo "compared with:   ${COMPARE:-nothing}"
