#!/usr/bin/env bash
# SINGLE ENTRY POINT for the evaluation of mimic6, the model requested on
# 2026-12-14 ("Let's build the mimic6 model as such: colour = type.  There are
# 68 detectors.  Type is decoded at the source.  Sorter is fixed prism.  After
# an event a, each colour c gets J[c, a].  Type b reacts to a through J[b, a]:
# any 68x68 pattern.  Interference between all types.  A click changes the
# whole field.  Help me decide the best settings of reference and memories").
# Run on the login node:
#
#   bash /SAN/medic/TFOW/reviewer_data/code/mimic6/scripts/run_mimic6.sh
#
# mimic6 = colour = type (volume_set_mtpp/models/mimic6_decoder.py, rules C1-C8):
#   one light (one emitter, with a gain s as in mimic3) of 68 colours; a photon
#   carries its type as its colour; the sorter is a prism, so detector c reads
#   the light of colour c alone, A_c = sum_m sqrt(gamma_m) psi_cm;
#   reference: one amplitude beta_c per colour.  Behind a prism the 68 outputs
#   are independent, so the balanced arrangement of mimic3 has only beta = 0;
#   the references therefore move the ground amplitude between arrivals (C4);
#   memories: every colour has all the memories of mimic3 (1 us .. 100 s).  The
#   memories of a colour share the colour's one output, which makes them
#   overlap: E = sum_c psi_c^T S psi_c, S_mn = 2 sqrt(omega_m omega_n) / (omega_m + omega_n);
#   type rates  rate_c = kappa s [(A_c + beta_c g)^2 + beta_c^2 E] / (g^2 + E)   (C2);
#   click of detector e: g <- g + A_e / beta_e, every colour divided by the same
#   number (C6); feedback: centred kicks from the tables a, c [68, 68, 9] (C7).
# It is train.py --decoder-type mimic6 (arm mimic6 of ss2p2i_book.sh, tasks
# 22-24 = training seeds 1-3); task folders and result files are mimic6-s<seed>.
#
# Setting: that of experiments/mimic3_7d and mimic5_7d: BTC / ETH / SOL, the 7
# days from 2026-10-08 of the Coinbase book-rule events split 5 / 1 / 1, 68
# types, 2 backbone layers of width 64, windows of 1024 arrivals, 64 lanes, 12
# epochs, AdamW 2e-3, 3 training seeds, streaming prediction metrics on the
# test day (32 lanes), rate calibration on the validation day, 3 rollout seeds
# of 32 x 600 s in one batch after a 900 s burn-in, Ogata thinning, facts
# inside the 600 s sequences.  No field trace (it reads the mimic2 decoder).
#
# Compared with (rows in the tables of every coin, standard tables below):
#   experiments/mimic5_7d              mimic5
#   experiments/mimic3_7d              mimic3
# Results: experiments/mimic6_7d/ALL_REPORTS.txt, which ends with "TASKS_OK n of 9".
#
#   COINS="sol"            one coin only
#   TASKS=22               one training seed only (22, 23, 24 = seeds 1, 2, 3)
#   STAGES="genuine sf"    only these stages, on the checkpoints that exist
#   M6_MEMORIES="1e-2"     other memories for every colour ('+' between values; one value =
#                          one memory per colour)
#   M6_CLICK=0             no state after a click (the kicks only), for a comparison
#   SMOKE=1                a short test of every stage: one coin (SOL), seed 1, 1 epoch,
#                          120 s rollouts after a 30 s burn-in, in experiments/_smoke_mimic6
#   DRYRUN=1               print the qsub lines, submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/mimic6}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic6_7d}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/mimic6}"
COMPARE="${COMPARE-/SAN/medic/TFOW/reviewer_data/experiments/mimic5_7d /SAN/medic/TFOW/reviewer_data/experiments/mimic3_7d}"
COINS="${COINS:-btc eth sol}"
TASKS="${TASKS:-22-24}"
STAGES="${STAGES:-train genuine sf}"
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
M6_MEMORIES="${M6_MEMORIES:-1e-6+1e-5+1e-4+1e-3+1e-2+1e-1+1+10+100}"
M6_CLICK="${M6_CLICK:-1}"
JOBNAME="${JOBNAME:-m6}"
EXTRA_VARS="${EXTRA_VARS:-}"
if [ "${SMOKE:-0}" = "1" ]; then
  EXP="/SAN/medic/TFOW/reviewer_data/experiments/_smoke_mimic6"
  LOGS="/SAN/medic/TFOW/reviewer_data/logs/_smoke_mimic6"
  COINS="${SMOKE_COINS:-sol}"; TASKS=22; JOBNAME="m6smoke"
  EXTRA_VARS="EPOCHS=1,ROLLOUT_DURATION=120,BURN=30${EXTRA_VARS:+,$EXTRA_VARS}"
  export OVERWRITE=1
fi
for f in scripts/ss2p2i_book.sh scripts/run_mimic2.sh scripts/mimic2_report.py scripts/ss2p2i_finish.sh scripts/final_report.py \
         volume_set_mtpp/models/mimic6_decoder.py volume_set_mtpp/evaluation/stylized_facts.py tests/test_mimic6.py; do
  [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
done
grep -q "'mimic6'" "$REPO/volume_set_mtpp/training/train.py" \
  || { echo "$REPO/volume_set_mtpp/training/train.py does not know --decoder-type mimic6"; exit 1; }
grep -q "decoder_type == 'mimic6'" "$REPO/volume_set_mtpp/models/volume_set_mtpp.py" \
  || { echo "$REPO/volume_set_mtpp/models/volume_set_mtpp.py does not build the mimic6 decoder"; exit 1; }
grep -q "ARMS=(.*mimic6" "$REPO/scripts/ss2p2i_book.sh" \
  || { echo "$REPO/scripts/ss2p2i_book.sh has no arm mimic6"; exit 1; }
grep -q "mimic6) TASKS" "$REPO/scripts/run_mimic2.sh" \
  || { echo "$REPO/scripts/run_mimic2.sh does not take MODEL=mimic6"; exit 1; }
grep -q "def simulate_stream_mimic6" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO/volume_set_mtpp/evaluation/stylized_facts.py has no sampler for mimic6"; exit 1; }
grep -q "FACTS within sequences of" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO holds the old stylized_facts.py (no facts inside sequences)"; exit 1; }
grep -q "def print_mimic6" "$REPO/scripts/mimic2_report.py" \
  || { echo "$REPO/scripts/mimic2_report.py does not print the diagnostics of mimic6"; exit 1; }
for cr in $COMPARE; do
  for c in $COINS; do
    [ -d "$cr/$c" ] || { echo "comparison run $cr has no folder for $c (COMPARE= switches the comparison off)"; exit 1; }
  done
done

COINS="$COINS" TASKS="$TASKS" STAGES="$STAGES" EXP="$EXP" LOGS="$LOGS" REPO="$REPO" FIRST_DAY="$FIRST_DAY" NDAYS="$NDAYS" \
  M6_MEMORIES="$M6_MEMORIES" M6_CLICK="$M6_CLICK" MODEL=mimic6 FIELD_TRACE=0 COMPARE="$COMPARE" JOBNAME="$JOBNAME" \
  EXTRA_VARS="$EXTRA_VARS" DRYRUN="${DRYRUN:-0}" bash "$REPO/scripts/run_mimic2.sh"
echo
echo "mimic6 result:   $EXP/ALL_REPORTS.txt"
echo "compared with:   ${COMPARE:-nothing}"
