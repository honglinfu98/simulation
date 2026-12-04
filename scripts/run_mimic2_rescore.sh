#!/usr/bin/env bash
# SINGLE ENTRY POINT for the rerun of the centred mimic2 evaluation with the
# rewritten volume_set_mtpp/evaluation/stylized_facts.py, requested 2026-12-02
# ("rerun the mimic2 experiments with the latest evaluation stylized_facts.py
# using the same specifications as the last experiment").  Run on the login node:
#
#   bash /SAN/medic/TFOW/reviewer_data/code/mimic2_sfv2/scripts/run_mimic2_rescore.sh
#
# The last experiment is experiments/mimic2_centred_7d (2026-11-30): centred
# mimic2 (M6c), BTC / ETH / SOL, 7 days from 2026-10-08 split 5 / 1 / 1, 68
# types, memories 1 us .. 100 s, 3 training seeds.  Its nine checkpoints are
# NOT retrained (the user's choice): the evaluation script is the only thing
# that changed, so every difference from the old report is due to it.  Each
# task folder of the new experiment gets a copy of train/ (checkpoint, config),
# of the prediction metrics and of the train and genuine stage logs of the
# source task, and only the rollout stage runs again, with the settings of the
# source experiment (run_mimic2.sh, STAGES=sf): rate calibration on the
# validation day, 3 rollout seeds of 32 x 600 s in one batch after a 900 s
# burn-in, Ogata thinning, field trace.  Nothing in the source experiment is
# written.
#
# What the rewritten script changes in the result files (see its docstring):
# every fact is computed inside the 600 s sequences (real: all consecutive
# pieces of the test stream; pooled numbers under facts_*_pooled), the return
# proxy counts MO and every IS type, activity is arrivals per bucket.  The
# Fano table of REPORT.txt names its statistic; the physics_mimic rows of the
# BTC report were scored with the old script and are left out of that table.
# No "for comparison" section: the runs it would show hold pooled statistics.
#
#   COINS="sol"            one coin only
#   TASKS=10               one training seed only (10, 11, 12 = seeds 1, 2, 3)
#   OVERWRITE=1            needed when a task folder of EXP already holds rollouts
#   DRYRUN=1               print the qsub lines, copy and submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/mimic2_sfv2}"
SRC_EXP="${SRC_EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic2_centred_7d}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/mimic2_centred_7d_sfv2}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/mimic2_centred_sfv2}"
COINS="${COINS:-btc eth sol}"
TASKS="${TASKS:-10-12}"
FIRST_DAY="${FIRST_DAY:-2026-10-08}"
NDAYS="${NDAYS:-7}"
M2_MEMORIES="${M2_MEMORIES:-1e-6+1e-5+1e-4+1e-3+1e-2+1e-1+1+10+100}"
JOBNAME="${JOBNAME:-m2r}"
for f in scripts/ss2p2i_book.sh scripts/run_mimic2.sh scripts/mimic2_report.py scripts/mimic2_field_trace.py \
         volume_set_mtpp/evaluation/stylized_facts.py; do
  [ -f "$REPO/$f" ] || { echo "code snapshot $REPO has no $f"; exit 1; }
done
grep -q "FACTS within sequences of" "$REPO/volume_set_mtpp/evaluation/stylized_facts.py" \
  || { echo "$REPO holds the old stylized_facts.py (no facts inside sequences)"; exit 1; }
grep -q "left out of the Fano table" "$REPO/scripts/mimic2_report.py" \
  || { echo "$REPO/scripts/mimic2_report.py would mix pooled and within-sequence rows"; exit 1; }
[ "$EXP" != "$SRC_EXP" ] || { echo "EXP must differ from SRC_EXP: the source experiment is not rewritten"; exit 1; }

T0="${TASKS%-*}"; T1="${TASKS#*-}"
for COIN in $COINS; do
  for T in $(seq "$T0" "$T1"); do
    [ "$T" -ge 10 ] && [ "$T" -le 12 ] || { echo "task $T is not a mimic2 task (10, 11, 12)"; exit 1; }
    SEED=$(( (T - 1) % 3 + 1 ))
    S="$SRC_EXP/$COIN/mimic2-s$SEED"; D="$EXP/$COIN/mimic2-s$SEED"
    [ -s "$S/train/best_model.pt" ] || { echo "no checkpoint in $S"; exit 1; }
    grep -q '"mimic2_bg_centre": true' "$S/train/config.json" || { echo "$S is not a centred checkpoint"; exit 1; }
    for f in "genuine_mimic2-s$SEED.json" stage_train.log stage_genuine.log; do
      [ -s "$S/$f" ] || { echo "$S has no $f"; exit 1; }
    done
    if ls -d "$D"/sf_r[0-9]* > /dev/null 2>&1 && [ "${OVERWRITE:-0}" != "1" ]; then
      echo "$D already holds rollouts; the sf stage would delete them.  Use another EXP or OVERWRITE=1."; exit 1
    fi
  done
done

if [ "${DRYRUN:-0}" != "1" ]; then
  mkdir -p "$EXP" "$LOGS"
  for COIN in $COINS; do
    for T in $(seq "$T0" "$T1"); do
      SEED=$(( (T - 1) % 3 + 1 ))
      S="$SRC_EXP/$COIN/mimic2-s$SEED"; D="$EXP/$COIN/mimic2-s$SEED"
      mkdir -p "$D"
      [ -d "$D/train" ] || cp -a "$S/train" "$D/train"
      cmp -s "$S/train/best_model.pt" "$D/train/best_model.pt" || { echo "$D/train/best_model.pt differs from the source checkpoint"; exit 1; }
      for f in "genuine_mimic2-s$SEED.json" stage_train.log stage_genuine.log train.log tests.log; do
        [ -e "$S/$f" ] && cp -p "$S/$f" "$D/$f"
      done
      echo "$(date -u '+%Y-%m-%d %H:%M UTC') train/, prediction metrics and the train and genuine stage logs copied from $S (not retrained); rollout stage rerun with $REPO" > "$D/SOURCE.txt"
    done
  done
  echo "$(date -u '+%Y-%m-%d %H:%M UTC') rescoring of $SRC_EXP: checkpoints copied, rollout stage only, repo=$REPO coins=$COINS tasks=$TASKS" >> "$EXP/SUBMITTED.txt"
fi

COINS="$COINS" TASKS="$TASKS" STAGES="sf" EXP="$EXP" LOGS="$LOGS" REPO="$REPO" FIRST_DAY="$FIRST_DAY" NDAYS="$NDAYS" \
  M2_MEMORIES="$M2_MEMORIES" M2_BG_CENTRE=1 FIELD_TRACE=1 COMPARE="" JOBNAME="$JOBNAME" DRYRUN="${DRYRUN:-0}" \
  bash "$REPO/scripts/run_mimic2.sh"
echo
echo "source checkpoints: $SRC_EXP (unchanged)"
echo "result:             $EXP/ALL_REPORTS.txt"
