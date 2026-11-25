#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N ss2p2i
#$ -l h_rt=36:00:00
#$ -l tmem=32G
#$ -l gpu=true
#$ -l gpu_type=!(gtx1080|rtx2080)
#$ -l h=!hoots*
#$ -pe gpu 1
#$ -R y
#$ -t 1-9
set -o pipefail

# SS2P2 WITH AN INTERFERENCE CHANNEL on Coinbase, 7 days (Jan 2026).
# Method: iclr_review/SS2P2_interference_method.pdf, Sections 3.4-3.10.
# Code:   volume_set_mtpp/models/ss2p2i_decoder.py (+ tests/test_ss2p2i.py).
#
# Three arms x 3 training seeds x 3 rollout seeds, one coin (default eth):
#   intf-base  SS2P2, no channel (q = 0), under the SAME new training as the
#              other two arms -- separates the channel from the training changes
#   intf-twin  channel read as its self terms only (sum_r D_r), Section 3.10
#   intf-full  channel read as ||Z||^2 (self + cross terms), the method
# Task map: t 1-3 -> intf-base s1-3, t 4-6 -> intf-twin s1-3, t 7-9 -> intf-full s1-3.
#   e.g. rerun the method only:  qsub -t 7-9 scripts/ss2p2i_cbse.sh
#
# What is the same as multi_asset_cbse.sh (the paper's ss2p2-full arm): data,
# tensor cache, split (each day cut 70/15/15), 62-type vocabulary, backbone
# (2 layers, H = 64), embeddings, AdamW lr 2e-3 / wd 1e-6, batch 64 lanes,
# windows of 1024 arrivals with truncated BPTT, 12 epochs, best-validation
# checkpoint, streaming prediction metrics, val-split rate calibration with a
# full-scale check, 32 x 600 s rollouts, equal-duration real segments.
#
# What is new, in ALL three arms:
#   - cap z_max = 14 (was 6)
#   - compensator by per-gap quadrature: 8 log-spaced Gauss-Legendre nodes in
#     training, 32 in validation (was the right-endpoint rule)
#   - query path = event path between events (consistent_query_path), so the
#     quadrature nodes, the thinning proposals and log lambda at an arrival
#     are one function of the state
#   - log lambda summed over every arrival, typed or not (Eq. 1)
#   - validation and test loss with carried state, one lane per day slice
#     (was a cold start per 1024-arrival window, ~25 s)
#   - simulation by exact thinning with no cap on proposals per gap, also for
#     the calibration probes; rollouts start from a state carried over 16
#     extra real windows, then run free for a 900 s burn-in that is discarded
#     (a state inherited from real history relaxes over several memories;
#     measured without a burn-in, that relaxation is a rate trend and inflates
#     long-scale count dispersion)
#   - rate calibration is run once per checkpoint (rollout seed 1) and reused
#     for the other rollout seeds: its probes use fixed seeds, so the old
#     per-seed recalibration recomputed the same constant
# intf-full additionally gets one rollout with its trained channel read as
# self terms only (same checkpoint, cross terms switched off): sf_selfread_r1.
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/ss2p2i}"
COIN="${COIN:-eth}"
DATA="${DATA:-/SAN/medic/TFOW/data/events/cbse_${COIN}_7d}"
MAXFILES="${MAXFILES:-7}"
CACHE="${CACHE:-$DATA/.tensor_cache_eval}"
EPOCHS="${EPOCHS:-12}"
SEQ="${SEQ:-1024}"; STRIDE="${STRIDE:-$SEQ}"
BATCH="${BATCH:-64}"
ROOT="${ROOT:-/SAN/medic/TFOW/reviewer_data/experiments/ss2p2i_cbse/$COIN}"
ROLLOUT_SEEDS="${ROLLOUT_SEEDS:-1 2 3}"
ROLLOUT_DURATION="${ROLLOUT_DURATION:-600}"
ROLLOUT_SEQS="${ROLLOUT_SEQS:-32}"
SF_BATCH="${SF_BATCH:-256}"
WARM="${WARM:-16}"
BURN="${BURN:-900}"
ZMAX="${ZMAX:-14.0}"
MEMORIES="${MEMORIES:-2,20,200}"
Q0="${Q0:-0.06}"
DEVICE="${DEVICE:-cuda}"
HIDDEN="${HIDDEN:-64}"

ARMS=(intf-base intf-twin intf-full)
T="${SGE_TASK_ID:-1}"
case "$T" in ''|*[!0-9]*) T=1 ;; esac          # non-array submissions set SGE_TASK_ID=undefined
AI=$(( (T - 1) / 3 ))
SEED=$(( (T - 1) % 3 + 1 ))
ARM="${ARMS[$AI]}"
NEW="--compensator quadrature --quad-nodes 8 --quad-nodes-eval 32 --stateful-val --count-untyped"
case "$ARM" in
  intf-base) EXTRA="--decoder-type ss2p2 --consistent-query" ;;
  intf-twin) EXTRA="--decoder-type ss2p2i --intf-mode self --intf-memories $MEMORIES --intf-q0 $Q0" ;;
  intf-full) EXTRA="--decoder-type ss2p2i --intf-mode full --intf-memories $MEMORIES --intf-q0 $Q0" ;;
  *) echo "bad task id $T"; exit 2 ;;
esac
EXTRA="$EXTRA --s2p2-layers 2 --ss2p2-wnorm-cap $ZMAX --target-rate -1 --tbptt --s2p2-scan $NEW"
TAG="${ARM}-s${SEED}"
SF_COMMON="--sampler thinning-exact --calibrate-sampler thinning-exact --warm-windows $WARM --burn-in $BURN --context-mode carried --match-durations"
SF_CAL="--calibrate-rate -1 --calibrate-split val --calibrate-probe-duration $ROLLOUT_DURATION --calibrate-final-tol 0.15"

cd "$REPO" || { echo "REPO_NOT_VISIBLE $REPO on $(hostname)"; exit 1; }
[ -d "$DATA" ] || { echo "SAN_NOT_VISIBLE $DATA on $(hostname)"; exit 1; }
if [ "${NO_ENV:-0}" != "1" ]; then
  source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
  source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
fi
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
B="$ROOT/$TAG"
CKPT="$B/train/best_model.pt"
# RESUME=1: keep the checkpoint + prediction json, redo only the simulation stages.
if [ "${RESUME:-0}" = "1" ] && [ -s "$CKPT" ]; then
  rm -rf "$B"/sf_r* "$B"/sf_selfread_r*
else
  rm -rf "$B"
fi
mkdir -p "$B"; ML="$B/master.log"
log(){ echo "$@" | tee -a "$ML"; }
fail(){ log "DONE $(date) STATUS=1 stage=$1 rc=$2 BASE=$B"; exit 1; }
log "START $(date) COIN=$COIN TAG=$TAG host=$(hostname) job=${JOB_ID:-local}.${T} RESUME=${RESUME:-0}"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tee -a "$ML"
log "CODE $(cat "$REPO/DEPLOYED_FROM" 2>/dev/null || echo 'working tree')"

if [ "${RUN_TESTS:-0}" = "1" ]; then
  log "TESTS $(date)"
  python3 -u tests/test_ss2p2i.py > "$B/tests.log" 2>&1; TEST_RC=$?
  tail -3 "$B/tests.log" | tee -a "$ML"
  [ "$TEST_RC" -eq 0 ] || fail tests "$TEST_RC"
fi

if [ "${RESUME:-0}" = "1" ] && [ -s "$CKPT" ] && [ -s "$B/genuine_${TAG}.json" ]; then
  log "RESUME: reusing checkpoint + genuine json; redoing SF only"
else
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
grep -E "Target rate|Interference channel|Rate ceiling|Compensator|Stateful validation:" "$B/train.log" | tee -a "$ML"
grep -E "Average (train|validation) loss|CHANNEL\[" "$B/train.log" | tail -4 | tee -a "$ML"

log "GENUINE-STREAMING $(date)"
python3 -u -m volume_set_mtpp.evaluation.genuine_eval --checkpoint "$CKPT" --data-dir "$DATA" --max-files "$MAXFILES" --cache-dir "$CACHE" \
  --seq-length "$SEQ" --stride "$STRIDE" --batch-size "$BATCH" --device "$DEVICE" --label "$TAG" \
  --streaming --dt-horizon 60 --dt-grid-points 32 --output "$B/genuine_${TAG}.json" 2>&1 | tail -30 | tee -a "$ML"
GEN_RC=$?
{ [ "$GEN_RC" -eq 0 ] && [ -s "$B/genuine_${TAG}.json" ]; } || fail genuine "$GEN_RC"
fi

sf_run(){   # sf_run <outdir> <rollout seed> <extra flags...>
  local out="$1" r="$2"; shift 2
  mkdir -p "$out"
  python3 -u -m volume_set_mtpp.evaluation.stylized_facts --data-dir "$DATA" --max-files "$MAXFILES" --cache-dir "$CACHE" \
    --checkpoint "$CKPT" --label "$TAG" --output-dir "$out" --device "$DEVICE" $SF_COMMON "$@" \
    --seq-length "$SEQ" --stride "$STRIDE" --batch-size "$SF_BATCH" --rollout-duration "$ROLLOUT_DURATION" \
    --rollout-sequences "$ROLLOUT_SEQS" --rollout-seed "$r" --bucket-seconds 1.0 --max-real-windows 4096 > "$out.log" 2>&1
  local rc=$?
  grep -E "CONTEXT_MODE|WARM_START|CALIBRAT|CAL_VERIFY|CAL_TRANSFER|THINNING_EXACT|INTF_MODE|FIXED_K|SIM events" "$out.log" | cut -c1-600 | tee -a "$ML"
  { [ "$rc" -eq 0 ] && [ -s "$out/stylized_facts_${TAG}.json" ]; } || return 1
  return 0
}
kappa_of(){ python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['rate_scale_k'])" "$1"; }

KAPPA=""
for R in $ROLLOUT_SEEDS; do
  log "SF $(date) rollout_seed=$R"
  if [ -z "$KAPPA" ]; then
    sf_run "$B/sf_r$R" "$R" $SF_CAL || { tail -25 "$B/sf_r$R.log" | tee -a "$ML"; fail "sf_r$R" 1; }
    KAPPA="$(kappa_of "$B/sf_r$R/stylized_facts_${TAG}.json")" || fail "kappa_r$R" 1
    log "KAPPA=$KAPPA (calibrated once on the val split; reused for the other rollout seeds)"
  else
    sf_run "$B/sf_r$R" "$R" --fixed-k "$KAPPA" || { tail -25 "$B/sf_r$R.log" | tee -a "$ML"; fail "sf_r$R" 1; }
  fi
done

if [ "$ARM" = "intf-full" ] && [ "${SELFREAD:-1}" = "1" ]; then
  # Same checkpoint, cross terms switched off (channel read as sum_r D_r),
  # recalibrated to the same val rate.  Extra measurement: never fails the task.
  log "SF-SELFREAD $(date) rollout_seed=1"
  sf_run "$B/sf_selfread_r1" 1 --intf-mode self $SF_CAL \
    || { tail -15 "$B/sf_selfread_r1.log" | tee -a "$ML"; log "SELFREAD_FAILED (not fatal)"; }
fi
log "DONE $(date) STATUS=0 COIN=$COIN BASE=$B"
