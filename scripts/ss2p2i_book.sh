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
ZMAX="${ZMAX:-6.0}"
MEMORIES="${MEMORIES:-0.0002,0.002,0.02}"; MEMORIES="${MEMORIES//+/,}"  # seconds
Q0="${Q0:-0.06}"
GRID_MIN="${GRID_MIN:-1e-5}"
GRID_PTS="${GRID_PTS:-64}"
DEVICE="${DEVICE:-cuda}"
HIDDEN="${HIDDEN:-64}"

ARMS=(intf-base intf-twin intf-full)
T="${SGE_TASK_ID:-1}"
case "$T" in ''|*[!0-9]*) T=1 ;; esac          # non-array submissions set SGE_TASK_ID=undefined
AI=$(( (T - 1) / 3 ))
SEED=$(( (T - 1) % 3 + 1 ))
ARM="${ARMS[$AI]}"
case "$ARM" in
  intf-base) EXTRA="--decoder-type ss2p2 --consistent-query --compensator quadrature --count-untyped" ;;
  intf-twin) EXTRA="--decoder-type ss2p2i --intf-mode self --intf-memories $MEMORIES --intf-q0 $Q0" ;;
  intf-full) EXTRA="--decoder-type ss2p2i --intf-mode full --intf-memories $MEMORIES --intf-q0 $Q0" ;;
  *) echo "bad task id $T"; exit 2 ;;
esac
EXTRA="$EXTRA --s2p2-layers 2 --ss2p2-wnorm-cap $ZMAX --target-rate -1 --tbptt --s2p2-scan --stateful-val"
EXTRA="$EXTRA --split-mode day --split-days $SPLIT_DAYS --event-schema $SCHEMA"
TAG="${ARM}-s${SEED}"
SF_COMMON="--sampler thinning-exact --calibrate-sampler thinning-exact --warm-windows $WARM --burn-in $BURN --context-mode carried --match-durations"
SF_CAL="--calibrate-rate -1 --calibrate-split val --calibrate-probe-duration $ROLLOUT_DURATION --calibrate-final-tol $CAL_TOL"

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
log "DATA $DATA ($(cat "$DATA/BUILD_INFO" 2>/dev/null | tr '\n' ' '))"

# Settings as train.py will resolve them, read from its own parser before any
# training.  The run requires the per-gap quadrature and log lambda over every
# arrival; for the ss2p2i arms both must come from the decoder's defaults.
SETTINGS=$(python3 - $EXTRA <<'PY'
import sys
from volume_set_mtpp.training.train import build_parser, resolve_decoder_defaults
a = build_parser().parse_args(sys.argv[1:])
filled = resolve_decoder_defaults(a)
ok = a.compensator == "quadrature" and a.count_untyped is True
if a.decoder_type == "ss2p2i":
    ok = ok and "compensator" in filled and "count_untyped" in filled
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
  python3 -u tests/test_ss2p2i.py > "$B/tests.log" 2>&1; TEST_RC=$?
  tail -2 "$B/tests.log" | tee -a "$ML"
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
grep -E "Loaded compact store|Target rate|ss2p2i settings|Interference channel|Rate ceiling|Compensator|Stateful validation:" "$B/train.log" | cut -c1-400 | tee -a "$ML"
grep -E "Average (train|validation) loss|CHANNEL\[" "$B/train.log" | tail -4 | cut -c1-600 | tee -a "$ML"
python3 -c "
import json, sys
c = json.load(open(sys.argv[1]))
keys = ('decoder_type', 'quad_compensator', 'count_untyped_arrivals', 'ss2p2_wnorm_cap', 'quad_nodes', 'quad_nodes_eval',
        'intf_mode', 'intf_memories', 'intf_q0', 'event_schema', 'split_mode', 'split_days', 'target_rate',
        'intf_signed_fraction', 'intf_alpha_init', 's2p2_consistent_query')
print('CONFIG', json.dumps({k: c.get(k) for k in keys}))" "$B/train/config.json" | tee -a "$ML"

log "GENUINE-STREAMING $(date)"
python3 -u -m volume_set_mtpp.evaluation.genuine_eval --checkpoint "$CKPT" --data-dir "$DATA" --max-files "$MAXFILES" --cache-dir "$CACHE" \
  --seq-length "$SEQ" --stride "$STRIDE" --batch-size "$BATCH" --device "$DEVICE" --label "$TAG" \
  --streaming --dt-horizon 60 --dt-grid-min "$GRID_MIN" --dt-grid-points "$GRID_PTS" --output "$B/genuine_${TAG}.json" 2>&1 | tail -32 | tee -a "$ML"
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
    if ! sf_run "$B/sf_r$R" "$R" $SF_CAL; then
      tail -25 "$B/sf_r$R.log" | tee -a "$ML"
      # The calibration, or its full-scale check, failed: this checkpoint has no
      # calibrated rollout and the task ends with STATUS=1, as before.  One
      # rollout at kappa = 1 is still written, so that the channel diagnostics
      # of the model's own samples exist.  It is not a calibrated result.
      log "SF-UNCALIBRATED $(date) rollout_seed=$R kappa=1 (diagnostic only)"
      sf_run "$B/sf_uncal_r$R" "$R" --fixed-k 1.0 || log "UNCALIBRATED_FAILED (not fatal)"
      fail "sf_r$R" 1
    fi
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
