#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N wash_ts
#$ -l h_rt=24:00:00
#$ -l tmem=48G
#$ -l gpu=true
#$ -l h=!hoots-207-1*
#$ -l gpu_type=!(gtx1080|gtx1080ti|titanx|titanv|p100|rtx2080)
#$ -pe gpu 1
#$ -t 1-15
set -o pipefail
# Wash-trading arm: per pair, train the reference SS2P2 on the pair's own
# early days (ss2p2-full recipe of multi_asset_cbse.sh, seq 1024, TBPTT,
# scan, rate-head init at the measured train rate), then score EVERY arrival
# of EVERY built day with wash_score.py (pooled + per-subset compensator
# masses). The offline detector (wash_detect.py) runs afterwards on CPU.
#
# Task map: 1-10 suspects (train days 1-21), 11-15 controls (train days 1-5).
#   qsub scripts/wash/train_score.sh            # all
#   qsub -t 1 scripts/wash/train_score.sh       # funusd only (smoke first!)
hostname; date
REPO="${REPO:-$HOME/simulation}"
PAIRS=(funusd fluxusd zamausd sxtusd deepusd prousd spaceusd cfgusd plumeusd zrxusd ethusd solusd xrpusd pepeusd hypeusd)
PAIR="${PAIRS[$((SGE_TASK_ID - 1))]}"
# Training set = built files whose day-of-month <= TRAIN_MAX_DAY (coverage starts
# on day 4-5 for some pairs, so a file COUNT would leak reference days).
# Scoring covers only the detector's 7-day pass for suspects (ref 23-25 + suspect
# 26-29) and days 6-9 for controls (ref 6-7 + suspect 8-9); training days are not scored.
if [ "$SGE_TASK_ID" -le 10 ]; then
  TRAIN_MAX_DAY="${TRAIN_MAX_DAY:-21}"; SCORE_DAYS="${SCORE_DAYS:-23-29}"; REF="${REF:-23-25}"; SUS="${SUS:-26-29}"
else
  TRAIN_MAX_DAY="${TRAIN_MAX_DAY:-5}"; SCORE_DAYS="${SCORE_DAYS:-6-9}"; REF="${REF:-6-7}"; SUS="${SUS:-8-9}"
fi
VENUE="${VENUE:-krkn}"; SUFFIX="${SUFFIX:-oct}"
DATA="${DATA:-/SAN/medic/TFOW/data/events/${VENUE}_${PAIR}_${SUFFIX}}"
EPOCHS="${EPOCHS:-12}"
SEQ="${SEQ:-1024}"; STRIDE="${STRIDE:-1024}"
SEED="${SEED:-1}"
CONSISTENT="${CONSISTENT:-1}"      # 1 = --consistent-query-path for scoring (training semantics)
ROOT="${ROOT:-$REPO/experiments/wash/${VENUE}_${SUFFIX}}"
B="$ROOT/$PAIR"; CKPT="$B/train/best_model.pt"

cd "$REPO"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=4
mkdir -p "$B"; ML="$B/master.log"
log(){ echo "$@" | tee -a "$ML"; }
fail(){ log "DONE $(date) STATUS=1 stage=$1 rc=$2 BASE=$B"; exit 1; }
log "START $(date) PAIR=$PAIR task=$SGE_TASK_ID host=$(hostname) data=$DATA train_max_day=$TRAIN_MAX_DAY"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tee -a "$ML"
[ -d "$DATA" ] || { log "SAN_NOT_VISIBLE_OR_MISSING $DATA"; exit 1; }
NFILES=$(ls "$DATA"/*.jsonl.gz 2>/dev/null | wc -l)
TRAIN_FILES=0
for f in $(ls "$DATA"/*.jsonl.gz 2>/dev/null | sort); do
  d=$(echo "$f" | sed -E "s/.*_[0-9]{4}-[0-9]{2}-([0-9]{2})\.jsonl\.gz/\1/"); d=$((10#$d))
  [ "$d" -le "$TRAIN_MAX_DAY" ] && TRAIN_FILES=$((TRAIN_FILES + 1))
done
log "built day files: $NFILES  train files (day<=$TRAIN_MAX_DAY): $TRAIN_FILES"
[ "$TRAIN_FILES" -ge 3 ] || fail precheck "need >= 3 train files, have $TRAIN_FILES"

if [ -s "$CKPT" ] && [ "${RETRAIN:-0}" != "1" ]; then
  log "TRAIN skipped (checkpoint exists; RETRAIN=1 to redo)"
else
  log "TRAIN $(date) first $TRAIN_FILES files"
  python3 -u -m volume_set_mtpp.training.train --data-dir "$DATA" --max-files "$TRAIN_FILES" --cache-dir "$DATA/.tensor_cache_wash_train" \
    --channel-emb-size 64 --time-emb-size 64 --recurrent-hidden 64 \
    --batch-size 64 --epochs "$EPOCHS" --lr 2e-3 --weight-decay 1e-6 \
    --seq-length "$SEQ" --stride "$STRIDE" --num-workers 0 --save-every "$EPOCHS" \
    --mark-head categorical --set-loss-reduction sum --no-volume-input-scaling --allow-tf32 --seed "$SEED" \
    --decoder-type ss2p2 --s2p2-layers 2 --ss2p2-wnorm-cap 6.0 --target-rate -1 --tbptt --s2p2-scan \
    --output-dir "$B/train" --log-dir "$B/train/logs" > "$B/train.log" 2>&1
  TRAIN_RC=$?
  log "TRAIN_RC=$TRAIN_RC"
  { [ "$TRAIN_RC" -eq 0 ] && [ -s "$CKPT" ]; } || { tail -25 "$B/train.log" | tee -a "$ML"; fail train "$TRAIN_RC"; }
fi

log "SCORE $(date) days $SCORE_DAYS of $NFILES files consistent=$CONSISTENT"
CQ=""; [ "$CONSISTENT" = "1" ] && CQ="--consistent-query-path"
python3 -u -m volume_set_mtpp.evaluation.wash_score --checkpoint "$CKPT" --data-dir "$DATA" \
  --cache-dir "$DATA/.tensor_cache_wash_all" --file-index all --days "$SCORE_DAYS" --output-dir "$B/scores" \
  --chunk "$SEQ" --n-grid 33 --lanes 8 --device cuda $CQ > "$B/score.log" 2>&1
SC_RC=$?
log "SCORE_RC=$SC_RC wrote=$(ls "$B/scores"/*.npz 2>/dev/null | wc -l)"
[ "$SC_RC" -eq 0 ] || { tail -25 "$B/score.log" | tee -a "$ML"; fail score "$SC_RC"; }

log "DETECT $(date) ref=$REF suspect=$SUS"
python3 -u -m volume_set_mtpp.evaluation.wash_detect --score-dir "$B/scores" --reference "$REF" --suspect "$SUS" \
  --out "$B/detect" --label "$PAIR" 2>&1 | tail -40 | tee -a "$ML"
log "SEQUENCES $(date)"
python3 -u -m volume_set_mtpp.evaluation.wash_sequences --base "$B" --events-dir "$DATA" --suspect "$SUS" --top 3 --context 8 2>&1 | tail -3 | tee -a "$ML"
log "DONE $(date) STATUS=0 BASE=$B"
