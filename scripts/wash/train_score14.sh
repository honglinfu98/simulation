#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N wash14
#$ -l h_rt=24:00:00
#$ -l tmem=48G
#$ -l gpu=true
#$ -l h=!hoots-207-1*
#$ -l gpu_type=!(gtx1080|gtx1080ti|titanx|titanv|p100|rtx2080)
#$ -pe gpu 1
#$ -t 1-13
set -o pipefail
# Wash-trading arm, 14-day design (days 16-29 of Oct 2026 for every pair):
#   train 16-22 | reference 23-25 | suspect 26-29 ; planted copy of day 25
# Per pair: symlink the day files into data/{train,score}, plant the seven
# worked sequences into day 25 (data/planted), train the reference SS2P2 on
# data/train, score data/score and data/planted on the GPU, run the full
# catalogue detector (wash_detect) with the recall evaluation, print sequences.
#
# Task map: 1-10 suspects, 11-13 controls (btcusd ethusd xrpusd).
#   qsub -t 1 scripts/wash/train_score14.sh            # smoke first
#   qsub -t 11-13 -l tmem=64G scripts/wash/train_score14.sh
hostname; date
REPO="${REPO:-$HOME/simulation}"
PAIRS=(funusd fluxusd zamausd sxtusd deepusd prousd spaceusd cfgusd plumeusd zrxusd btcusd ethusd xrpusd)
PAIR="${PAIRS[$((SGE_TASK_ID - 1))]}"
VENUE="${VENUE:-krkn}"; SUFFIX="${SUFFIX:-oct}"
DATA="${DATA:-/SAN/medic/TFOW/data/events/${VENUE}_${PAIR}_${SUFFIX}}"
TRAIN_DAYS="${TRAIN_DAYS:-16-22}"; SCORE_DAYS="${SCORE_DAYS:-23-29}"
REF="${REF:-23-25}"; SUS="${SUS:-26-29}"; PLANT_DAY="${PLANT_DAY:-25}"
EPOCHS="${EPOCHS:-12}"; SEQ="${SEQ:-1024}"; STRIDE="${STRIDE:-1024}"; SEED="${SEED:-1}"
CONSISTENT="${CONSISTENT:-1}"
ROOT="${ROOT:-$REPO/experiments/wash/${VENUE}_${SUFFIX}14}"
B="$ROOT/$PAIR"; CKPT="$B/train/best_model.pt"

cd "$REPO"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=4
mkdir -p "$B/data/train" "$B/data/score" "$B/data/planted"; ML="$B/master.log"
log(){ echo "$@" | tee -a "$ML"; }
fail(){ log "DONE $(date) STATUS=1 stage=$1 rc=$2 BASE=$B"; exit 1; }
log "START $(date) PAIR=$PAIR task=$SGE_TASK_ID host=$(hostname) data=$DATA train=$TRAIN_DAYS score=$SCORE_DAYS ref=$REF sus=$SUS"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tee -a "$ML"
[ -d "$DATA" ] || { log "SAN_NOT_VISIBLE_OR_MISSING $DATA"; exit 1; }

# ---- day selection by symlink -------------------------------------------------
in_range(){ local d=$1 r=$2; local lo=${r%-*} hi=${r#*-}; [ "$d" -ge "$lo" ] && [ "$d" -le "$hi" ]; }
NT=0; NS=0
for f in "$DATA"/*.jsonl.gz; do
  d=$(echo "$f" | sed -E "s/.*_[0-9]{4}-[0-9]{2}-([0-9]{2})\.jsonl\.gz/\1/"); d=$((10#$d))
  if in_range "$d" "$TRAIN_DAYS"; then ln -sfn "$f" "$B/data/train/$(basename "$f")"; NT=$((NT+1)); fi
  if in_range "$d" "$SCORE_DAYS"; then ln -sfn "$f" "$B/data/score/$(basename "$f")"; NS=$((NS+1)); fi
  if [ "$d" -eq "$PLANT_DAY" ]; then PLANT_SRC="$f"; fi
done
log "day files: train=$NT score=$NS plant_src=${PLANT_SRC:-none}"
[ "$NT" -ge 5 ] || fail precheck "need >= 5 train files in $TRAIN_DAYS, have $NT"
[ "$NS" -ge 5 ] || fail precheck "need >= 5 score files in $SCORE_DAYS, have $NS"

# ---- plant the worked sequences into the plant day ---------------------------
if [ -n "${PLANT_SRC:-}" ] && [ ! -s "$B/data/planted/plant_log.json" ]; then
  log "PLANT $(date) $PLANT_SRC"
  python3 -u -m volume_set_mtpp.evaluation.wash_plant --events "$PLANT_SRC" --out-dir "$B/data/planted" \
    --n "${N_PLANT:-20}" --seed "$SEED" 2>&1 | tail -3 | tee -a "$ML"
fi

# ---- train -------------------------------------------------------------------
if [ -s "$CKPT" ] && [ "${RETRAIN:-0}" != "1" ]; then
  log "TRAIN skipped (checkpoint exists; RETRAIN=1 to redo)"
else
  log "TRAIN $(date) $NT files"
  python3 -u -m volume_set_mtpp.training.train --data-dir "$B/data/train" --cache-dir "$B/data/train/.cache" \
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

# ---- score real days and the planted day --------------------------------------
CQ=""; [ "$CONSISTENT" = "1" ] && CQ="--consistent-query-path"
log "SCORE $(date) $NS files consistent=$CONSISTENT"
python3 -u -m volume_set_mtpp.evaluation.wash_score --checkpoint "$CKPT" --data-dir "$B/data/score" \
  --cache-dir "$B/data/score/.cache" --file-index all --output-dir "$B/scores" \
  --chunk "$SEQ" --n-grid 33 --lanes 8 --device cuda $CQ > "$B/score.log" 2>&1
SC_RC=$?
log "SCORE_RC=$SC_RC wrote=$(ls "$B/scores"/*.npz 2>/dev/null | wc -l)"
[ "$SC_RC" -eq 0 ] || { tail -25 "$B/score.log" | tee -a "$ML"; fail score "$SC_RC"; }
if ls "$B/data/planted"/*.jsonl.gz >/dev/null 2>&1; then
  log "SCORE_PLANTED $(date)"
  python3 -u -m volume_set_mtpp.evaluation.wash_score --checkpoint "$CKPT" --data-dir "$B/data/planted" \
    --cache-dir "$B/data/planted/.cache" --file-index all --output-dir "$B/scores_planted" \
    --chunk "$SEQ" --n-grid 33 --lanes 8 --device cuda $CQ > "$B/score_planted.log" 2>&1
  log "SCORE_PLANTED_RC=$? wrote=$(ls "$B/scores_planted"/*.npz 2>/dev/null | wc -l)"
fi

# ---- detect (CPU) + sequences -------------------------------------------------
log "DETECT $(date) ref=$REF suspect=$SUS"
PL=""; [ -s "$B/data/planted/plant_log.json" ] && PL="--planted-scores $B/scores_planted --planted-events $B/data/planted --plant-log $B/data/planted/plant_log.json"
python3 -u -m volume_set_mtpp.evaluation.wash_detect --score-dir "$B/scores" --events-dir "$B/data/score" \
  --reference "$REF" --suspect "$SUS" --out "$B/detect" --label "$PAIR" $PL 2>&1 | tail -45 | tee -a "$ML"
log "SEQUENCES $(date)"
python3 -u -m volume_set_mtpp.evaluation.wash_sequences --base "$B" --events-dir "$B/data/score" --suspect "$SUS" \
  --top 3 --context 8 2>&1 | tail -3 | tee -a "$ML"
log "DONE $(date) STATUS=0 BASE=$B"
