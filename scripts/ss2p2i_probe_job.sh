#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N ss2p2i_probe
#$ -l h_rt=0:59:00
#$ -l tmem=40G
#$ -l h_vmem=40G
#$ -l h=!hoots*
# Channel probe on EXISTING checkpoints (no training): how far the centered
# jumps are from mean-zero on real data, with the trained mark head and with
# an untrained one.  See ss2p2i_channel_probe.py.  CPU job.
hostname; date
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/ss2p2i}"
COIN="${COIN:-eth}"
DATA="${DATA:-/SAN/medic/TFOW/data/events/cbse_${COIN}_7d}"
CACHE="${CACHE:-$DATA/.tensor_cache_eval}"
CKPTS="${CKPTS:-$HOME/simulation/experiments/ma_cbse/$COIN/ss2p2-full-s1/train/best_model.pt}"
OUT="${OUT:-/SAN/medic/TFOW/reviewer_data/experiments/ss2p2i_probe/$COIN}"
cd "$REPO" || { echo "REPO_NOT_VISIBLE"; exit 1; }
[ -d "$DATA" ] || { echo "SAN_NOT_VISIBLE"; exit 1; }
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
mkdir -p "$OUT"
rc=0
for CK in ${CKPTS//+/ }; do
  TAG="$(basename "$(dirname "$(dirname "$CK")")")"
  for EXTRA in "" "--untrained-mark-head"; do
    SUF="trained"; [ -n "$EXTRA" ] && SUF="untrained"
    python3 -u scripts/ss2p2i_channel_probe.py --checkpoint "$CK" --data-dir "$DATA" --cache-dir "$CACHE" \
      --max-files 7 --seq-length 1024 --split val --device cpu $EXTRA \
      --output "$OUT/probe_${TAG}_${SUF}.json" 2>&1 | grep -v "RuntimeWarning\|nanmean" | tee "$OUT/probe_${TAG}_${SUF}.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
  done
done
date
exit $rc
