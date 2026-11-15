#!/usr/bin/env bash
#$ -S /bin/bash
#$ -j y
#$ -N wash14_det
#$ -l h_rt=3:00:00
#$ -l tmem=24G
#$ -l h_vmem=24G
#$ -t 1-13
# Re-run the catalogue detector + sequence printer (CPU) for the 14-day arm
# with the current wash_detect/wash_sequences code, writing only to the SAN
# store (home is at quota).  Per pair the SAN base holds symlinks to the
# home-side scores/data when the GPU job ran in home, or the real dirs when
# the GPU job itself ran with ROOT on the SAN.
#   cd /SAN/medic/TFOW/wash/krkn_oct14 && qsub -o logs -hold_jid 7663494 \
#      /SAN/medic/TFOW/wash/code/redetect14.sh
hostname; date
set -o pipefail
HOME_ROOT="${HOME_ROOT:-$HOME/simulation/experiments/wash/krkn_oct14}"
SAN_ROOT="${SAN_ROOT:-/SAN/medic/TFOW/wash/krkn_oct14}"
CODE="${CODE:-/SAN/medic/TFOW/wash/code}"
PAIRS=(funusd fluxusd zamausd sxtusd deepusd prousd spaceusd cfgusd plumeusd zrxusd btcusd ethusd xrpusd)
PAIR="${PAIRS[$((SGE_TASK_ID - 1))]}"
REF="${REF:-23-25}"; SUS="${SUS:-26-29}"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$CODE:$HOME/simulation" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WASH_HOME_REPO="$HOME/simulation"
HB="$HOME_ROOT/$PAIR"; SB="$SAN_ROOT/$PAIR"
mkdir -p "$SB"
for d in scores scores_planted data; do
  if [ ! -e "$SB/$d" ] && [ -d "$HB/$d" ]; then ln -sfn "$HB/$d" "$SB/$d"; fi
done
ML="$SB/redetect.log"
echo "REDETECT $(date) PAIR=$PAIR host=$(hostname) base=$SB scores=$(ls "$SB/scores"/*.npz 2>/dev/null | wc -l)" | tee "$ML"
[ "$(ls "$SB/scores"/*.npz 2>/dev/null | wc -l)" -ge 7 ] || { echo "NO_SCORES"; exit 1; }
python3 -c "import volume_set_mtpp.evaluation.wash_detect as m; print('code', m.__file__)" | tee -a "$ML"
PL=""; [ -s "$SB/data/planted/plant_log.json" ] && PL="--planted-scores $SB/scores_planted --planted-events $SB/data/planted --plant-log $SB/data/planted/plant_log.json"
python3 -u -m volume_set_mtpp.evaluation.wash_detect --score-dir "$SB/scores" --events-dir "$SB/data/score" \
  --reference "$REF" --suspect "$SUS" --out "$SB/detect" --label "$PAIR" $PL 2>&1 | tail -45 | tee -a "$ML"
python3 -u -m volume_set_mtpp.evaluation.wash_sequences --base "$SB" --events-dir "$SB/data/score" --suspect "$SUS" \
  --top 3 --context 8 2>&1 | tail -3 | tee -a "$ML"
echo "REDETECT_DONE $(date) PAIR=$PAIR" | tee -a "$ML"
