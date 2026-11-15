#!/usr/bin/env bash
#$ -S /bin/bash
#$ -j y
#$ -N wash14_seq
#$ -l h_rt=2:00:00
#$ -l tmem=64G
#$ -l h_vmem=64G
#$ -t 1-13
# Sequence printer only (wash_sequences loads a full events day as dicts;
# the BTC/ETH/XRP days need ~40 GB).  Same layout as redetect14.sh.
#   cd /SAN/medic/TFOW/wash/krkn_oct14 && qsub -o logs -t 11-13 /SAN/medic/TFOW/wash/code/reseq14.sh
hostname; date
set -o pipefail
SAN_ROOT="${SAN_ROOT:-/SAN/medic/TFOW/wash/krkn_oct14}"
CODE="${CODE:-/SAN/medic/TFOW/wash/code}"
PAIRS=(funusd fluxusd zamausd sxtusd deepusd prousd spaceusd cfgusd plumeusd zrxusd btcusd ethusd xrpusd)
PAIR="${PAIRS[$((SGE_TASK_ID - 1))]}"
SUS="${SUS:-26-29}"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$CODE:$HOME/simulation" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WASH_HOME_REPO="$HOME/simulation"
SB="$SAN_ROOT/$PAIR"; ML="$SB/reseq.log"
echo "RESEQ $(date) PAIR=$PAIR host=$(hostname) base=$SB" | tee "$ML"
python3 -u -m volume_set_mtpp.evaluation.wash_sequences --base "$SB" --events-dir "$SB/data/score" --suspect "$SUS" \
  --top 3 --context 8 2>&1 | tail -3 | tee -a "$ML"
echo "RESEQ_DONE $(date) PAIR=$PAIR rc=$?" | tee -a "$ML"
