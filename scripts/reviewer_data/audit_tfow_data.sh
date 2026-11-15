#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N tfow_audit
#$ -l h_rt=3:00:00
#$ -l tmem=4G
#$ -l h_vmem=4G
# Inventory + integrity audit of /SAN/medic/TFOW/data (see audit_tfow_data.py).
# Writes /SAN/medic/TFOW/reviewer_data/DATA_AUDIT.md (+ .json).
#
# The cluster HOME is at quota (2026-11-11), so code and logs live on the SAN:
#   cd /SAN/medic/TFOW/reviewer_data && qsub -o logs/ code/audit_tfow_data.sh
#   # after a fetch job:  qsub -o logs/ -hold_jid <fetch_job_id> code/audit_tfow_data.sh
hostname; date
[ -d /SAN/medic/TFOW ] || { echo "SAN_NOT_VISIBLE host=$(hostname)"; exit 1; }
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null
CODE="${CODE:-/SAN/medic/TFOW/reviewer_data/code}"
BASE="${BASE:-/SAN/medic/TFOW/data}"
OUT="${OUT:-/SAN/medic/TFOW/reviewer_data/DATA_AUDIT.md}"
# gzip -t every Coinbase and Kraken raw file: the benchmark majors, the extra
# assets, the wash-suspect tokens and their controls. Override with a '+' list
# (qsub -v splits on commas), e.g. -v GZ=full_order_book/binc/spot+trades/binc/spot
GZ="${GZ:-full_order_book/cbse/spot,trades/cbse/spot,full_order_book/krkn/spot,trades/krkn/spot}"
GZ="${GZ//+/,}"
python3 -u "$CODE/audit_tfow_data.py" --base "$BASE" --out "$OUT" --gzip-check "$GZ"
rc=$?
date; echo "AUDIT_DONE rc=$rc"
exit $rc
