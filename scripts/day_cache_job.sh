#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N daycache
#$ -l h_rt=0:59:00
#$ -l tmem=16G
#$ -l h_vmem=16G
#$ -l h=!hoots*
#$ -t 1-45
set -o pipefail

# Build the compact day cache of ONE event file (task n -> the n-th file of the
# set in name order), so that training tasks started together do not each parse
# the whole set.  A valid cache is left alone.  If a task fails, the loader
# builds the missing day itself (load_compact_store).
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/ss2p2i_book}"
COIN="${COIN:-eth}"
DATA="${DATA:-/SAN/medic/TFOW/data/events_book/cbse_${COIN}usdt_45d_book}"
CACHE="${CACHE:-$DATA/.day_cache}"
SCHEMA="${SCHEMA:-68}"
T="${SGE_TASK_ID:-1}"
case "$T" in ''|*[!0-9]*) T=1 ;; esac

cd "$REPO" || { echo "REPO_NOT_VISIBLE $REPO on $(hostname)"; exit 1; }
[ -d "$DATA" ] || { echo "SAN_NOT_VISIBLE $DATA on $(hostname)"; exit 1; }
if [ "${NO_ENV:-0}" != "1" ]; then
  source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
  source "$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
fi
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1
echo "START $(date) host=$(hostname) task=$T data=$DATA cache=$CACHE schema=$SCHEMA"
python3 -u - "$DATA" "$CACHE" "$SCHEMA" "$T" <<'PY'
import sys
import time

from volume_set_mtpp.training.data_loader import (
    _day_cache_valid, _selected_jsonl_files, build_day_cache, day_cache_path)

data, cache, schema, task = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
files = _selected_jsonl_files(data, None)
if task > len(files):
    print(f"DAY_CACHE_SKIP task {task} > {len(files)} files")
    sys.exit(0)
fp = files[task - 1]
cp = day_cache_path(fp, cache, schema)
if _day_cache_valid(fp, cp, schema):
    print(f"DAY_CACHE_OK already valid: {cp}")
else:
    t0 = time.time()
    info = build_day_cache(fp, cp, schema)
    print(f"DAY_CACHE_BUILT {cp} rows={info['rows']} in {time.time() - t0:.0f}s")
PY
RC=$?
echo "DONE $(date) rc=$RC"
exit $RC
