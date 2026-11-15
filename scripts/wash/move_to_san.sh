#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N wash_mv
#$ -l h_rt=4:00:00
#$ -l tmem=2G
#$ -l h_vmem=2G
# Relocate per-pair wash-arm run directories from the (quota-limited) home to
# the SAN project store and leave symlinks behind, so train_score14.sh keeps
# its default ROOT.  The controls (btc/eth/xrp) hit "Disk quota exceeded" on
# home during caching/scoring: their day caches alone are 6-11 GB.
#   PAIRS="btcusd ethusd xrpusd" qsub scripts/wash/move_to_san.sh
hostname; date
set -o pipefail
REPO="${REPO:-$HOME/simulation}"
ROOT="${ROOT:-$REPO/experiments/wash/krkn_oct14}"
SAN="${SAN:-/SAN/medic/TFOW/wash/krkn_oct14}"
PAIRS="${PAIRS:-btcusd ethusd xrpusd}"
[ -d /SAN/medic/TFOW ] || { echo SAN_NOT_VISIBLE; exit 1; }
mkdir -p "$SAN"
for p in $PAIRS; do
  src="$ROOT/$p"; dst="$SAN/$p"
  if [ -L "$src" ]; then echo "$p already a symlink -> $(readlink "$src")"; continue; fi
  [ -d "$src" ] || { mkdir -p "$dst"; ln -sfn "$dst" "$src"; echo "$p: fresh dir on SAN"; continue; }
  echo "$p: moving $(du -sh "$src" | cut -f1) ..."
  # drop zero-byte temp files from the failed runs; everything else carries over
  find "$src" -name '*.tmp*' -size 0 -delete
  mkdir -p "$dst"
  if rsync -a --remove-source-files "$src/" "$dst/"; then
    find "$src" -depth -type d -empty -delete
    rmdir "$src" 2>/dev/null || rm -rf "$src"
    ln -sfn "$dst" "$src"
    echo "$p: moved -> $(readlink "$src") $(date)"
  else
    echo "$p: RSYNC_FAILED"; exit 1
  fi
done
du -sh "$SAN"/* ; ls -la "$ROOT" | grep -E "btc|eth|xrp"
echo MOVE_DONE "$(date)"
