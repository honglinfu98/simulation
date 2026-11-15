#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N susp_fetch
#$ -l h_rt=10:00:00
#$ -l tmem=4G
#$ -l h_vmem=4G
# Fetch raw order books + trades for the ten wash-suspect tokens over a longer
# period: everything the provider holds for 2026 that is not on the store yet.
#
# Before this job the store held 1-29 Oct 2026 only (Kraken: all ten; Coinbase:
# the seven that are listed there). Provider coverage, probed 2026-11-11:
#   Kraken order books   fun / zama / pro / space  start 4-5 Oct 2026
#                        flux, sxt, deep, plume    from Apr-Jun 2025
#                        cfg, zrx                  from Aug 2024
#   Coinbase order books zama from 2 Feb 2026, deep from 11 Feb 2026,
#                        plume / cfg / sxt / pro / zrx cover all of 2026;
#                        fun, flux and space are not listed on Coinbase
#   latest day in the bucket: 9 Nov 2026
# Expected volume for 1 Jan - 9 Nov 2026: 3,641 order-book files (19.2 GB) and
# 4,436 trades files (0.08 GB). Order books that do not exist (e.g. Kraken FUN
# before 5 Oct) are reported as MISSING by gcs_fetch.py; that is expected, and
# the trades for those days are still fetched.
#
# gcs_fetch.py makes about one request per second from a compute node, so run one
# job per venue AND month (22 small jobs, done in minutes) rather than one long
# job. This is how the 2026-11-11 fetch was run:
#   cd /SAN/medic/TFOW/reviewer_data
#   for V in krkn cbse; do for S in 2026-01:1-31 2026-02:1-28 2026-03:1-31 2026-04:1-30 \
#       2026-05:1-31 2026-06:1-30 2026-07:1-31 2026-08:1-31 2026-09:1-30 2026-10:30-31 2026-11:1-9; do
#     M=${S%%:*}
#     qsub -o logs/ -l h='!hoots*' -N susp_${V}_${M#2026-} -v VENUE=$V,SPEC=$S code/fetch_wash_suspects.sh
#   done; done
# Never run two jobs over the same venue and month at once: they would write the
# same temporary file. A single VENUE job with the default SPEC also works, slowly.
#
# Idempotent (gcs_fetch.py skips valid files). October lists days 30-31 only, so
# the 1-29 Oct files already on disk are not re-read.
hostname; date
REPO="${REPO:-$HOME/simulation}"
cd "$HOME/volume-set-mtpp" || exit 1
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null
source venv/bin/activate 2>/dev/null
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

VENUE="${VENUE:-krkn}"
case "$VENUE" in
  krkn) PAIRS="funusd,fluxusd,zamausd,sxtusd,deepusd,prousd,spaceusd,cfgusd,plumeusd,zrxusd" ;;
  cbse) PAIRS="zamausd,sxtusd,deepusd,prousd,cfgusd,plumeusd,zrxusd" ;;
  *) echo "unknown VENUE=$VENUE (krkn|cbse)"; exit 1 ;;
esac
# <YYYY-MM>:<day-range>, space separated. Extend the last entry as new days land.
SPEC="${SPEC:-2026-01:1-31 2026-02:1-28 2026-03:1-31 2026-04:1-30 2026-05:1-31 2026-06:1-30 2026-07:1-31 2026-08:1-31 2026-09:1-30 2026-10:30-31 2026-11:1-9}"

[ -d /SAN/medic/TFOW ] || { echo "SAN_NOT_VISIBLE host=$(hostname)"; exit 1; }
rc=0
for s in $SPEC; do
  mo="${s%%:*}"; dd="${s##*:}"
  echo "== fetch $VENUE $mo days $dd  $(date)"
  python3 "$REPO/scripts/wash/gcs_fetch.py" --exchange "$VENUE" --pairs "$PAIRS" --month "$mo" --days "$dd" || rc=1
done
date; echo "FETCH_DONE venue=$VENUE rc=$rc"
exit $rc
