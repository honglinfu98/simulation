#!/usr/bin/env bash
# Submit per-day event-construction arrays for the wash-trading pairs.
# Run on the LOGIN node after fetch_krkn.sh has finished:
#     bash scripts/wash/build_events_pairs.sh
# Outputs: /SAN/medic/TFOW/data/events/krkn_<pair>_oct/events_krkn_<pair>_<day>.jsonl.gz
set -euo pipefail
REPO="${REPO:-$HOME/simulation}"
VENUE="${VENUE:-krkn}"
MONTH="${MONTH:-2026-10}"
SUFFIX="${SUFFIX:-oct}"
SUSPECTS="${SUSPECTS:-funusd fluxusd zamausd sxtusd deepusd prousd spaceusd cfgusd plumeusd zrxusd}"
CONTROLS="${CONTROLS:-ethusd solusd xrpusd pepeusd hypeusd}"
DAYS_SUSPECT="${DAYS_SUSPECT:-1-29}"
DAYS_CONTROL="${DAYS_CONTROL:-1-9}"
WORKER="$REPO/scripts/build_events_day.sh"
[ -f "$WORKER" ] || { echo "worker missing: $WORKER"; exit 1; }
mkdir -p "$REPO/logs/wash/build"
# HOLD=<jobid> makes every array wait for that job (e.g. the fetch job).

submit() {  # pair days tmem
  local pair=$1 days=$2 tmem=$3
  local outset="${VENUE}_${pair}_${SUFFIX}"
  local jid
  local hold=(); [ -n "${HOLD:-}" ] && hold=(-hold_jid "$HOLD")
  jid=$(qsub -terse -N "ev_${pair}" -l tmem="$tmem" ${hold[@]+"${hold[@]}"} -o "$REPO/logs/wash/build/" \
        -v "VENUE=${VENUE},SYMBOL=${pair},OUTSET=${outset},REPO=${REPO},MONTH=${MONTH}" \
        -t "$days" "$WORKER")
  echo "  ${pair}  days=${days}  tmem=${tmem}  -> ${outset}  job=${jid}"
}
echo "Submitting event builds venue=$VENUE month=$MONTH"
for p in $SUSPECTS; do submit "$p" "$DAYS_SUSPECT" 8G; done
for p in $CONTROLS; do submit "$p" "$DAYS_CONTROL" 24G; done
echo "Watch: qstat -u \$USER   Outputs: /SAN/medic/TFOW/data/events/${VENUE}_*_${SUFFIX}/"
