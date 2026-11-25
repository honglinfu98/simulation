#!/usr/bin/env bash
# SINGLE ENTRY POINT for the interference-channel run on the book-rule event
# sets (see ss2p2i_book.sh): Coinbase BTC, ETH, SOL, 45 days, z_max = 6,
# channel memories 0.2 / 2 / 20 ms.  Per coin it submits
#   1. an array that builds the compact day caches (one task per day file),
#   2. the 9-task training / evaluation / simulation array, held on 1,
#   3. a report job, held on 2,
# and one last job, held on every report, that gathers the three coins.
#
#   ssh peacock
#   bash /SAN/medic/TFOW/reviewer_data/code/ss2p2i_book/scripts/run_ss2p2i_book.sh
#
#   COINS="eth"            one coin only
#   TASKS=7-9              the method arm only (task map in ss2p2i_book.sh)
#   RESUME=1               keep checkpoints and prediction metrics, redo the simulation stages
#   DRYRUN=1               print the qsub lines, submit nothing
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/ss2p2i_book}"
COINS="${COINS:-btc eth sol}"
TASKS="${TASKS:-1-9}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/ss2p2i_book}"
EXP="${EXP:-/SAN/medic/TFOW/reviewer_data/experiments/ss2p2i_book_ms}"
RESUME="${RESUME:-0}"
mkdir -p "$LOGS" "$EXP"
cd "$LOGS"
submit(){ if [ "${DRYRUN:-0}" = "1" ]; then echo "DRYRUN qsub $*" >&2; echo 0; else qsub -terse "$@" | head -1 | cut -d. -f1; fi; }

REPORTS=""
for COIN in $COINS; do
  DATA="/SAN/medic/TFOW/data/events_book/cbse_${COIN}usdt_45d_book"
  [ -d "$DATA" ] || { echo "missing event set $DATA"; exit 1; }
  NDAYS=$(ls "$DATA"/*.jsonl.gz | wc -l)
  ROOT="$EXP/$COIN"
  CID=$(submit -N "daycache_$COIN" -t "1-$NDAYS" -v "REPO=$REPO,COIN=$COIN" "$REPO/scripts/day_cache_job.sh")
  AID=$(submit -N "ss2p2i_book_$COIN" -t "$TASKS" -hold_jid "$CID" \
        -v "REPO=$REPO,COIN=$COIN,ROOT=$ROOT,RUN_TESTS=1,RESUME=$RESUME" "$REPO/scripts/ss2p2i_book.sh")
  cat > "$LOGS/_report_${COIN}.sh" <<EOS
#!/usr/bin/env bash
#\$ -S /bin/bash
#\$ -cwd
#\$ -j y
#\$ -l h_rt=0:30:00
#\$ -l tmem=8G
#\$ -l h_vmem=8G
#\$ -l h=!hoots*
hostname; date
cd "$REPO"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "\$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$REPO"
export EXPECT_MODELS="intf-base,intf-twin,intf-full"
{ echo "COIN $COIN   z_max 6, memories 0.2 / 2 / 20 ms, book-rule events, 45 days (31 / 7 / 7)"
  echo "task status:"; grep -h "^DONE" "$ROOT"/*/master.log 2>/dev/null | sed 's/^/  /'
  echo; } > "$ROOT/REPORT.txt"
python3 scripts/final_report.py "$ROOT" --seeds 1,2,3 --rollout-seeds 1,2,3 >> "$ROOT/REPORT.txt" 2>&1
rc=\$?
python3 scripts/ss2p2i_summary.py "$ROOT" > "$ROOT/CHANNEL_SUMMARY.txt" 2>&1
cat "$ROOT/REPORT.txt" "$ROOT/CHANNEL_SUMMARY.txt"
exit \$rc
EOS
  RID=$(submit -N "ss2p2i_book_report_$COIN" -hold_jid "$AID" "$LOGS/_report_${COIN}.sh")
  REPORTS="${REPORTS:+$REPORTS,}$RID"
  echo "$COIN: day caches $CID ($NDAYS tasks) -> array $AID (tasks $TASKS) -> report $RID   results $ROOT"
  [ "${DRYRUN:-0}" = "1" ] || echo "$(date -u '+%Y-%m-%d %H:%M UTC') coin=$COIN daycache=$CID array=$AID report=$RID tasks=$TASKS resume=$RESUME repo=$REPO" >> "$EXP/SUBMITTED.txt"
done

cat > "$LOGS/_report_all.sh" <<EOS
#!/usr/bin/env bash
#\$ -S /bin/bash
#\$ -cwd
#\$ -j y
#\$ -l h_rt=0:10:00
#\$ -l tmem=2G
#\$ -l h_vmem=2G
#\$ -l h=!hoots*
{ echo "SS2P2 interference channel on book-rule events: z_max 6, memories 0.2 / 2 / 20 ms"
  echo "written \$(date)"
  for c in $COINS; do
    echo; echo "################################################################ \$c"
    cat "$EXP/\$c/REPORT.txt" 2>/dev/null || echo "no REPORT.txt for \$c"
    echo; cat "$EXP/\$c/CHANNEL_SUMMARY.txt" 2>/dev/null || echo "no CHANNEL_SUMMARY.txt for \$c"
  done
  echo; n_ok=\$(grep -h "^DONE" "$EXP"/*/*/master.log 2>/dev/null | grep -c "STATUS=0")
  n_all=\$(ls -d "$EXP"/*/*-s[0-9]* 2>/dev/null | wc -l)
  echo "TASKS_OK \$n_ok of \$n_all"
} > "$EXP/ALL_REPORTS.txt" 2>&1
tail -1 "$EXP/ALL_REPORTS.txt"
EOS
ALL=$(submit -N ss2p2i_book_all -hold_jid "$REPORTS" "$LOGS/_report_all.sh")
[ "${DRYRUN:-0}" = "1" ] || echo "$(date -u '+%Y-%m-%d %H:%M UTC') all-coins report=$ALL (held on $REPORTS)" >> "$EXP/SUBMITTED.txt"
echo "all-coins report job: $ALL (held on $REPORTS)"
echo
echo "watch:    qstat -u \$USER"
echo "progress: tail -n 2 $EXP/*/*/master.log"
echo "results:  cat $EXP/ALL_REPORTS.txt     (per coin: $EXP/<coin>/REPORT.txt and CHANNEL_SUMMARY.txt)"
