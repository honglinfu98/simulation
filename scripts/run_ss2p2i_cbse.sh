#!/usr/bin/env bash
# SINGLE ENTRY POINT for the interference-channel run on Coinbase
# (see ss2p2i_cbse.sh): 3 arms x 3 training seeds x 3 rollout seeds, plus one
# report job held on the array.
#
#   ssh peacock
#   bash /SAN/medic/TFOW/reviewer_data/code/ss2p2i/scripts/run_ss2p2i_cbse.sh
#
#   SMOKE=1 ...   one short task (full arm, one day of data, 1 epoch, 60 s
#                 rollouts) on the fast-return test queue, into a separate
#                 output tree; nothing is held on it.
set -euo pipefail
REPO="${REPO:-/SAN/medic/TFOW/reviewer_data/code/ss2p2i}"
COIN="${COIN:-eth}"
LOGS="${LOGS:-/SAN/medic/TFOW/reviewer_data/logs/ss2p2i}"
ROOT="${ROOT:-/SAN/medic/TFOW/reviewer_data/experiments/ss2p2i_cbse/$COIN}"
mkdir -p "$LOGS"
cd "$LOGS"

if [ "${SMOKE:-0}" = "1" ]; then
  DATA="/SAN/medic/TFOW/data/events/cbse_${COIN}_7d"
  SROOT="/SAN/medic/TFOW/reviewer_data/experiments/ss2p2i_smoke/$COIN"
  JID=$(qsub -terse -N ss2p2i_smoke -t "${SMOKE_TASK:-7}" -l h_rt=0:59:00 \
        -v "REPO=$REPO,COIN=$COIN,MAXFILES=1,CACHE=$DATA/.tensor_cache_smoke,EPOCHS=1,ROOT=$SROOT,ROLLOUT_DURATION=60,BURN=120,ROLLOUT_SEQS=8,ROLLOUT_SEEDS=1,RUN_TESTS=1" \
        "$REPO/scripts/ss2p2i_cbse.sh" | head -1 | cut -d. -f1)
  echo "submitted smoke job $JID -> $SROOT ; log $LOGS/ss2p2i_smoke.o$JID.${SMOKE_TASK:-7}"
  exit 0
fi

AID=$(qsub -terse -v "REPO=$REPO,COIN=$COIN,ROOT=$ROOT" "$REPO/scripts/ss2p2i_cbse.sh" | head -1 | cut -d. -f1)
echo "submitted ss2p2i array job: $AID (9 tasks: intf-base / intf-twin / intf-full x seeds 1-3)"

cat > "$LOGS/_ss2p2i_report_${COIN}.sh" <<EOS
#!/usr/bin/env bash
#\$ -S /bin/bash
#\$ -cwd
#\$ -j y
#\$ -N ss2p2i_report
#\$ -l h_rt=0:20:00
#\$ -l tmem=8G
#\$ -l h_vmem=8G
#\$ -l h=!hoots*
hostname; date
cd "$REPO"
source /share/apps/source_files/python/python-3.11.9.source 2>/dev/null || true
source "\$HOME/volume-set-mtpp/venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$REPO"
export EXPECT_MODELS="intf-base,intf-twin,intf-full"
python3 scripts/final_report.py "$ROOT" --seeds 1,2,3 --rollout-seeds 1,2,3 | tee "$ROOT/REPORT.txt"
rc=\${PIPESTATUS[0]}
python3 scripts/ss2p2i_summary.py "$ROOT" | tee "$ROOT/CHANNEL_SUMMARY.txt"
exit \$rc
EOS
CID=$(qsub -terse -hold_jid "$AID" "$LOGS/_ss2p2i_report_${COIN}.sh" | head -1 | cut -d. -f1)
echo "submitted report job: $CID (held on $AID)"
echo
echo "watch:    qstat -u \$USER"
echo "progress: tail -n 3 $ROOT/*/master.log"
echo "report:   cat $ROOT/REPORT.txt $ROOT/CHANNEL_SUMMARY.txt"
