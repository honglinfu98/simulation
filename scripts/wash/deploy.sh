#!/usr/bin/env bash
# Push the wash-trading arm's files to the cluster repo over the single
# multiplexed SSH socket (open it first: bash scripts/hpc-common.sh open).
# No git push: files are rsynced into $HOME/simulation on the login node.
#   bash scripts/wash/deploy.sh            # sync
#   bash scripts/wash/deploy.sh status     # remote git status of synced paths
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/hpc-common.sh"
REMOTE_REPO="${HPC_REMOTE_REPO:-simulation}"   # relative to the cluster $HOME
PATHS=(
  scripts/wash/
  scripts/build_events_day.sh
  volume_set_mtpp/evaluation/wash_score.py
  volume_set_mtpp/evaluation/wash_detect.py
  volume_set_mtpp/evaluation/wash_sequences.py
  volume_set_mtpp/evaluation/wash_meta.py
  volume_set_mtpp/evaluation/wash_plant.py
  volume_set_mtpp/models/s2p2_decoder.py
)
case "${1:-sync}" in
  sync)
    for p in "${PATHS[@]}"; do
      rsync -az -v -e "$SSH_CMD" "$ROOT/$p" "$SSH_TARGET:$REMOTE_REPO/$p"
    done
    remote_ssh "cd $REMOTE_REPO && git status --short ${PATHS[*]} && chmod +x scripts/wash/*.sh scripts/build_events_day.sh"
    echo "deployed to $SSH_TARGET:$REMOTE_REPO"
    ;;
  status)
    remote_ssh "cd $REMOTE_REPO && git status --short && git log -1 --oneline"
    ;;
  *) echo "usage: deploy.sh [sync|status]"; exit 1 ;;
esac
