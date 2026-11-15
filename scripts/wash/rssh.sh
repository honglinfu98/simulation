#!/usr/bin/env bash
# Run one command on the cluster login node over the shared socket:  bash scripts/wash/rssh.sh '<cmd>'
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/hpc-common.sh"
remote_ssh "$@"
