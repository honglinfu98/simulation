#!/usr/bin/env bash
# Joins the stage logs of a task that ran as separate jobs (STAGE=train,
# genuine, sf, selfread of ss2p2i_book.sh) into its master.log, and ends it
# with the one "DONE ... STATUS=" line that the report scripts read.
#
#   bash scripts/ss2p2i_finish.sh <task folder> [<task folder> ...]
#
# A task is STATUS=0 when every stage log ends with "STAGE_DONE ... STATUS=0".
# A stage that failed gives its own stage= and rc=; a stage with no log, or
# whose log has no STAGE_DONE line (stopped by the time limit, or still
# running), gives rc=not_run or rc=unfinished.  The self-read rollout cannot
# fail a task by its result (the stage ends with STATUS=0 after
# "SELFREAD_FAILED (not fatal)"), but it has to have ended.
# Folders without stage logs (one job per task) are left as they are.  The
# script can be run again at any time: master.log is rebuilt from the logs.
STAGES="${STAGES:-train genuine sf selfread}"
for B in "$@"; do
  B="${B%/}"
  [ -d "$B" ] || continue
  ls "$B"/stage_*.log > /dev/null 2>&1 || continue
  TMP="$B/master.log.tmp"; : > "$TMP"
  STATUS=0; WHY=""
  for s in $STAGES; do
    f="$B/stage_$s.log"
    if [ ! -s "$f" ]; then
      st=1; why="stage=$s rc=not_run"
    else
      cat "$f" >> "$TMP"
      last="$(grep "^STAGE_DONE" "$f" | tail -1)"
      case "$last" in
        "")           st=1; why="stage=$s rc=unfinished" ;;
        *"STATUS=0"*) st=0; why="" ;;
        *)            st=1; why="$(echo "$last" | sed -n 's/.*\(stage=[^ ]* rc=[^ ]*\).*/\1/p')"
                      [ -n "$why" ] || why="stage=$s rc=unknown" ;;
      esac
    fi
    if [ "$st" -ne 0 ] && [ "$STATUS" -eq 0 ]; then STATUS=1; WHY="$why"; fi
  done
  COIN="$(grep -m1 -o 'COIN=[A-Za-z0-9]*' "$TMP")"
  if [ "$STATUS" -eq 0 ]; then
    echo "DONE $(date) STATUS=0 $COIN BASE=$B" >> "$TMP"
  else
    echo "DONE $(date) STATUS=1 $WHY BASE=$B" >> "$TMP"
  fi
  mv "$TMP" "$B/master.log"
  tail -1 "$B/master.log"
done
exit 0
